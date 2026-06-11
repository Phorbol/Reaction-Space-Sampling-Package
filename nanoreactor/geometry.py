from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.data import chemical_symbols, covalent_radii


def as_cell_matrix(cell) -> np.ndarray:
    arr = np.asarray(cell, dtype=float)
    if arr.shape == (3,):
        return np.diag(arr)
    if arr.shape == (3, 3):
        return arr
    raise ValueError(f"Expected cell shape (3,) or (3,3), got {arr.shape}")


def minimum_image_displacement(displacements: np.ndarray, cell, pbc) -> np.ndarray:
    pbc_arr = np.asarray(pbc, dtype=bool)
    if not pbc_arr.any():
        return np.asarray(displacements, dtype=float)
    cell_matrix = as_cell_matrix(cell)
    inv_cell = np.linalg.inv(cell_matrix)
    frac = np.asarray(displacements, dtype=float) @ inv_cell
    frac[..., pbc_arr] -= np.round(frac[..., pbc_arr])
    return frac @ cell_matrix


def unwrap_cluster(positions: np.ndarray, cell=None, pbc=None) -> np.ndarray:
    coords = np.asarray(positions, dtype=float)
    if coords.shape[0] <= 1 or cell is None or pbc is None or not np.asarray(pbc, dtype=bool).any():
        return coords.copy()
    origin = coords[0]
    disp = coords - origin
    return origin + minimum_image_displacement(disp, cell, pbc)


def kabsch_align(current: np.ndarray, reference: np.ndarray):
    x = np.asarray(current, dtype=float)
    y = np.asarray(reference, dtype=float)
    if x.shape != y.shape:
        raise ValueError(f"Coordinate shape mismatch: {x.shape} != {y.shape}")
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("Coordinates must have shape (n_atoms, 3)")
    x_mean = x.mean(axis=0)
    y_mean = y.mean(axis=0)
    x_centered = x - x_mean
    y_centered = y - y_mean
    covariance = x_centered.T @ y_centered
    u, _s, vt = np.linalg.svd(covariance)
    rot = u @ vt
    if np.linalg.det(rot) < 0.0:
        u[:, -1] *= -1.0
        rot = u @ vt
    x_aligned = x_centered @ rot
    diff = x_aligned - y_centered
    return x_aligned, y_centered, diff, rot


def optimal_rmsd(current: np.ndarray, reference: np.ndarray, cell=None, pbc=None) -> float:
    cur = unwrap_cluster(current, cell=cell, pbc=pbc)
    ref = unwrap_cluster(reference, cell=cell, pbc=pbc)
    _aligned, _ref_centered, diff, _rot = kabsch_align(cur, ref)
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def rmsd_gradient(current: np.ndarray, reference: np.ndarray, cell=None, pbc=None, eps: float = 1e-12):
    cur = unwrap_cluster(current, cell=cell, pbc=pbc)
    ref = unwrap_cluster(reference, cell=cell, pbc=pbc)
    aligned, ref_centered, diff, rot = kabsch_align(cur, ref)
    n_atoms = max(cur.shape[0], 1)
    rmsd_sq = float(np.mean(np.sum(diff * diff, axis=1)))
    rmsd = float(np.sqrt(max(rmsd_sq, 0.0)))
    grad_q_aligned = 2.0 * diff / n_atoms
    grad_current = grad_q_aligned @ rot.T
    grad_current -= grad_current.mean(axis=0)
    if rmsd < eps:
        grad_rmsd = np.zeros_like(grad_current)
    else:
        grad_rmsd = grad_current / (2.0 * rmsd)
    return rmsd, grad_current, grad_rmsd


def selected_positions(atoms: Atoms, atom_indices=None) -> np.ndarray:
    positions = atoms.get_positions()
    if atom_indices is None:
        return positions
    return positions[np.asarray(atom_indices, dtype=int)]


def selected_cell_pbc(atoms: Atoms, use_pbc: bool):
    if not use_pbc:
        return None, None
    return atoms.cell.array, atoms.pbc


def minimum_pair_distance(atoms: Atoms) -> float:
    n_atoms = len(atoms)
    if n_atoms < 2:
        return float("inf")
    positions = atoms.get_positions()
    min_dist = float("inf")
    cell = atoms.cell.array
    pbc = atoms.pbc
    for i in range(n_atoms - 1):
        disp = positions[i + 1 :] - positions[i]
        if np.asarray(pbc, dtype=bool).any():
            disp = minimum_image_displacement(disp, cell, pbc)
        dist = np.linalg.norm(disp, axis=1)
        local_min = float(np.min(dist))
        if local_min < min_dist:
            min_dist = local_min
    return min_dist


def _sigma_matrix(
    numbers: np.ndarray,
    sigma_scale_default: float = 1.15,
    sigma_scale_hydrogen: float | None = None,
    sigma_scale_metal: float | None = None,
    sigma_mode: str = "covalent",
) -> np.ndarray:
    nums = np.asarray(numbers, dtype=int)
    if sigma_mode == "paper-organic":
        sigma = _paper_organic_sigma_matrix(nums)
        covalent = _sigma_matrix(
            nums,
            sigma_scale_default=sigma_scale_default,
            sigma_scale_hydrogen=sigma_scale_hydrogen,
            sigma_scale_metal=sigma_scale_metal,
            sigma_mode="covalent",
        )
        return np.where(np.isfinite(sigma), sigma, covalent)
    if sigma_mode != "covalent":
        raise ValueError("sigma_mode must be 'covalent' or 'paper-organic'")
    scale_h = sigma_scale_default if sigma_scale_hydrogen is None else sigma_scale_hydrogen
    scale_m = sigma_scale_default if sigma_scale_metal is None else sigma_scale_metal
    radii = covalent_radii[nums]
    sigma = radii[:, None] + radii[None, :]
    scale = np.full_like(sigma, float(sigma_scale_default), dtype=float)
    hydrogen = (nums[:, None] == 1) | (nums[None, :] == 1)
    metal = (nums[:, None] > 20) | (nums[None, :] > 20)
    scale[hydrogen] = float(scale_h)
    scale[metal] = float(scale_m)
    return np.maximum(scale * sigma, 1e-12)


def _paper_organic_sigma_matrix(numbers: np.ndarray) -> np.ndarray:
    pair_sigmas = {
        ("C", "C"): 1.7,
        ("C", "O"): 1.6,
        ("O", "O"): 1.6,
        ("C", "H"): 1.2,
        ("H", "O"): 1.2,
        ("H", "H"): 1.2,
    }
    symbols = [chemical_symbols[int(num)] for num in numbers]
    sigma = np.full((len(symbols), len(symbols)), np.nan, dtype=float)
    for i, sym_i in enumerate(symbols):
        for j, sym_j in enumerate(symbols):
            key = tuple(sorted((sym_i, sym_j)))
            if key in pair_sigmas:
                sigma[i, j] = pair_sigmas[key]
    return sigma


def _switch_value_derivative(x: np.ndarray, switch_m: int, switch_n: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    if switch_n is None:
        m = int(switch_m)
        x_m = np.power(x, m)
        value = 1.0 / (1.0 + x_m)
        derivative = -m * np.power(x, m - 1) / np.square(1.0 + x_m)
        return value, derivative

    n = int(switch_n)
    m = int(switch_m)
    if n <= 0 or m <= 0 or n == m:
        raise ValueError("switch_n and switch_m must be positive and different")
    x_n = np.power(x, n)
    x_m = np.power(x, m)
    numerator = 1.0 - x_n
    denominator = 1.0 - x_m
    value = np.empty_like(x, dtype=float)
    derivative = np.empty_like(x, dtype=float)
    near = np.isclose(x, 1.0, rtol=0.0, atol=1e-8)
    value[near] = n / m
    derivative[near] = n * (n - m) / (2.0 * m)
    away = ~near
    value[away] = numerator[away] / denominator[away]
    derivative[away] = (
        -n * np.power(x[away], n - 1) * denominator[away]
        + m * np.power(x[away], m - 1) * numerator[away]
    ) / np.square(denominator[away])
    return value, derivative


def smooth_adjacency_matrix(
    positions: np.ndarray,
    numbers: np.ndarray,
    sigma_scale_default: float = 1.15,
    sigma_scale_hydrogen: float | None = None,
    sigma_scale_metal: float | None = None,
    sigma_mode: str = "covalent",
    switch_n: int | None = None,
    switch_m: int = 6,
    cell=None,
    pbc=None,
) -> np.ndarray:
    """Return a smooth coordination-number adjacency matrix without self loops."""
    coords = np.asarray(positions, dtype=float)
    disp = coords[:, None, :] - coords[None, :, :]
    if cell is not None and pbc is not None and np.asarray(pbc, dtype=bool).any():
        disp = minimum_image_displacement(disp, cell, pbc)
    dist = np.linalg.norm(disp, axis=2)
    sigma = _sigma_matrix(
        np.asarray(numbers, dtype=int),
        sigma_scale_default=sigma_scale_default,
        sigma_scale_hydrogen=sigma_scale_hydrogen,
        sigma_scale_metal=sigma_scale_metal,
        sigma_mode=sigma_mode,
    )
    adjacency, _derivative = _switch_value_derivative(dist / sigma, switch_m=switch_m, switch_n=switch_n)
    np.fill_diagonal(adjacency, 0.0)
    return adjacency


def spectral_cv_values_gradient(
    positions: np.ndarray,
    numbers: np.ndarray,
    k: int = 3,
    sigma_scale_default: float = 1.15,
    sigma_scale_hydrogen: float | None = None,
    sigma_scale_metal: float | None = None,
    sigma_mode: str = "covalent",
    switch_n: int | None = None,
    switch_m: int = 6,
    cell=None,
    pbc=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return descending top-k soft-adjacency eigenvalues and coordinate gradients."""
    coords = np.asarray(positions, dtype=float)
    n_atoms = coords.shape[0]
    if n_atoms == 0:
        return np.zeros(0), np.zeros((0, 0, 3))
    n_keep = min(int(k), n_atoms)
    disp = coords[:, None, :] - coords[None, :, :]
    if cell is not None and pbc is not None and np.asarray(pbc, dtype=bool).any():
        disp = minimum_image_displacement(disp, cell, pbc)
    dist = np.linalg.norm(disp, axis=2)
    sigma = _sigma_matrix(
        np.asarray(numbers, dtype=int),
        sigma_scale_default=sigma_scale_default,
        sigma_scale_hydrogen=sigma_scale_hydrogen,
        sigma_scale_metal=sigma_scale_metal,
        sigma_mode=sigma_mode,
    )
    x = dist / sigma
    adjacency, da_dx = _switch_value_derivative(x, switch_m=switch_m, switch_n=switch_n)
    np.fill_diagonal(adjacency, 0.0)

    eigvals, eigvecs = np.linalg.eigh(adjacency)
    selected = np.arange(n_atoms - 1, n_atoms - n_keep - 1, -1)
    values = eigvals[selected]
    gradients = np.zeros((n_keep, n_atoms, 3), dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        da_dr = da_dx / sigma
        unit = np.divide(disp, dist[:, :, None], out=np.zeros_like(disp), where=dist[:, :, None] > 1e-15)

    for out_idx, eig_idx in enumerate(selected):
        vec = eigvecs[:, eig_idx]
        grad = gradients[out_idx]
        for i in range(n_atoms - 1):
            for j in range(i + 1, n_atoms):
                pair_grad = 2.0 * vec[i] * vec[j] * da_dr[i, j] * unit[i, j]
                grad[i] += pair_grad
                grad[j] -= pair_grad
    return values, gradients
