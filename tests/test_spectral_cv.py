import numpy as np
from ase import Atoms
from ase.data import covalent_radii

from nanoreactor.biases import SpectralCVReferenceListBias
from nanoreactor.geometry import smooth_adjacency_matrix, spectral_cv_values_gradient
from nanoreactor.state import ReactorState


def rotation_z(theta):
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def test_smooth_adjacency_uses_coordination_switching_length_scale():
    numbers = np.array([1, 1])
    sigma = 1.15 * (covalent_radii[1] + covalent_radii[1])
    positions = np.array([[0.0, 0.0, 0.0], [sigma, 0.0, 0.0]])

    adjacency = smooth_adjacency_matrix(positions, numbers, sigma_scale_default=1.15, switch_m=6)

    assert np.allclose(np.diag(adjacency), 0.0)
    assert np.allclose(adjacency, adjacency.T)
    assert np.isclose(adjacency[0, 1], 0.5)


def test_smooth_adjacency_supports_paper_organic_sigmas_and_switch_exponents():
    atoms = Atoms("COH", positions=[[0.0, 0.0, 0.0], [1.6, 0.0, 0.0], [0.0, 1.2, 0.0]])

    adjacency = smooth_adjacency_matrix(
        atoms.positions,
        atoms.numbers,
        sigma_mode="paper-organic",
        switch_n=6,
        switch_m=10,
    )

    assert np.isclose(adjacency[0, 1], 0.6)
    assert np.isclose(adjacency[0, 2], 0.6)
    assert adjacency[1, 2] < 0.6


def test_spectral_cv_is_rotation_translation_and_permutation_invariant():
    atoms = Atoms("COH", positions=[[0.0, 0.0, 0.0], [1.2, 0.1, 0.0], [0.2, 0.9, 0.1]])
    values, _gradient = spectral_cv_values_gradient(atoms.positions, atoms.numbers, k=3)

    transformed = atoms.copy()
    transformed.positions = atoms.positions @ rotation_z(0.37).T + np.array([2.0, -1.0, 0.4])
    transformed_values, _ = spectral_cv_values_gradient(transformed.positions, transformed.numbers, k=3)

    order = [2, 0, 1]
    permuted_values, _ = spectral_cv_values_gradient(atoms.positions[order], atoms.numbers[order], k=3)

    assert np.allclose(transformed_values, values, atol=1e-12)
    assert np.allclose(permuted_values, values, atol=1e-12)


def test_spectral_cv_gradient_matches_finite_difference():
    atoms = Atoms("H3", positions=[[0.0, 0.0, 0.0], [0.75, 0.0, 0.0], [0.2, 0.7, 0.15]])
    values, gradient = spectral_cv_values_gradient(atoms.positions, atoms.numbers, k=2)

    eps = 1e-6
    plus = atoms.positions.copy()
    minus = atoms.positions.copy()
    plus[2, 2] += eps
    minus[2, 2] -= eps
    values_plus, _ = spectral_cv_values_gradient(plus, atoms.numbers, k=2)
    values_minus, _ = spectral_cv_values_gradient(minus, atoms.numbers, k=2)
    fd = (values_plus - values_minus) / (2.0 * eps)

    assert gradient.shape == (2, len(atoms), 3)
    assert np.allclose(gradient[:, 2, 2], fd, rtol=5e-5, atol=5e-7)
    assert np.all(np.isfinite(values))


def test_spectral_cv_gradient_matches_finite_difference_with_paper_switch():
    atoms = Atoms("COH", positions=[[0.0, 0.0, 0.0], [1.35, 0.2, 0.0], [0.15, 1.05, 0.1]])
    values, gradient = spectral_cv_values_gradient(
        atoms.positions,
        atoms.numbers,
        k=2,
        sigma_mode="paper-organic",
        switch_n=6,
        switch_m=10,
    )

    eps = 1e-6
    plus = atoms.positions.copy()
    minus = atoms.positions.copy()
    plus[1, 0] += eps
    minus[1, 0] -= eps
    values_plus, _ = spectral_cv_values_gradient(
        plus,
        atoms.numbers,
        k=2,
        sigma_mode="paper-organic",
        switch_n=6,
        switch_m=10,
    )
    values_minus, _ = spectral_cv_values_gradient(
        minus,
        atoms.numbers,
        k=2,
        sigma_mode="paper-organic",
        switch_n=6,
        switch_m=10,
    )
    fd = (values_plus - values_minus) / (2.0 * eps)

    assert np.allclose(gradient[:, 1, 0], fd, rtol=5e-5, atol=5e-7)
    assert np.all(np.isfinite(values))


def test_spectral_reference_list_bias_force_matches_finite_difference():
    atoms = Atoms("H3", positions=[[0.0, 0.0, 0.0], [0.75, 0.0, 0.0], [0.2, 0.7, 0.0]])
    displaced = atoms.copy()
    displaced.positions[2, 2] = 0.15
    bias = SpectralCVReferenceListBias(kpush_eV=0.4, alpha=3.0, k_eigenvalues=2, damping_kappa=0.0)
    bias.add_reference(atoms)

    result = bias.energy_forces(displaced, ReactorState.initial())

    eps = 1e-5
    plus = displaced.copy()
    minus = displaced.copy()
    plus.positions[2, 2] += eps
    minus.positions[2, 2] -= eps
    e_plus = bias.energy_forces(plus, ReactorState.initial()).energy_eV
    e_minus = bias.energy_forces(minus, ReactorState.initial()).energy_eV
    fd_force = -(e_plus - e_minus) / (2.0 * eps)

    assert np.isclose(result.forces_eV_A[2, 2], fd_force, rtol=2e-4, atol=2e-5)
    assert result.components["spectral_cv_n_refs"] == 1
    assert result.components["spectral_cv_distance"] > 0.0
