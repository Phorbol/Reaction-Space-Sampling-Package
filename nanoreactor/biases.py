from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from ase import Atoms
from ase.units import kB

from nanoreactor.geometry import (
    optimal_rmsd,
    rmsd_gradient,
    selected_cell_pbc,
    selected_positions,
    spectral_cv_values_gradient,
    unwrap_cluster,
)
from nanoreactor.state import BiasResult, ReactorState
from nanoreactor.topology import bond_edges, connected_components_from_edges


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x, dtype=float)
    pos = x >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


@dataclass
class LogFermiSphereWall:
    radius_A: float
    temperature_K: float
    beta_A_inv: float = 6.0
    center: str = "origin"
    atom_indices: list[int] | None = None
    name: str = "logfermi_wall"

    def _selected_positions(self, atoms: Atoms) -> tuple[np.ndarray, np.ndarray]:
        all_positions = atoms.get_positions()
        indices = np.arange(len(atoms), dtype=int) if self.atom_indices is None else np.asarray(self.atom_indices, dtype=int)
        positions = all_positions[indices]
        if self.center == "com" and np.asarray(atoms.pbc, dtype=bool).any():
            positions = unwrap_cluster(positions, cell=atoms.cell.array, pbc=atoms.pbc)
        return indices, positions

    def _center(self, atoms: Atoms, indices: np.ndarray, positions: np.ndarray) -> np.ndarray:
        if self.center == "origin":
            return np.zeros(3)
        if self.center == "com":
            masses = atoms.get_masses()[indices]
            return np.average(positions, axis=0, weights=masses)
        raise ValueError("center must be 'origin' or 'com'")

    def energy_forces(self, atoms: Atoms, state: ReactorState) -> BiasResult:
        indices, positions = self._selected_positions(atoms)
        origin = self._center(atoms, indices, positions)
        rel = positions - origin
        radii = np.linalg.norm(rel, axis=1)
        x = self.beta_A_inv * (radii - self.radius_A)
        energy_i = kB * self.temperature_K * _softplus(x)
        d_e_dr = kB * self.temperature_K * self.beta_A_inv * _sigmoid(x)
        directions = rel / np.maximum(radii[:, None], 1e-15)
        grad = d_e_dr[:, None] * directions
        if self.center == "com":
            masses = atoms.get_masses()[indices]
            total_mass = float(np.sum(masses))
            grad_center = np.sum(grad, axis=0)
            grad = grad - (masses[:, None] / total_mass) * grad_center
        forces = np.zeros((len(atoms), 3), dtype=float)
        forces[indices] = -grad
        energy = float(np.sum(energy_i))
        return BiasResult(
            name=self.name,
            energy_eV=energy,
            forces_eV_A=forces,
            components={"wall_energy_eV": energy, "wall_center": self.center},
        )


@dataclass
class RMSDReferenceListBias:
    kpush_eV: float
    alpha_A_inv2: float
    max_refs: int = 30
    atom_indices: list[int] | None = None
    use_pbc: bool = False
    damping_kappa: float = 0.03
    topology_aware: bool = True
    fragment_internal_rmsd: bool = True
    name: str = "rmsd_reference_list"
    references: list[np.ndarray] = field(default_factory=list)
    reference_steps: list[int] = field(default_factory=list)
    reference_topology_keys: list[tuple[tuple[int, int], ...] | None] = field(default_factory=list)
    reference_components: list[list[list[int]] | None] = field(default_factory=list)

    @property
    def n_refs(self) -> int:
        return len(self.references)

    def _damping_factor(self, age_steps: int) -> float:
        if self.damping_kappa <= 0.0:
            return 1.0
        return float(np.tanh(0.5 * self.damping_kappa * max(0, age_steps)))

    def _selected_global_indices(self, atoms: Atoms) -> list[int]:
        if self.atom_indices is None:
            return list(range(len(atoms)))
        return [int(i) for i in self.atom_indices]

    def _topology_key_components(self, atoms: Atoms) -> tuple[tuple[tuple[int, int], ...] | None, list[list[int]] | None]:
        if not self.topology_aware and not self.fragment_internal_rmsd:
            return None, None
        selected_globals = self._selected_global_indices(atoms)
        local_index = {global_idx: local_idx for local_idx, global_idx in enumerate(selected_globals)}
        edges = bond_edges(atoms, atom_indices=selected_globals)
        global_components = connected_components_from_edges(edges, selected_globals, len(atoms))
        local_components = [[local_index[idx] for idx in component] for component in global_components]
        key = tuple(tuple(component) for component in local_components) if self.topology_aware else None
        return key, local_components

    @staticmethod
    def _component_rmsd_gradient(
        coords: np.ndarray,
        ref: np.ndarray,
        components: list[list[int]] | None,
        cell=None,
        pbc=None,
    ) -> tuple[float, np.ndarray]:
        if components is None:
            rmsd, grad_q, _grad_rmsd = rmsd_gradient(coords, ref, cell=cell, pbc=pbc)
            return rmsd, grad_q
        grad_q_total = np.zeros_like(coords)
        weighted_q = 0.0
        total_weight = 0
        for component in components:
            if len(component) < 2:
                continue
            idx = np.asarray(component, dtype=int)
            rmsd, grad_q, _grad_rmsd = rmsd_gradient(coords[idx], ref[idx], cell=cell, pbc=pbc)
            weight = len(component)
            weighted_q += weight * rmsd * rmsd
            total_weight += weight
            grad_q_total[idx] += weight * grad_q
        if total_weight == 0:
            return 0.0, grad_q_total
        grad_q_total /= total_weight
        return float(np.sqrt(max(weighted_q / total_weight, 0.0))), grad_q_total

    def add_reference(self, atoms: Atoms, step: int = 0) -> None:
        coords = selected_positions(atoms, self.atom_indices).copy()
        topology_key, components = self._topology_key_components(atoms)
        self.references.append(coords)
        self.reference_steps.append(int(step))
        self.reference_topology_keys.append(topology_key)
        self.reference_components.append(components)
        while len(self.references) > self.max_refs:
            self.references.pop(0)
            self.reference_steps.pop(0)
            self.reference_topology_keys.pop(0)
            self.reference_components.pop(0)

    def pop_oldest(self) -> None:
        if self.references:
            self.references.pop(0)
            self.reference_steps.pop(0)
            self.reference_topology_keys.pop(0)
            self.reference_components.pop(0)

    def min_rmsd(self, atoms: Atoms) -> float:
        if not self.references:
            return float("inf")
        coords = selected_positions(atoms, self.atom_indices)
        cell, pbc = selected_cell_pbc(atoms, self.use_pbc)
        topology_key, components = self._topology_key_components(atoms)
        if len(self.reference_topology_keys) < len(self.references):
            self.reference_topology_keys.extend([None] * (len(self.references) - len(self.reference_topology_keys)))
        if len(self.reference_components) < len(self.references):
            self.reference_components.extend([None] * (len(self.references) - len(self.reference_components)))
        rmsds = []
        for ref, ref_key, ref_components in zip(
            self.references,
            self.reference_topology_keys,
            self.reference_components,
            strict=True,
        ):
            if self.topology_aware and ref_key != topology_key:
                continue
            if self.fragment_internal_rmsd:
                rmsd, _grad_q = self._component_rmsd_gradient(coords, ref, ref_components or components, cell=cell, pbc=pbc)
            else:
                rmsd = optimal_rmsd(coords, ref, cell=cell, pbc=pbc)
            rmsds.append(rmsd)
        return min(rmsds) if rmsds else float("inf")

    def energy_forces(self, atoms: Atoms, state: ReactorState) -> BiasResult:
        total_forces = np.zeros((len(atoms), 3), dtype=float)
        if not self.references:
            return BiasResult(
                name=self.name,
                energy_eV=0.0,
                forces_eV_A=total_forces,
                components={
                    "n_refs": 0,
                    "min_rmsd_A": float("inf"),
                    "rmsd_bias_energy_eV": 0.0,
                    "undamped_rmsd_bias_energy_eV": 0.0,
                    "rmsd_damping_factor": 1.0,
                    "steps_since_last_gaussian": -1,
                    "matched_topology_refs": 0,
                    "total_refs": 0,
                    "fragment_count": 0,
                },
            )

        coords = selected_positions(atoms, self.atom_indices)
        cell, pbc = selected_cell_pbc(atoms, self.use_pbc)
        topology_key, components = self._topology_key_components(atoms)
        selected_forces = np.zeros_like(coords)
        total_energy = 0.0
        undamped_total_energy = 0.0
        min_rmsd = float("inf")
        if len(self.reference_steps) < len(self.references):
            self.reference_steps.extend([0] * (len(self.references) - len(self.reference_steps)))
        if len(self.reference_topology_keys) < len(self.references):
            self.reference_topology_keys.extend([None] * (len(self.references) - len(self.reference_topology_keys)))
        if len(self.reference_components) < len(self.references):
            self.reference_components.extend([None] * (len(self.references) - len(self.reference_components)))
        matched_refs = 0
        for ref, ref_step, ref_key, ref_components in zip(
            self.references,
            self.reference_steps,
            self.reference_topology_keys,
            self.reference_components,
            strict=True,
        ):
            if self.topology_aware and ref_key != topology_key:
                continue
            matched_refs += 1
            if self.fragment_internal_rmsd:
                rmsd, grad_q = self._component_rmsd_gradient(coords, ref, ref_components or components, cell=cell, pbc=pbc)
            else:
                rmsd, grad_q, _grad_rmsd = rmsd_gradient(coords, ref, cell=cell, pbc=pbc)
            q = rmsd * rmsd
            undamped_hill_energy = self.kpush_eV * float(np.exp(-self.alpha_A_inv2 * q))
            damping = self._damping_factor(state.step - ref_step)
            hill_energy = damping * undamped_hill_energy
            undamped_total_energy += undamped_hill_energy
            total_energy += hill_energy
            min_rmsd = min(min_rmsd, rmsd)
            grad_energy = -self.alpha_A_inv2 * hill_energy * grad_q
            selected_forces += -grad_energy

        if self.atom_indices is None:
            total_forces += selected_forces
        else:
            total_forces[np.asarray(self.atom_indices, dtype=int)] += selected_forces

        latest_ref_step = max(self.reference_steps) if self.reference_steps else state.step
        steps_since_last_gaussian = max(0, state.step - latest_ref_step)
        latest_damping = self._damping_factor(steps_since_last_gaussian)
        return BiasResult(
            name=self.name,
            energy_eV=float(total_energy),
            forces_eV_A=total_forces,
            components={
                "n_refs": len(self.references),
                "min_rmsd_A": float(min_rmsd),
                "rmsd_bias_energy_eV": float(total_energy),
                "undamped_rmsd_bias_energy_eV": float(undamped_total_energy),
                "rmsd_damping_factor": float(latest_damping),
                "steps_since_last_gaussian": int(steps_since_last_gaussian),
                "matched_topology_refs": int(matched_refs),
                "total_refs": len(self.references),
                "fragment_count": len(components or [list(range(len(coords)))]),
                "latest_ref_factor_eV": float(self.kpush_eV),
            },
        )


@dataclass
class SpectralCVReferenceListBias:
    kpush_eV: float
    alpha: float
    k_eigenvalues: int = 3
    max_refs: int = 30
    atom_indices: list[int] | None = None
    use_pbc: bool = False
    damping_kappa: float = 0.03
    sigma_scale_default: float = 1.15
    sigma_scale_hydrogen: float | None = None
    sigma_scale_metal: float | None = 1.35
    sigma_mode: str = "covalent"
    switch_n: int | None = None
    switch_m: int = 6
    name: str = "spectral_cv_reference_list"
    references: list[np.ndarray] = field(default_factory=list)
    reference_steps: list[int] = field(default_factory=list)

    @property
    def n_refs(self) -> int:
        return len(self.references)

    def _damping_factor(self, age_steps: int) -> float:
        if self.damping_kappa <= 0.0:
            return 1.0
        return float(np.tanh(0.5 * self.damping_kappa * max(0, age_steps)))

    def _values_gradient(self, atoms: Atoms) -> tuple[np.ndarray, np.ndarray]:
        coords = selected_positions(atoms, self.atom_indices)
        numbers = atoms.get_atomic_numbers()
        if self.atom_indices is not None:
            numbers = numbers[np.asarray(self.atom_indices, dtype=int)]
        cell, pbc = selected_cell_pbc(atoms, self.use_pbc)
        return spectral_cv_values_gradient(
            coords,
            numbers,
            k=self.k_eigenvalues,
            sigma_scale_default=self.sigma_scale_default,
            sigma_scale_hydrogen=self.sigma_scale_hydrogen,
            sigma_scale_metal=self.sigma_scale_metal,
            sigma_mode=self.sigma_mode,
            switch_n=self.switch_n,
            switch_m=self.switch_m,
            cell=cell,
            pbc=pbc,
        )

    def add_reference(self, atoms: Atoms, step: int = 0) -> None:
        values, _grad = self._values_gradient(atoms)
        self.references.append(values.copy())
        self.reference_steps.append(int(step))
        while len(self.references) > self.max_refs:
            self.references.pop(0)
            self.reference_steps.pop(0)

    def pop_oldest(self) -> None:
        if self.references:
            self.references.pop(0)
            self.reference_steps.pop(0)

    def min_distance(self, atoms: Atoms) -> float:
        if not self.references:
            return float("inf")
        values, _grad = self._values_gradient(atoms)
        return min(float(np.linalg.norm(values - ref)) for ref in self.references)

    def energy_forces(self, atoms: Atoms, state: ReactorState) -> BiasResult:
        total_forces = np.zeros((len(atoms), 3), dtype=float)
        if not self.references:
            return BiasResult(
                name=self.name,
                energy_eV=0.0,
                forces_eV_A=total_forces,
                components={
                    "spectral_cv_n_refs": 0,
                    "spectral_cv_distance": float("inf"),
                    "spectral_cv_bias_energy_eV": 0.0,
                    "spectral_cv_damping_factor": 1.0,
                },
            )

        values, gradients = self._values_gradient(atoms)
        selected_atom_forces = np.zeros((len(selected_positions(atoms, self.atom_indices)), 3), dtype=float)
        total_energy = 0.0
        min_distance = float("inf")
        latest_ref_step = max(self.reference_steps) if self.reference_steps else state.step
        latest_damping = self._damping_factor(max(0, state.step - latest_ref_step))
        for ref, ref_step in zip(self.references, self.reference_steps, strict=True):
            delta = values - ref
            q = float(np.dot(delta, delta))
            distance = float(np.sqrt(max(q, 0.0)))
            min_distance = min(min_distance, distance)
            damping = self._damping_factor(state.step - ref_step)
            hill_energy = damping * self.kpush_eV * float(np.exp(-self.alpha * q))
            total_energy += hill_energy
            grad_values = -2.0 * self.alpha * hill_energy * delta
            selected_atom_forces += -np.einsum("k,kij->ij", grad_values, gradients)

        if self.atom_indices is None:
            total_forces += selected_atom_forces
        else:
            total_forces[np.asarray(self.atom_indices, dtype=int)] += selected_atom_forces
        components = {
            "spectral_cv_n_refs": len(self.references),
            "spectral_cv_distance": float(min_distance),
            "spectral_cv_bias_energy_eV": float(total_energy),
            "spectral_cv_damping_factor": float(latest_damping),
        }
        for idx, value in enumerate(values, start=1):
            components[f"spectral_lambda_{idx}"] = float(value)
        return BiasResult(
            name=self.name,
            energy_eV=float(total_energy),
            forces_eV_A=total_forces,
            components=components,
        )
