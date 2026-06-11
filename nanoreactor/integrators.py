from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase import Atoms
from ase.units import fs, kB


@dataclass
class LangevinIntegrator:
    timestep_fs: float = 0.5
    temperature_K: float = 800.0
    friction_ps_inv: float = 10.0
    seed: int | None = None
    frozen_atom_indices: list[int] | None = None

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.velocities_A_fs: np.ndarray | None = None

    def _frozen_mask(self, atoms: Atoms) -> np.ndarray:
        mask = np.zeros(len(atoms), dtype=bool)
        if self.frozen_atom_indices is not None:
            mask[np.asarray(self.frozen_atom_indices, dtype=int)] = True
        return mask

    def initialize(self, atoms: Atoms) -> None:
        if self.velocities_A_fs is not None:
            return
        masses = atoms.get_masses()
        sigma = np.sqrt(kB * self.temperature_K / np.maximum(masses, 1e-12))
        velocities = self.rng.normal(0.0, sigma[:, None], size=(len(atoms), 3))
        frozen = self._frozen_mask(atoms)
        velocities[frozen] = 0.0
        mobile = ~frozen
        atoms.set_momenta(masses[:, None] * velocities)
        self._remove_mobile_com_momentum(atoms)
        self.velocities_A_fs = atoms.get_momenta() / masses[:, None]

    def _remove_mobile_com_momentum(self, atoms: Atoms) -> None:
        frozen = self._frozen_mask(atoms)
        mobile = ~frozen
        if np.count_nonzero(mobile) <= 1:
            return
        momenta = atoms.get_momenta()
        momenta[mobile] -= momenta[mobile].sum(axis=0) / np.count_nonzero(mobile)
        momenta[frozen] = 0.0
        atoms.set_momenta(momenta)

    def kinetic_temperature(self, atoms: Atoms) -> float:
        if self.velocities_A_fs is None or len(atoms) == 0:
            return 0.0
        frozen = self._frozen_mask(atoms)
        mobile = ~frozen
        n_mobile = int(np.count_nonzero(mobile))
        if n_mobile == 0:
            return 0.0
        masses = atoms.get_masses()
        momenta = atoms.get_momenta()
        if np.any(frozen):
            kinetic_momenta = momenta[mobile]
            dof = 3 * n_mobile
        else:
            kinetic_momenta = momenta[mobile] - momenta[mobile].sum(axis=0) / n_mobile
            dof = max(1, 3 * n_mobile - 3)
        kinetic = 0.5 * np.sum(kinetic_momenta * kinetic_momenta / masses[mobile, None])
        return float(2.0 * kinetic / (dof * kB))

    def step(self, atoms: Atoms, forces_eV_A: np.ndarray) -> float:
        self.initialize(atoms)
        dt = self.timestep_fs * fs
        masses = atoms.get_masses()
        momenta = atoms.get_momenta()
        frozen = self._frozen_mask(atoms)
        mobile = ~frozen
        damping = np.exp(-self.friction_ps_inv * self.timestep_fs / 1000.0)
        momenta = (momenta + dt * forces_eV_A) * damping
        if self.temperature_K > 0.0 and damping < 1.0 and np.any(mobile):
            sigma_p = np.sqrt(masses * kB * self.temperature_K * (1.0 - damping * damping))
            momenta[mobile] += self.rng.normal(0.0, sigma_p[mobile, None], size=(np.count_nonzero(mobile), 3))
        momenta[frozen] = 0.0
        positions = atoms.get_positions()
        positions[mobile] = positions[mobile] + dt * momenta[mobile] / masses[mobile, None]
        atoms.set_positions(positions)
        atoms.set_momenta(momenta)
        self.velocities_A_fs = momenta / masses[:, None]
        return self.kinetic_temperature(atoms)
