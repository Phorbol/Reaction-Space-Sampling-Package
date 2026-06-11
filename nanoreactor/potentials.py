from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase import Atoms

from nanoreactor.state import PotentialResult


@dataclass(slots=True)
class ASEPotentialAdapter:
    """Adapter that reads unbiased energy and forces from an ASE calculator."""

    def compute(self, atoms: Atoms) -> PotentialResult:
        if atoms.calc is None:
            raise ValueError("Atoms object has no ASE calculator attached")
        energy = float(atoms.get_potential_energy())
        forces = np.asarray(atoms.get_forces(), dtype=float)
        return PotentialResult(
            energy_eV=energy,
            forces_eV_A=forces,
            metadata={"calculator": atoms.calc.__class__.__name__},
        )


@dataclass(slots=True)
class CommitteePotentialAdapter:
    """Average an ensemble of ASE calculators and report disagreement metrics."""

    calculators: list

    def compute(self, atoms: Atoms) -> PotentialResult:
        if not self.calculators:
            raise ValueError("CommitteePotentialAdapter requires at least one calculator")
        energies = []
        forces = []
        for calc in self.calculators:
            image = atoms.copy()
            image.calc = calc
            energies.append(float(image.get_potential_energy()))
            forces.append(np.asarray(image.get_forces(), dtype=float))
        energy_array = np.asarray(energies, dtype=float)
        force_array = np.asarray(forces, dtype=float)
        mean_energy = float(np.mean(energy_array))
        mean_forces = np.mean(force_array, axis=0)
        energy_disagreement = float(np.max(energy_array) - np.min(energy_array))
        force_span = np.max(force_array, axis=0) - np.min(force_array, axis=0)
        force_disagreement = float(np.max(np.linalg.norm(force_span, axis=1))) if force_span.size else 0.0
        return PotentialResult(
            energy_eV=mean_energy,
            forces_eV_A=mean_forces,
            metadata={
                "calculator": "committee",
                "n_committee": len(self.calculators),
                "energy_disagreement_eV": energy_disagreement,
                "force_disagreement_eV_A": force_disagreement,
                "committee_energy_mean_eV": mean_energy,
            },
        )
