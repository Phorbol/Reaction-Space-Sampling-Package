import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from nanoreactor.potentials import CommitteePotentialAdapter


class ConstantCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, energy, force_x):
        super().__init__()
        self.energy = energy
        self.force_x = force_x

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results["energy"] = float(self.energy)
        forces = np.zeros((len(atoms), 3))
        forces[:, 0] = self.force_x
        self.results["forces"] = forces


def test_committee_potential_returns_mean_forces_and_disagreement_metadata():
    atoms = Atoms("He2", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    adapter = CommitteePotentialAdapter(
        calculators=[
            ConstantCalculator(energy=1.0, force_x=0.0),
            ConstantCalculator(energy=1.4, force_x=0.4),
        ]
    )

    result = adapter.compute(atoms)

    assert np.isclose(result.energy_eV, 1.2)
    assert np.allclose(result.forces_eV_A[:, 0], 0.2)
    assert np.isclose(result.metadata["energy_disagreement_eV"], 0.4)
    assert np.isclose(result.metadata["force_disagreement_eV_A"], 0.4)
    assert result.metadata["n_committee"] == 2
