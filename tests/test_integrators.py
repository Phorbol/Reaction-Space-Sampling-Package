import numpy as np
from ase import Atoms
from ase.units import kB

from nanoreactor.integrators import LangevinIntegrator


def test_langevin_integrator_keeps_frozen_atoms_fixed():
    atoms = Atoms("He2", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    integrator = LangevinIntegrator(
        timestep_fs=0.5,
        temperature_K=0.0,
        friction_ps_inv=0.0,
        seed=1,
        frozen_atom_indices=[0],
    )
    forces = np.array([[10.0, 0.0, 0.0], [10.0, 0.0, 0.0]])

    integrator.step(atoms, forces)

    assert np.allclose(atoms.positions[0], [0.0, 0.0, 0.0])
    assert np.allclose(atoms.get_momenta()[0], [0.0, 0.0, 0.0])
    assert atoms.positions[1, 0] > 1.0
    assert atoms.get_momenta()[1, 0] > 0.0


def test_langevin_integrator_injects_thermal_noise_each_step():
    atoms = Atoms("He2", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    atoms.set_momenta(np.zeros((2, 3)))
    integrator = LangevinIntegrator(
        timestep_fs=0.5,
        temperature_K=300.0,
        friction_ps_inv=20.0,
        seed=3,
    )
    integrator.velocities_A_fs = np.zeros((2, 3))

    temperature = integrator.step(atoms, np.zeros((2, 3)))

    assert temperature > 0.0
    assert np.linalg.norm(atoms.get_momenta()) > 0.0


def test_kinetic_temperature_counts_only_mobile_degrees_of_freedom():
    atoms = Atoms(
        "He4",
        positions=[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ],
    )
    masses = atoms.get_masses()
    target_temperature = 300.0
    mobile_momentum = np.sqrt(3.0 * masses[2] * kB * target_temperature)
    atoms.set_momenta(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [mobile_momentum, 0.0, 0.0],
            [mobile_momentum, 0.0, 0.0],
        ]
    )
    integrator = LangevinIntegrator(
        timestep_fs=0.5,
        temperature_K=0.0,
        friction_ps_inv=0.0,
        frozen_atom_indices=[0, 1],
    )
    integrator.velocities_A_fs = atoms.get_momenta() / masses[:, None]

    assert np.isclose(integrator.kinetic_temperature(atoms), target_temperature)


def test_kinetic_temperature_removes_com_motion_when_no_atoms_are_frozen():
    atoms = Atoms("He2", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    atoms.set_momenta([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    integrator = LangevinIntegrator(
        timestep_fs=0.5,
        temperature_K=0.0,
        friction_ps_inv=0.0,
    )
    masses = atoms.get_masses()
    integrator.velocities_A_fs = atoms.get_momenta() / masses[:, None]

    assert integrator.kinetic_temperature(atoms) == 0.0
