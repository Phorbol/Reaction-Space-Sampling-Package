import numpy as np
from ase import Atoms

from nanoreactor.biases import LogFermiSphereWall
from nanoreactor.state import ReactorState


def finite_difference_force(bias, atoms, atom_index, axis, eps=1e-5):
    plus = atoms.copy()
    minus = atoms.copy()
    plus.positions[atom_index, axis] += eps
    minus.positions[atom_index, axis] -= eps
    e_plus = bias.energy_forces(plus, ReactorState.initial()).energy_eV
    e_minus = bias.energy_forces(minus, ReactorState.initial()).energy_eV
    return -(e_plus - e_minus) / (2.0 * eps)


def test_origin_logfermi_wall_force_matches_finite_difference():
    atoms = Atoms("He2", positions=[[1.2, 0.1, 0.0], [2.4, -0.2, 0.3]])
    wall = LogFermiSphereWall(radius_A=1.8, temperature_K=1200.0, beta_A_inv=4.0, center="origin")

    result = wall.energy_forces(atoms, ReactorState.initial())

    assert result.energy_eV > 0.0
    assert result.forces_eV_A.shape == (2, 3)
    fd = finite_difference_force(wall, atoms, atom_index=1, axis=0)
    assert np.isclose(result.forces_eV_A[1, 0], fd, rtol=1e-5, atol=1e-6)


def test_com_logfermi_wall_has_zero_total_force_and_matches_finite_difference():
    atoms = Atoms("He2", positions=[[-1.0, 0.0, 0.0], [2.0, 0.2, 0.0]])
    wall = LogFermiSphereWall(radius_A=0.8, temperature_K=2000.0, beta_A_inv=5.0, center="com")

    result = wall.energy_forces(atoms, ReactorState.initial())

    assert np.linalg.norm(result.forces_eV_A.sum(axis=0)) < 1e-12
    fd = finite_difference_force(wall, atoms, atom_index=0, axis=1)
    assert np.isclose(result.forces_eV_A[0, 1], fd, rtol=1e-5, atol=1e-6)


def test_logfermi_wall_can_act_only_on_selected_atoms():
    atoms = Atoms("He2", positions=[[8.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    selected_wall = LogFermiSphereWall(
        radius_A=1.0,
        temperature_K=1000.0,
        beta_A_inv=4.0,
        center="origin",
        atom_indices=[1],
    )
    full_wall = LogFermiSphereWall(radius_A=1.0, temperature_K=1000.0, beta_A_inv=4.0, center="origin")

    selected = selected_wall.energy_forces(atoms, ReactorState.initial())
    full = full_wall.energy_forces(atoms, ReactorState.initial())

    assert np.allclose(selected.forces_eV_A[0], 0.0)
    assert np.linalg.norm(selected.forces_eV_A[1]) > 0.0
    assert selected.energy_eV < full.energy_eV


def test_com_logfermi_wall_unwraps_periodic_selected_cluster_across_boundary():
    atoms = Atoms(
        "He2",
        positions=[[0.1, 0.0, 0.0], [9.9, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    wall = LogFermiSphereWall(
        radius_A=0.3,
        temperature_K=300.0,
        beta_A_inv=6.0,
        center="com",
        atom_indices=[0, 1],
    )

    result = wall.energy_forces(atoms, ReactorState.initial())

    assert result.energy_eV < 0.05
    assert np.linalg.norm(result.forces_eV_A.sum(axis=0)) < 1e-12
