import numpy as np
from ase import Atoms

from nanoreactor.biases import RMSDReferenceListBias
from nanoreactor.geometry import optimal_rmsd
from nanoreactor.state import ReactorState


def rotation_z(theta):
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def test_optimal_rmsd_is_translation_and_rotation_invariant():
    ref = np.array([[0.0, 0.0, 0.0], [1.0, 0.2, 0.0], [0.1, 1.1, 0.3], [0.2, 0.4, 1.0]])
    current = ref @ rotation_z(0.71).T + np.array([4.0, -2.0, 1.5])

    assert optimal_rmsd(current, ref) < 1e-10


def test_optimal_rmsd_unwraps_periodic_cluster_across_boundary():
    ref = np.array([[0.1, 0.0, 0.0], [9.9, 0.0, 0.0], [0.1, 0.2, 0.0]])
    current = np.array([[0.2, 0.0, 0.0], [0.0, 0.0, 0.0], [0.2, 0.2, 0.0]])
    cell = np.diag([10.0, 10.0, 10.0])

    assert optimal_rmsd(current, ref, cell=cell, pbc=[True, True, True]) < 1e-10


def test_rmsd_reference_list_bias_force_matches_finite_difference():
    atoms = Atoms("H3", positions=[[0.0, 0.0, 0.0], [0.75, 0.0, 0.0], [0.2, 0.7, 0.0]])
    displaced = atoms.copy()
    displaced.positions[2, 2] = 0.15
    bias = RMSDReferenceListBias(kpush_eV=0.7, alpha_A_inv2=2.0, max_refs=5, damping_kappa=0.0)
    bias.add_reference(atoms)

    result = bias.energy_forces(displaced, ReactorState.initial())

    eps = 1e-5
    plus = displaced.copy()
    minus = displaced.copy()
    plus.positions[2, 2] += eps
    minus.positions[2, 2] -= eps
    e_plus = bias.energy_forces(plus, ReactorState.initial()).energy_eV
    e_minus = bias.energy_forces(minus, ReactorState.initial()).energy_eV
    fd = -(e_plus - e_minus) / (2.0 * eps)
    assert np.isclose(result.forces_eV_A[2, 2], fd, rtol=2e-4, atol=2e-5)
    assert result.components["n_refs"] == 1
    assert result.components["min_rmsd_A"] > 0.0


def test_rmsd_reference_list_bias_damps_each_new_gaussian_by_age():
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    displaced = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]])
    bias = RMSDReferenceListBias(
        kpush_eV=1.0,
        alpha_A_inv2=0.0,
        max_refs=5,
        damping_kappa=0.03,
    )

    bias.add_reference(atoms, step=10)

    just_added = bias.energy_forces(displaced, ReactorState(step=10))
    one_step_old = bias.energy_forces(displaced, ReactorState(step=11))
    long_after = bias.energy_forces(displaced, ReactorState(step=1010))

    expected_one_step = 2.0 / (1.0 + np.exp(-0.03)) - 1.0
    assert just_added.energy_eV == 0.0
    assert np.isclose(one_step_old.energy_eV, expected_one_step)
    assert long_after.energy_eV > 0.999
    assert just_added.components["rmsd_damping_factor"] == 0.0
    assert just_added.components["steps_since_last_gaussian"] == 0


def test_fragment_internal_rmsd_ignores_relative_fragment_translation():
    atoms = Atoms(
        "H4",
        positions=[
            [0.0, 0.0, 0.0],
            [0.74, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [5.74, 0.0, 0.0],
        ],
    )
    translated_fragments = Atoms(
        "H4",
        positions=[
            [0.0, 0.0, 0.0],
            [0.74, 0.0, 0.0],
            [20.0, 3.0, 0.0],
            [20.74, 3.0, 0.0],
        ],
    )
    bias = RMSDReferenceListBias(
        kpush_eV=1.0,
        alpha_A_inv2=1.0,
        max_refs=5,
        damping_kappa=0.0,
        topology_aware=True,
        fragment_internal_rmsd=True,
    )
    bias.add_reference(atoms)

    result = bias.energy_forces(translated_fragments, ReactorState.initial())

    assert result.components["matched_topology_refs"] == 1
    assert result.components["fragment_count"] == 2
    assert result.components["min_rmsd_A"] < 1e-10
    assert np.isclose(result.energy_eV, 1.0)
    assert np.allclose(result.forces_eV_A, 0.0, atol=1e-10)


def test_topology_aware_rmsd_ignores_references_from_other_bond_graphs():
    intact = Atoms(
        "H4",
        positions=[
            [0.0, 0.0, 0.0],
            [0.74, 0.0, 0.0],
            [1.48, 0.0, 0.0],
            [2.22, 0.0, 0.0],
        ],
    )
    fragmented = Atoms(
        "H4",
        positions=[
            [0.0, 0.0, 0.0],
            [0.74, 0.0, 0.0],
            [8.0, 0.0, 0.0],
            [8.74, 0.0, 0.0],
        ],
    )
    shifted_fragmented = Atoms(
        "H4",
        positions=[
            [0.0, 0.0, 0.0],
            [0.74, 0.0, 0.0],
            [12.0, 0.0, 0.0],
            [12.74, 0.0, 0.0],
        ],
    )
    bias = RMSDReferenceListBias(
        kpush_eV=1.0,
        alpha_A_inv2=1.0,
        max_refs=5,
        damping_kappa=0.0,
        topology_aware=True,
        fragment_internal_rmsd=True,
    )
    bias.add_reference(intact)

    no_match = bias.energy_forces(fragmented, ReactorState.initial())
    bias.add_reference(fragmented)
    matched = bias.energy_forces(shifted_fragmented, ReactorState.initial())

    assert no_match.components["matched_topology_refs"] == 0
    assert no_match.energy_eV == 0.0
    assert matched.components["matched_topology_refs"] == 1
    assert matched.components["total_refs"] == 2
    assert matched.components["min_rmsd_A"] < 1e-10


def test_fragment_partition_matching_keeps_refs_across_single_component_bond_changes():
    chain = Atoms(
        "H4",
        positions=[
            [0.0, 0.0, 0.0],
            [0.74, 0.0, 0.0],
            [1.48, 0.0, 0.0],
            [2.22, 0.0, 0.0],
        ],
    )
    square = Atoms(
        "H4",
        positions=[
            [0.0, 0.0, 0.0],
            [0.74, 0.0, 0.0],
            [0.0, 0.74, 0.0],
            [0.74, 0.74, 0.0],
        ],
    )
    bias = RMSDReferenceListBias(
        kpush_eV=1.0,
        alpha_A_inv2=1.0,
        max_refs=5,
        damping_kappa=0.0,
        topology_aware=True,
        fragment_internal_rmsd=True,
    )
    bias.add_reference(chain)

    result = bias.energy_forces(square, ReactorState.initial())

    assert result.components["fragment_count"] == 1
    assert result.components["matched_topology_refs"] == 1
    assert np.isfinite(result.components["min_rmsd_A"])
    assert result.energy_eV > 0.0
