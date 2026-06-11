from ase import Atoms

from nanoreactor.biases import RMSDReferenceListBias, SpectralCVReferenceListBias
from nanoreactor.references import LinkedReferenceCriteria, ReferenceCriteria, ReferenceManager
from nanoreactor.state import ReactorState


def test_reference_manager_adds_only_novel_safe_structures_and_caps_fifo():
    bias = RMSDReferenceListBias(
        kpush_eV=1.0,
        alpha_A_inv2=3.0,
        max_refs=2,
        topology_aware=False,
        fragment_internal_rmsd=False,
    )
    manager = ReferenceManager(
        bias=bias,
        criteria=ReferenceCriteria(
            dump_interval_fs=1.0,
            rmsd_min_A=0.1,
            max_wall_energy_eV=5.0,
            min_pair_distance_A=0.2,
            max_temperature_K=5000.0,
        ),
    )
    atoms = Atoms("He2", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

    manager.initialize(atoms)
    manager.maybe_update(atoms, ReactorState(step=1, time_fs=1.0, temperature_K=300.0), wall_energy_eV=0.0)
    assert bias.n_refs == 1

    moved_1 = atoms.copy()
    moved_1.positions[1, 1] = 0.8
    manager.maybe_update(moved_1, ReactorState(step=2, time_fs=2.0, temperature_K=300.0), wall_energy_eV=0.0)
    assert bias.n_refs == 2

    moved_2 = atoms.copy()
    moved_2.positions[1, 2] = 1.3
    manager.maybe_update(moved_2, ReactorState(step=3, time_fs=3.0, temperature_K=300.0), wall_energy_eV=0.0)
    assert bias.n_refs == 2
    assert manager.stats["added"] == 3
    assert manager.stats["pruned"] == 1

    unsafe = atoms.copy()
    unsafe.positions[1] = [0.05, 0.0, 0.0]
    manager.maybe_update(unsafe, ReactorState(step=4, time_fs=4.0, temperature_K=300.0), wall_energy_eV=0.0)
    assert manager.stats["rejected_bad_geometry"] == 1


def test_reference_manager_can_disable_topology_forced_reference_adds():
    bias = RMSDReferenceListBias(kpush_eV=1.0, alpha_A_inv2=3.0, max_refs=4)
    manager = ReferenceManager(
        bias=bias,
        criteria=ReferenceCriteria(
            dump_interval_fs=10.0,
            rmsd_min_A=0.5,
            force_topology_changes=False,
        ),
    )
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])

    manager.initialize(atoms)
    added = manager.maybe_update(
        atoms,
        ReactorState(step=1, time_fs=1.0, temperature_K=300.0),
        wall_energy_eV=0.0,
        topology_changed=True,
    )

    assert added is False
    assert bias.n_refs == 1
    assert manager.stats["skipped_interval"] == 1


def test_reference_manager_allows_independent_linked_bias_update_frequency():
    atoms = Atoms("H3", positions=[[0.0, 0.0, 0.0], [0.75, 0.0, 0.0], [0.2, 0.7, 0.0]])
    rmsd = RMSDReferenceListBias(kpush_eV=0.2, alpha_A_inv2=1.0, max_refs=5)
    spectral = SpectralCVReferenceListBias(kpush_eV=0.1, alpha=1.0, max_refs=5)
    manager = ReferenceManager(
        bias=rmsd,
        criteria=ReferenceCriteria(dump_interval_fs=1000.0, rmsd_min_A=0.0),
        linked_biases=[spectral],
        linked_criteria=[LinkedReferenceCriteria(dump_interval_fs=0.5, min_distance=-1.0)],
    )
    manager.initialize(atoms)

    updated = manager.maybe_update(
        atoms,
        ReactorState(step=1, time_fs=0.5, temperature_K=300.0),
        wall_energy_eV=0.0,
    )

    assert updated is False
    assert rmsd.n_refs == 1
    assert spectral.n_refs == 2
