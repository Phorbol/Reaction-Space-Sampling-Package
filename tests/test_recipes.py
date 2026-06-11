import numpy as np
from ase import Atoms
from ase.calculators.emt import EMT
from ase.units import Hartree

from nanoreactor.recipes import NanoReactorConfig, build_nanoreactor, radius_from_density


def test_radius_from_density_is_positive_and_scales_with_mass():
    water = Atoms("OH2", positions=[[0, 0, 0], [0.95, 0, 0], [-0.2, 0.9, 0]])
    methane = Atoms("CH4", positions=np.zeros((5, 3)))

    r_water = radius_from_density(water, density_g_cm3=3.0)
    r_methane = radius_from_density(methane, density_g_cm3=3.0)

    assert r_water > 0.0
    assert r_methane > 0.0
    assert r_water > r_methane


def test_build_nanoreactor_with_existing_ase_calculator(tmp_path):
    atoms = Atoms("Cu2", positions=[[0, 0, 0], [2.4, 0, 0]])
    atoms.calc = EMT()
    config = NanoReactorConfig(
        output_dir=tmp_path,
        steps=2,
        timestep_fs=0.25,
        temperature_K=100.0,
        wall_radius_A=6.0,
        wall_temperature_K=300.0,
        rmsd_kpush_eV=0.1,
        rmsd_alpha_A_inv2=1.0,
        reference_dump_interval_fs=0.25,
        reference_rmsd_min_A=0.01,
        seed=11,
    )

    driver = build_nanoreactor(atoms, config)
    summary = driver.run(config.steps)

    assert summary["steps"] == 2
    assert (tmp_path / "run_manifest.json").exists()


def test_manifest_includes_calculator_backend_metadata_when_present(tmp_path):
    atoms = Atoms("Cu2", positions=[[0, 0, 0], [2.4, 0, 0]])
    calc = EMT()
    calc.nanoreactor_backend = {"backend": "test", "model_path": "model.pt", "device": "cuda", "dtype": "float32"}
    atoms.calc = calc
    config = NanoReactorConfig(
        output_dir=tmp_path,
        steps=1,
        wall_radius_A=6.0,
        reference_dump_interval_fs=0.25,
        reference_rmsd_min_A=0.01,
        seed=12,
    )

    build_nanoreactor(atoms, config).run(config.steps)

    import json

    manifest = json.loads((tmp_path / "run_manifest.json").read_text())
    assert manifest["calculator"]["backend"]["model_path"] == "model.pt"
    assert manifest["calculator"]["backend"]["device"] == "cuda"


def test_build_nanoreactor_converts_topology_persistence_fs_to_steps(tmp_path):
    atoms = Atoms("Cu2", positions=[[0, 0, 0], [2.4, 0, 0]])
    atoms.calc = EMT()
    config = NanoReactorConfig(
        output_dir=tmp_path,
        steps=1,
        timestep_fs=0.25,
        topology_min_persistence_fs=1.1,
        wall_radius_A=6.0,
    )

    driver = build_nanoreactor(atoms, config)

    assert driver.topology_min_persistence_steps == 5


def test_build_nanoreactor_applies_reactive_indices_to_wall_products_and_topology(tmp_path):
    atoms = Atoms("Cu2H2", positions=[[0, 0, 0], [2.4, 0, 0], [0, 0, 2.0], [0.7, 0, 2.0]])
    atoms.calc = EMT()
    config = NanoReactorConfig(
        output_dir=tmp_path,
        steps=1,
        timestep_fs=0.25,
        wall_radius_A=6.0,
        reactive_atom_indices=[2, 3],
        seed=13,
    )

    driver = build_nanoreactor(atoms, config)

    assert driver.reactive_atom_indices == [2, 3]
    assert driver.biases[0].atom_indices == [2, 3]


def test_build_nanoreactor_scales_rmsd_kpush_from_eh_per_rmsd_atom(tmp_path):
    atoms = Atoms("Cu2H2", positions=[[0, 0, 0], [2.4, 0, 0], [0, 0, 2.0], [0.7, 0, 2.0]])
    atoms.calc = EMT()
    config = NanoReactorConfig(
        output_dir=tmp_path,
        steps=1,
        wall_radius_A=6.0,
        reactive_atom_indices=[0, 1, 2],
        rmsd_atom_indices=[2, 3],
        rmsd_kpush_Eh_per_atom=0.02,
    )

    driver = build_nanoreactor(atoms, config)

    assert np.isclose(driver.biases[1].kpush_eV, 0.02 * Hartree * 2)


def test_build_nanoreactor_scales_spectral_cv_kpush_from_eh_per_atom_independently(tmp_path):
    atoms = Atoms("Cu2H2", positions=[[0, 0, 0], [2.4, 0, 0], [0, 0, 2.0], [0.7, 0, 2.0]])
    atoms.calc = EMT()
    config = NanoReactorConfig(
        output_dir=tmp_path,
        steps=1,
        wall_radius_A=6.0,
        cv_mode="rmsd+graph",
        rmsd_atom_indices=[2, 3],
        rmsd_kpush_Eh_per_atom=0.02,
        spectral_cv_kpush_Eh_per_atom=0.005,
        spectral_cv_kpush_eV=0.6,
    )

    driver = build_nanoreactor(atoms, config)

    assert np.isclose(driver.biases[1].kpush_eV, 0.02 * Hartree * 2)
    assert np.isclose(driver.biases[2].kpush_eV, 0.005 * Hartree * 2)


def test_build_nanoreactor_auto_enables_spectral_cv_from_eh_per_atom(tmp_path):
    atoms = Atoms("Cu2H2", positions=[[0, 0, 0], [2.4, 0, 0], [0, 0, 2.0], [0.7, 0, 2.0]])
    atoms.calc = EMT()
    config = NanoReactorConfig(
        output_dir=tmp_path,
        steps=1,
        wall_radius_A=6.0,
        cv_mode="auto",
        rmsd_atom_indices=[2, 3],
        spectral_cv_kpush_Eh_per_atom=0.005,
    )

    driver = build_nanoreactor(atoms, config)

    assert [bias.__class__.__name__ for bias in driver.biases] == [
        "LogFermiSphereWall",
        "RMSDReferenceListBias",
        "SpectralCVReferenceListBias",
    ]
    assert np.isclose(driver.biases[2].kpush_eV, 0.005 * Hartree * 2)


def test_build_nanoreactor_passes_rmsd_damping_kappa(tmp_path):
    atoms = Atoms("Cu2", positions=[[0, 0, 0], [2.4, 0, 0]])
    atoms.calc = EMT()
    config = NanoReactorConfig(
        output_dir=tmp_path,
        steps=1,
        wall_radius_A=6.0,
        rmsd_damping_kappa=0.03,
    )

    driver = build_nanoreactor(atoms, config)

    assert driver.biases[1].damping_kappa == 0.03


def test_build_nanoreactor_passes_topology_aware_fragment_internal_flags(tmp_path):
    atoms = Atoms("Cu2", positions=[[0, 0, 0], [2.4, 0, 0]])
    atoms.calc = EMT()
    config = NanoReactorConfig(
        output_dir=tmp_path,
        steps=1,
        wall_radius_A=6.0,
        rmsd_topology_aware=False,
        rmsd_fragment_internal=False,
    )

    driver = build_nanoreactor(atoms, config)

    assert driver.biases[1].topology_aware is False
    assert driver.biases[1].fragment_internal_rmsd is False


def test_build_nanoreactor_can_enable_spectral_cv_bias(tmp_path):
    atoms = Atoms("H3", positions=[[0.0, 0.0, 0.0], [0.75, 0.0, 0.0], [0.2, 0.7, 0.0]])
    atoms.calc = EMT()
    config = NanoReactorConfig(
        output_dir=tmp_path,
        steps=1,
        wall_radius_A=6.0,
        spectral_cv_kpush_eV=0.05,
        spectral_cv_alpha=2.5,
        spectral_cv_k_eigenvalues=2,
        reference_dump_interval_fs=0.25,
        reference_rmsd_min_A=0.0,
    )

    driver = build_nanoreactor(atoms, config)
    summary = driver.run(config.steps)

    assert [bias.__class__.__name__ for bias in driver.biases] == [
        "LogFermiSphereWall",
        "RMSDReferenceListBias",
        "SpectralCVReferenceListBias",
    ]
    assert driver.reference_manager.linked_biases[0].n_refs == summary["n_refs"]
    import json

    manifest = json.loads((tmp_path / "run_manifest.json").read_text())
    assert "SpectralCVReferenceListBias" in [item["class"] for item in manifest["biases"]]
    assert "spectral_cv_bias_energy_eV" in (tmp_path / "bias.csv").read_text()


def test_build_nanoreactor_cv_mode_controls_runtime_biases(tmp_path):
    atoms = Atoms("H3", positions=[[0.0, 0.0, 0.0], [0.75, 0.0, 0.0], [0.2, 0.7, 0.0]])
    atoms.calc = EMT()

    graph_only = build_nanoreactor(
        atoms,
        NanoReactorConfig(
            output_dir=tmp_path / "graph",
            wall_radius_A=6.0,
            cv_mode="graph",
            rmsd_kpush_eV=0.4,
            spectral_cv_kpush_eV=0.2,
        ),
    )
    rmsd_only = build_nanoreactor(
        atoms,
        NanoReactorConfig(
            output_dir=tmp_path / "rmsd",
            wall_radius_A=6.0,
            cv_mode="rmsd",
            rmsd_kpush_eV=0.4,
            spectral_cv_kpush_eV=0.2,
        ),
    )
    both = build_nanoreactor(
        atoms,
        NanoReactorConfig(
            output_dir=tmp_path / "both",
            wall_radius_A=6.0,
            cv_mode="rmsd+graph",
            rmsd_kpush_eV=0.4,
            spectral_cv_kpush_eV=0.2,
        ),
    )

    assert [bias.__class__.__name__ for bias in graph_only.biases] == [
        "LogFermiSphereWall",
        "SpectralCVReferenceListBias",
    ]
    assert [bias.__class__.__name__ for bias in rmsd_only.biases] == [
        "LogFermiSphereWall",
        "RMSDReferenceListBias",
    ]
    assert [bias.__class__.__name__ for bias in both.biases] == [
        "LogFermiSphereWall",
        "RMSDReferenceListBias",
        "SpectralCVReferenceListBias",
    ]


def test_build_nanoreactor_rmsd_mode_controls_matching_style(tmp_path):
    atoms = Atoms("H3", positions=[[0.0, 0.0, 0.0], [0.75, 0.0, 0.0], [0.2, 0.7, 0.0]])
    atoms.calc = EMT()

    fragment = build_nanoreactor(atoms, NanoReactorConfig(output_dir=tmp_path / "fragment", wall_radius_A=6.0, rmsd_mode="fragment-topology"))
    global_topology = build_nanoreactor(atoms, NanoReactorConfig(output_dir=tmp_path / "global_topology", wall_radius_A=6.0, rmsd_mode="global-topology"))
    global_rmsd = build_nanoreactor(atoms, NanoReactorConfig(output_dir=tmp_path / "global", wall_radius_A=6.0, rmsd_mode="global"))

    assert fragment.reference_manager.bias.topology_aware is True
    assert fragment.reference_manager.bias.fragment_internal_rmsd is True
    assert global_topology.reference_manager.bias.topology_aware is True
    assert global_topology.reference_manager.bias.fragment_internal_rmsd is False
    assert global_rmsd.reference_manager.bias.topology_aware is False
    assert global_rmsd.reference_manager.bias.fragment_internal_rmsd is False


def test_build_nanoreactor_passes_frozen_atom_indices_to_integrator(tmp_path):
    atoms = Atoms("Cu2H2", positions=[[0, 0, 0], [2.4, 0, 0], [0, 0, 2.0], [0.7, 0, 2.0]])
    atoms.calc = EMT()
    config = NanoReactorConfig(
        output_dir=tmp_path,
        steps=1,
        timestep_fs=0.25,
        wall_radius_A=6.0,
        frozen_atom_indices=[0, 1],
    )

    driver = build_nanoreactor(atoms, config)

    assert driver.integrator.frozen_atom_indices == [0, 1]


def test_build_nanoreactor_can_disable_topology_forced_references(tmp_path):
    atoms = Atoms("Cu2H2", positions=[[0, 0, 0], [2.4, 0, 0], [0, 0, 2.0], [0.7, 0, 2.0]])
    atoms.calc = EMT()
    config = NanoReactorConfig(
        output_dir=tmp_path,
        steps=1,
        wall_radius_A=6.0,
        reference_force_topology_changes=False,
    )

    driver = build_nanoreactor(atoms, config)

    assert driver.reference_manager.criteria.force_topology_changes is False
