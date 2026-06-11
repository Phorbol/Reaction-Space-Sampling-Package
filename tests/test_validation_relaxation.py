import csv

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from nanoreactor.validation import (
    analyze_relaxed_endpoint_topology,
    audit_ts_candidates,
    build_neb_paths,
    extract_ts_candidates,
    probe_irc_connectivity,
    refine_ts_from_neb_paths,
    relax_validation_endpoints,
    run_validation_pipeline,
    validation_event_quality_counts,
    validation_topology_summary_counts,
)


class HarmonicCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, k=1.0):
        super().__init__()
        self.k = k

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        pos = atoms.get_positions()
        self.results["energy"] = 0.5 * self.k * float(np.sum(pos * pos))
        self.results["forces"] = -self.k * pos


class DoubleWellCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        pos = atoms.get_positions()
        x = float(pos[0, 0])
        self.results["energy"] = (x * x - 1.0) ** 2
        forces = np.zeros_like(pos)
        forces[0, 0] = -4.0 * x * (x * x - 1.0)
        self.results["forces"] = forces


def test_relax_validation_endpoints_writes_relaxed_pairs_and_energy_delta(tmp_path):
    before = Atoms("He", positions=[[1.0, 0.0, 0.0]])
    before.info["event_id"] = "event_0000"
    before.info["event_role"] = "before"
    after = Atoms("He", positions=[[2.0, 0.0, 0.0]])
    after.info["event_id"] = "event_0000"
    after.info["event_role"] = "after"

    records = relax_validation_endpoints(
        [before, after],
        calc_factory=lambda: HarmonicCalculator(k=0.2),
        output_dir=tmp_path,
        fmax=0.01,
        max_steps=5,
    )

    assert len(records) == 1
    record = records[0]
    assert record["event_id"] == "event_0000"
    assert record["status"] == "endpoints_relaxed"
    assert record["relaxed_before_energy_eV"] < record["initial_before_energy_eV"]
    assert record["relaxed_after_energy_eV"] < record["initial_after_energy_eV"]
    assert np.isfinite(record["delta_relaxed_after_minus_before_eV"])
    rows = list(csv.DictReader((tmp_path / "validation_endpoints.csv").open()))
    assert rows[0]["event_id"] == "event_0000"
    assert (tmp_path / "validation_endpoints.xyz").exists()


def test_relax_validation_endpoints_writes_empty_outputs_for_no_events(tmp_path):
    records = relax_validation_endpoints(
        [],
        calc_factory=lambda: HarmonicCalculator(k=0.2),
        output_dir=tmp_path,
    )

    assert records == []
    assert (tmp_path / "validation_endpoints.csv").read_text().startswith("event_id,status")
    assert (tmp_path / "validation_endpoints.xyz").read_text() == ""


def test_build_neb_paths_writes_interpolated_event_paths(tmp_path):
    before = Atoms("He", positions=[[0.0, 0.0, 0.0]])
    before.info["event_id"] = "event_0000"
    before.info["event_role"] = "before_relaxed"
    after = Atoms("He", positions=[[1.0, 0.0, 0.0]])
    after.info["event_id"] = "event_0000"
    after.info["event_role"] = "after_relaxed"

    records = build_neb_paths(
        [before, after],
        calc_factory=lambda: HarmonicCalculator(k=0.2),
        output_dir=tmp_path,
        n_images=5,
        max_steps=0,
    )

    assert len(records) == 1
    assert records[0]["event_id"] == "event_0000"
    assert records[0]["n_images"] == 5
    assert records[0]["status"] == "neb_path_built"
    assert np.isfinite(records[0]["max_energy_eV"])
    rows = list(csv.DictReader((tmp_path / "validation_neb_summary.csv").open()))
    assert rows[0]["event_id"] == "event_0000"
    assert (tmp_path / "validation_neb_paths.xyz").exists()


def test_build_neb_paths_allows_shared_calculator_for_optimized_paths(tmp_path):
    before = Atoms("He", positions=[[0.0, 0.0, 0.0]])
    before.info["event_id"] = "event_0000"
    before.info["event_role"] = "before_relaxed"
    after = Atoms("He", positions=[[1.0, 0.0, 0.0]])
    after.info["event_id"] = "event_0000"
    after.info["event_role"] = "after_relaxed"
    shared_calc = HarmonicCalculator(k=0.2)

    records = build_neb_paths(
        [before, after],
        calc_factory=lambda: shared_calc,
        output_dir=tmp_path,
        n_images=5,
        max_steps=1,
        fmax=0.5,
    )

    assert records[0]["status"] == "neb_optimized"
    assert (tmp_path / "validation_neb_paths.xyz").exists()


def test_extract_ts_candidates_selects_highest_energy_image_per_event(tmp_path):
    images = []
    for idx, energy in enumerate([0.0, 1.5, 0.4]):
        image = Atoms("He", positions=[[float(idx), 0.0, 0.0]])
        image.info["event_id"] = "event_0000"
        image.info["neb_image_index"] = idx
        image.info["neb_energy_eV"] = energy
        image.info["neb_fmax_eV_A"] = 0.1 * idx
        images.append(image)
    for idx, energy in enumerate([2.0, 1.0]):
        image = Atoms("He", positions=[[float(idx), 1.0, 0.0]])
        image.info["event_id"] = "event_0001"
        image.info["neb_image_index"] = idx
        image.info["neb_energy_eV"] = energy
        image.info["neb_fmax_eV_A"] = 0.2 * idx
        images.append(image)

    records = extract_ts_candidates(images, output_dir=tmp_path)

    assert [record["event_id"] for record in records] == ["event_0000", "event_0001"]
    assert records[0]["neb_image_index"] == 1
    assert records[0]["candidate_energy_eV"] == 1.5
    assert records[0]["barrier_forward_eV"] == 1.5
    assert records[1]["neb_image_index"] == 0
    from ase.io import read

    written = read(tmp_path / "validation_ts_candidates.xyz", ":")
    assert written[0].info["barrier_forward_eV"] == 1.5
    assert written[0].info["path_initial_energy_eV"] == 0.0
    rows = list(csv.DictReader((tmp_path / "validation_ts_candidates.csv").open()))
    assert rows[0]["event_id"] == "event_0000"
    assert (tmp_path / "validation_ts_candidates.xyz").exists()


def test_audit_ts_candidates_writes_refinement_queue(tmp_path):
    low_force = Atoms("He", positions=[[0.1, 0.0, 0.0]])
    low_force.info["event_id"] = "event_0000"
    low_force.info["barrier_forward_eV"] = 0.3
    high_force = Atoms("He", positions=[[3.0, 0.0, 0.0]])
    high_force.info["event_id"] = "event_0001"
    high_force.info["barrier_forward_eV"] = 1.0

    records = audit_ts_candidates(
        [low_force, high_force],
        calc_factory=lambda: HarmonicCalculator(k=0.2),
        output_dir=tmp_path,
        max_candidate_fmax_eV_A=0.5,
    )

    assert [record["event_id"] for record in records] == ["event_0001", "event_0000"]
    assert records[0]["status"] == "needs_neb_refinement"
    assert records[1]["status"] == "queued_for_ts_refinement"
    assert records[0]["queue_rank"] == 1
    rows = list(csv.DictReader((tmp_path / "validation_ts_refinement_queue.csv").open()))
    assert rows[0]["event_id"] == "event_0001"
    assert (tmp_path / "validation_ts_refinement_queue.xyz").exists()


def test_probe_irc_connectivity_relaxes_both_sides_of_ts_candidate(tmp_path):
    images = []
    for idx, x in enumerate([-1.0, 0.0, 1.0]):
        image = Atoms("He", positions=[[x, 0.0, 0.0]])
        image.info["event_id"] = "event_0000"
        image.info["neb_image_index"] = idx
        image.info["neb_energy_eV"] = (x * x - 1.0) ** 2
        images.append(image)

    records = probe_irc_connectivity(
        images,
        calc_factory=DoubleWellCalculator,
        output_dir=tmp_path,
        displacement_A=0.1,
        endpoint_match_tolerance_A=0.2,
        fmax=0.01,
        max_steps=200,
    )

    assert len(records) == 1
    record = records[0]
    assert record["event_id"] == "event_0000"
    assert record["status"] == "irc_probe_completed"
    assert record["minus_endpoint_x_A"] < -0.9
    assert record["plus_endpoint_x_A"] > 0.9
    assert record["minus_relaxed_energy_eV"] < 0.01
    assert record["plus_relaxed_energy_eV"] < 0.01
    assert record["minus_distance_to_initial_A"] < 0.2
    assert record["plus_distance_to_final_A"] < 0.2
    assert record["connectivity"] == "minus_initial_plus_final"
    rows = list(csv.DictReader((tmp_path / "validation_irc_probe.csv").open()))
    assert rows[0]["event_id"] == "event_0000"
    assert rows[0]["connectivity"] == "minus_initial_plus_final"
    from ase.io import read

    written = read(tmp_path / "validation_irc_probe.xyz", ":")
    assert len(written) == 2
    assert written[0].info["irc_branch"] == "minus"
    assert written[1].info["irc_branch"] == "plus"


def test_refine_ts_from_neb_paths_converges_double_well_saddle(tmp_path):
    images = []
    for idx, x in enumerate([-1.0, 0.2, 1.0]):
        image = Atoms("He", positions=[[x, 0.0, 0.0]])
        image.info["event_id"] = "event_0000"
        image.info["neb_image_index"] = idx
        image.info["neb_energy_eV"] = (x * x - 1.0) ** 2
        images.append(image)

    records = refine_ts_from_neb_paths(
        images,
        calc_factory=DoubleWellCalculator,
        output_dir=tmp_path,
        displacement_A=0.01,
        fmax=0.02,
        max_steps=40,
    )

    assert len(records) == 1
    record = records[0]
    assert record["event_id"] == "event_0000"
    assert record["status"] == "ts_refined"
    assert abs(record["refined_x_A"]) < 0.05
    assert record["refined_energy_eV"] > 0.99
    assert record["refined_fmax_eV_A"] < 0.05
    assert record["curvature"] < 0.0
    rows = list(csv.DictReader((tmp_path / "validation_ts_refined.csv").open()))
    assert rows[0]["event_id"] == "event_0000"
    from ase.io import read

    written = read(tmp_path / "validation_ts_refined.xyz", ":")
    assert len(written) == 1
    assert written[0].info["ts_refinement_status"] == "ts_refined"


def test_run_validation_pipeline_writes_all_validation_artifacts(tmp_path):
    before = Atoms("He", positions=[[-1.0, 0.0, 0.0]])
    before.info["event_id"] = "event_0000"
    before.info["event_role"] = "before"
    after = Atoms("He", positions=[[1.0, 0.0, 0.0]])
    after.info["event_id"] = "event_0000"
    after.info["event_role"] = "after"

    summary = run_validation_pipeline(
        [before, after],
        calc_factory=DoubleWellCalculator,
        output_dir=tmp_path,
        endpoint_fmax=0.01,
        endpoint_max_steps=0,
        neb_n_images=3,
        neb_fmax=0.05,
        neb_max_steps=0,
        ts_fmax=0.02,
        ts_max_steps=40,
        irc_displacement_A=0.1,
        irc_endpoint_match_tolerance_A=0.2,
        irc_fmax=0.01,
        irc_max_steps=200,
        audit_max_candidate_fmax_eV_A=0.5,
    )

    assert summary["status"] == "completed"
    assert summary["n_endpoint_events"] == 1
    assert summary["n_neb_events"] == 1
    assert summary["n_ts_refined_events"] == 1
    assert summary["n_irc_probe_events"] == 1
    assert summary["n_ts_candidates"] == 1
    assert summary["n_ts_audit_records"] == 1
    expected_files = [
        "validation_endpoints.csv",
        "validation_neb_summary.csv",
        "validation_ts_refined.csv",
        "validation_irc_probe.csv",
        "validation_ts_candidates.csv",
        "validation_ts_refinement_queue.csv",
        "validation_pipeline_summary.json",
    ]
    for filename in expected_files:
        assert (tmp_path / filename).exists()
    rows = list(csv.DictReader((tmp_path / "validation_irc_probe.csv").open()))
    assert rows[0]["connectivity"] == "minus_initial_plus_final"


def test_analyze_relaxed_endpoint_topology_marks_collapsed_events(tmp_path):
    before = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.70, 0.0, 0.0]])
    before.info["event_id"] = "event_0000"
    before.info["event_role"] = "before_relaxed"
    after_same = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.70, 0.0, 0.0]])
    after_same.info["event_id"] = "event_0000"
    after_same.info["event_role"] = "after_relaxed"
    before_changed = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.70, 0.0, 0.0]])
    before_changed.info["event_id"] = "event_0001"
    before_changed.info["event_role"] = "before_relaxed"
    after_changed = Atoms("H2", positions=[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    after_changed.info["event_id"] = "event_0001"
    after_changed.info["event_role"] = "after_relaxed"

    records = analyze_relaxed_endpoint_topology(
        [before, after_same, before_changed, after_changed],
        output_dir=tmp_path,
    )

    assert records[0]["status"] == "relaxed_same_topology"
    assert records[0]["topology_persistent"] is False
    assert records[1]["status"] == "topology_persistent"
    assert records[1]["broken_after_relaxation"] == [(0, 1)]
    rows = list(csv.DictReader((tmp_path / "validation_topology_check.csv").open()))
    assert rows[0]["status"] == "relaxed_same_topology"
    assert rows[1]["status"] == "topology_persistent"


def test_analyze_relaxed_endpoint_topology_can_ignore_nonreactive_atoms(tmp_path):
    before = Atoms(
        "Cu2H2",
        positions=[
            [0.0, 0.0, 0.0],
            [2.4, 0.0, 0.0],
            [0.0, 0.0, 3.0],
            [0.74, 0.0, 3.0],
        ],
    )
    before.info["event_id"] = "event_0000"
    before.info["event_role"] = "before_relaxed"
    after = before.copy()
    after.positions[1] = [4.0, 0.0, 0.0]
    after.info["event_id"] = "event_0000"
    after.info["event_role"] = "after_relaxed"

    records = analyze_relaxed_endpoint_topology(
        [before, after],
        output_dir=tmp_path,
        atom_indices=[2, 3],
    )

    assert records[0]["status"] == "relaxed_same_topology"
    assert records[0]["n_bonds_before_relaxation"] == 1
    assert records[0]["n_bonds_after_relaxation"] == 1


def test_analyze_relaxed_endpoint_topology_marks_common_product_basin(tmp_path):
    original_before = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.10, 0.0, 0.0]])
    original_before.info["event_id"] = "event_0000"
    original_before.info["event_role"] = "before"
    original_after = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    original_after.info["event_id"] = "event_0000"
    original_after.info["event_role"] = "after"
    relaxed_before = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    relaxed_before.info["event_id"] = "event_0000"
    relaxed_before.info["event_role"] = "before_relaxed"
    relaxed_after = original_after.copy()
    relaxed_after.info["event_id"] = "event_0000"
    relaxed_after.info["event_role"] = "after_relaxed"

    records = analyze_relaxed_endpoint_topology(
        [relaxed_before, relaxed_after],
        output_dir=tmp_path,
        original_event_frames=[original_before, original_after],
    )

    assert records[0]["status"] == "relaxed_to_after_topology"
    assert records[0]["topology_persistent"] is False
    assert records[0]["relaxed_common_product_basin"] is True
    rows = list(csv.DictReader((tmp_path / "validation_topology_check.csv").open()))
    assert rows[0]["status"] == "relaxed_to_after_topology"
    assert rows[0]["relaxed_common_product_basin"] == "True"


def test_run_validation_pipeline_records_topology_atom_indices(tmp_path):
    before = Atoms(
        "Cu2H2",
        positions=[
            [0.0, 0.0, 0.0],
            [2.4, 0.0, 0.0],
            [0.0, 0.0, 3.0],
            [0.74, 0.0, 3.0],
        ],
    )
    before.info["event_id"] = "event_0000"
    before.info["event_role"] = "before"
    after = before.copy()
    after.positions[1] = [4.0, 0.0, 0.0]
    after.info["event_id"] = "event_0000"
    after.info["event_role"] = "after"

    summary = run_validation_pipeline(
        [before, after],
        calc_factory=HarmonicCalculator,
        output_dir=tmp_path,
        endpoint_max_steps=0,
        neb_n_images=3,
        neb_max_steps=0,
        ts_max_steps=0,
        irc_max_steps=0,
        topology_atom_indices=[2, 3],
    )

    assert summary["parameters"]["topology_atom_indices"] == [2, 3]
    assert summary["n_relaxed_same_topology_events"] == 1
    assert summary["n_topology_persistent_events"] == 0


def test_validation_topology_summary_counts_common_product_basin_separately():
    counts = validation_topology_summary_counts(
        [
            {
                "status": "relaxed_to_after_topology",
                "topology_persistent": False,
                "relaxed_common_product_basin": True,
            },
            {
                "status": "relaxed_same_topology",
                "topology_persistent": False,
                "relaxed_common_product_basin": False,
            },
            {
                "status": "topology_persistent",
                "topology_persistent": True,
                "relaxed_common_product_basin": False,
            },
        ]
    )

    assert counts["n_topology_persistent_events"] == 1
    assert counts["n_relaxed_same_topology_events"] == 1
    assert counts["n_relaxed_common_product_basin_events"] == 1


def test_validation_event_quality_counts_requires_actual_endpoint_relaxation_for_ts_bracketing():
    topology_records = [
        {"event_id": "event_0000", "topology_persistent": True},
        {"event_id": "event_0001", "topology_persistent": True},
        {"event_id": "event_0002", "topology_persistent": False, "relaxed_common_product_basin": True},
    ]
    endpoint_records = [
        {"event_id": "event_0000", "steps_max": 0, "relaxed_before_fmax_eV_A": 0.01, "relaxed_after_fmax_eV_A": 0.01},
        {"event_id": "event_0001", "steps_max": 20, "relaxed_before_fmax_eV_A": 0.02, "relaxed_after_fmax_eV_A": 0.03},
        {"event_id": "event_0002", "steps_max": 20, "relaxed_before_fmax_eV_A": 0.02, "relaxed_after_fmax_eV_A": 0.03},
    ]

    counts = validation_event_quality_counts(
        topology_records,
        endpoint_records,
        endpoint_fmax=0.05,
    )

    assert counts["n_relaxed_ts_bracketing_candidate_events"] == 1
    assert counts["n_unrelaxed_topology_persistent_events"] == 1
