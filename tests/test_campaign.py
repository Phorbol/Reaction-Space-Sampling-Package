import csv
import json
from dataclasses import replace

from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from nanoreactor.campaign import aggregate_run_directories, run_replicas, run_workflow_replicas
from nanoreactor.recipes import NanoReactorConfig, build_nanoreactor


class HarmonicCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        pos = atoms.get_positions()
        self.results["energy"] = float((pos * pos).sum())
        self.results["forces"] = -2.0 * pos


def write_fake_run(run_dir, product_id, signature, flagged=0, product_step=0, product_time_fs=0.0):
    run_dir.mkdir(parents=True)
    with (run_dir / "products.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["product_id", "formula", "fragments", "first_step", "first_time_fs", "energy_phys_eV", "xyz_index", "signature"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "product_id": product_id,
                "formula": "H2",
                "fragments": "H2",
                "first_step": product_step,
                "first_time_fs": product_time_fs,
                "energy_phys_eV": -1.0,
                "xyz_index": 0,
                "signature": signature,
            }
        )
    (run_dir / "run_summary.json").write_text(json.dumps({"steps": 2, "n_products": 1, "safety": {"n_flagged_steps": flagged}}))
    (run_dir / "validation_pipeline_summary.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "n_topology_persistent_events": 1 if flagged == 0 else 0,
                "n_relaxed_common_product_basin_events": 2 if flagged == 0 else 0,
                "n_relaxed_same_topology_events": 3 if flagged == 0 else 1,
                "n_relaxed_ts_bracketing_candidate_events": 1 if flagged == 0 else 0,
                "n_unrelaxed_topology_persistent_events": 0 if flagged == 0 else 1,
            }
        )
    )
    with (run_dir / "validation_queue.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "event_id",
                "status",
                "step",
                "time_fs",
                "formed",
                "broken",
                "frame_before_index",
                "frame_after_index",
                "before_endpoint_source",
                "pending_since_step",
                "pending_since_time_fs",
                "persistence_steps",
                "energy_phys_eV",
                "energy_total_eV",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "event_id": "event_0000",
                "status": "pending",
                "step": 1,
                "time_fs": 0.1,
                "formed": "[[0, 1]]",
                "broken": "[]",
                "frame_before_index": 0,
                "frame_after_index": 1,
                "before_endpoint_source": "stable_topology_representative",
                "pending_since_step": 1,
                "pending_since_time_fs": 0.1,
                "persistence_steps": 2,
                "energy_phys_eV": -1.0,
                "energy_total_eV": -0.9,
            }
        )


def write_fake_validation_topology(run_dir, status="relaxed_to_after_topology", product_basin=True, persistent=False):
    with (run_dir / "validation_topology_check.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "event_id",
                "status",
                "topology_persistent",
                "relaxed_common_product_basin",
                "formed_after_relaxation",
                "broken_after_relaxation",
                "formed_before_relaxation",
                "broken_before_relaxation",
                "n_bonds_before_relaxation",
                "n_bonds_after_relaxation",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "event_id": "event_0000",
                "status": status,
                "topology_persistent": str(persistent),
                "relaxed_common_product_basin": str(product_basin),
                "formed_after_relaxation": "[]",
                "broken_after_relaxation": "[]",
                "formed_before_relaxation": "[[0, 1]]",
                "broken_before_relaxation": "[]",
                "n_bonds_before_relaxation": "1",
                "n_bonds_after_relaxation": "1",
            }
        )


def test_aggregate_run_directories_deduplicates_products_and_counts_safety(tmp_path):
    run_a = tmp_path / "replica_000"
    run_b = tmp_path / "replica_001"
    write_fake_run(run_a, "product_0000", "H,H|0-1", flagged=0)
    write_fake_run(run_b, "product_0000", "H,H|0-1", flagged=2)

    summary = aggregate_run_directories([run_a, run_b], tmp_path / "merged")

    assert summary["n_runs"] == 2
    assert summary["n_unique_products"] == 1
    assert summary["n_flagged_steps"] == 2
    assert summary["n_topology_persistent_events"] == 1
    assert summary["n_relaxed_common_product_basin_events"] == 2
    assert summary["n_relaxed_same_topology_events"] == 4
    assert summary["n_relaxed_ts_bracketing_candidate_events"] == 1
    assert summary["n_unrelaxed_topology_persistent_events"] == 1
    rows = list(csv.DictReader((tmp_path / "merged" / "campaign_products.csv").open()))
    assert rows[0]["seen_in_runs"] == "replica_000,replica_001"
    event_rows = list(csv.DictReader((tmp_path / "merged" / "campaign_validation_queue.csv").open()))
    assert [row["campaign_event_id"] for row in event_rows] == ["campaign_event_0000", "campaign_event_0001"]
    assert event_rows[0]["run"] == "replica_000"
    assert event_rows[0]["source_event_id"] == "event_0000"
    assert event_rows[0]["before_endpoint_source"] == "stable_topology_representative"
    assert event_rows[0]["persistence_steps"] == "2"
    assert (tmp_path / "merged" / "campaign_validation_queue.json").exists()
    assert (tmp_path / "merged" / "campaign_summary.json").exists()


def test_aggregate_run_directories_normalizes_missing_validation_counts(tmp_path):
    run_dir = tmp_path / "replica_000"
    write_fake_run(run_dir, "product_0000", "H,H|0-1", flagged=0)
    (run_dir / "validation_pipeline_summary.json").write_text(json.dumps({"status": "skipped_no_events"}))

    summary = aggregate_run_directories([run_dir], tmp_path / "merged")

    validation = summary["runs"][0]["validation"]
    assert validation["n_topology_persistent_events"] == 0
    assert validation["n_relaxed_common_product_basin_events"] == 0
    assert validation["n_relaxed_same_topology_events"] == 0
    assert validation["n_relaxed_ts_bracketing_candidate_events"] == 0
    assert validation["n_unrelaxed_topology_persistent_events"] == 0


def test_aggregate_run_directories_enriches_products_with_validation_classification(tmp_path):
    run_dir = tmp_path / "replica_000"
    write_fake_run(run_dir, "product_0000", "H,H|0-1", flagged=0, product_step=1, product_time_fs=0.1)
    write_fake_validation_topology(run_dir)

    aggregate_run_directories([run_dir], tmp_path / "merged")

    product_row = next(csv.DictReader((tmp_path / "merged" / "campaign_products.csv").open()))
    assert product_row["validation_statuses"] == "relaxed_to_after_topology"
    assert product_row["validated_events"] == "replica_000:event_0000"
    assert product_row["n_relaxed_common_product_basin_observations"] == "1"
    assert product_row["n_topology_persistent_observations"] == "0"

    event_row = next(csv.DictReader((tmp_path / "merged" / "campaign_validation_queue.csv").open()))
    assert event_row["validation_status"] == "relaxed_to_after_topology"
    assert event_row["relaxed_common_product_basin"] == "True"


def test_run_replicas_executes_multiple_nanoreactors_and_aggregates(tmp_path):
    atoms = Atoms("He2", positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    base_config = NanoReactorConfig(
        output_dir=tmp_path / "placeholder",
        steps=2,
        timestep_fs=0.1,
        temperature_K=10.0,
        wall_radius_A=5.0,
        wall_temperature_K=300.0,
        rmsd_kpush_eV=0.01,
        rmsd_alpha_A_inv2=1.0,
        reference_dump_interval_fs=0.1,
        reference_rmsd_min_A=0.00001,
        trajectory_interval=1,
        log_interval=1,
        seed=10,
    )

    summary = run_replicas(
        atoms_factory=lambda: atoms.copy(),
        calc_factory=lambda: HarmonicCalculator(),
        base_config=base_config,
        output_dir=tmp_path / "campaign",
        n_replicas=2,
        seed_start=10,
    )

    assert summary["n_runs"] == 2
    assert (tmp_path / "campaign" / "replica_000" / "run_summary.json").exists()
    assert (tmp_path / "campaign" / "campaign_summary.json").exists()


def test_run_workflow_replicas_executes_validation_workflow_and_aggregates(tmp_path):
    atoms = Atoms("He2", positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    base_config = NanoReactorConfig(
        output_dir=tmp_path / "placeholder",
        steps=1,
        timestep_fs=0.1,
        temperature_K=10.0,
        wall_radius_A=5.0,
        wall_temperature_K=300.0,
        rmsd_kpush_eV=0.01,
        rmsd_alpha_A_inv2=1.0,
        reference_dump_interval_fs=0.1,
        reference_rmsd_min_A=0.00001,
        trajectory_interval=1,
        log_interval=1,
        seed=10,
    )

    summary = run_workflow_replicas(
        atoms_factory=lambda: atoms.copy(),
        calc_factory=lambda: HarmonicCalculator(),
        base_config=base_config,
        output_dir=tmp_path / "workflow_campaign",
        n_replicas=2,
        seed_start=20,
        validation_calc_factory=lambda: HarmonicCalculator(),
        validation_kwargs={"endpoint_max_steps": 0, "neb_max_steps": 0, "ts_max_steps": 0, "irc_max_steps": 0},
    )

    assert summary["n_runs"] == 2
    assert summary["n_replicas"] == 2
    assert summary["n_topology_persistent_events"] == 0
    assert summary["n_relaxed_common_product_basin_events"] == 0
    assert (tmp_path / "workflow_campaign" / "replica_000" / "reactor_validation_workflow_summary.json").exists()
    saved = json.loads((tmp_path / "workflow_campaign" / "campaign_summary.json").read_text())
    assert saved["n_replicas"] == 2
