from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Callable, Iterable

from ase import Atoms

from nanoreactor.recipes import NanoReactorConfig, build_nanoreactor
from nanoreactor.workflows import run_reactor_validation_workflow


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as handle:
        return list(csv.DictReader(handle))


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def _normalized_validation_summary(summary: dict) -> dict:
    normalized = dict(summary)
    normalized.setdefault("n_topology_persistent_events", 0)
    normalized.setdefault("n_relaxed_common_product_basin_events", 0)
    normalized.setdefault("n_relaxed_same_topology_events", 0)
    normalized.setdefault("n_relaxed_ts_bracketing_candidate_events", 0)
    normalized.setdefault("n_unrelaxed_topology_persistent_events", 0)
    return normalized


def _truthy_csv(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def _event_topology_by_id(run_dir: Path) -> dict[str, dict]:
    return {row.get("event_id", ""): row for row in _read_csv(run_dir / "validation_topology_check.csv")}


def _same_csv_number(left: object, right: object) -> bool:
    try:
        return abs(float(left) - float(right)) < 1e-9
    except (TypeError, ValueError):
        return str(left) == str(right)


def _product_validation_matches(
    product_row: dict,
    queue_rows: list[dict],
    topology_by_event: dict[str, dict],
) -> list[tuple[str, dict]]:
    matches = []
    for queue_row in queue_rows:
        if not _same_csv_number(product_row.get("first_step", ""), queue_row.get("step", "")):
            continue
        if product_row.get("first_time_fs") and queue_row.get("time_fs"):
            if not _same_csv_number(product_row.get("first_time_fs", ""), queue_row.get("time_fs", "")):
                continue
        event_id = queue_row.get("event_id", "")
        topology_row = topology_by_event.get(event_id)
        if topology_row is not None:
            matches.append((event_id, topology_row))
    return matches


def aggregate_run_directories(run_dirs: Iterable[str | Path], output_dir: str | Path) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    run_dirs = list(run_dirs)
    unique: dict[str, dict] = {}
    validation_events: list[dict] = []
    run_summaries = []
    n_flagged_steps = 0
    n_topology_persistent_events = 0
    n_relaxed_common_product_basin_events = 0
    n_relaxed_same_topology_events = 0
    n_relaxed_ts_bracketing_candidate_events = 0
    n_unrelaxed_topology_persistent_events = 0
    for run_dir_like in run_dirs:
        run_dir = Path(run_dir_like)
        run_name = run_dir.name
        run_summary = _read_json(run_dir / "run_summary.json")
        validation_summary = _normalized_validation_summary(_read_json(run_dir / "validation_pipeline_summary.json"))
        queue_rows = _read_csv(run_dir / "validation_queue.csv")
        topology_by_event = _event_topology_by_id(run_dir)
        if run_summary:
            run_summaries.append({"run": run_name, **run_summary, "validation": validation_summary})
            n_flagged_steps += int(run_summary.get("safety", {}).get("n_flagged_steps", 0))
        n_topology_persistent_events += int(validation_summary.get("n_topology_persistent_events", 0) or 0)
        n_relaxed_common_product_basin_events += int(
            validation_summary.get("n_relaxed_common_product_basin_events", 0) or 0
        )
        n_relaxed_same_topology_events += int(validation_summary.get("n_relaxed_same_topology_events", 0) or 0)
        n_relaxed_ts_bracketing_candidate_events += int(
            validation_summary.get("n_relaxed_ts_bracketing_candidate_events", 0) or 0
        )
        n_unrelaxed_topology_persistent_events += int(
            validation_summary.get("n_unrelaxed_topology_persistent_events", 0) or 0
        )
        for row in _read_csv(run_dir / "products.csv"):
            signature = row.get("signature", "")
            if signature not in unique:
                unique[signature] = {
                    "campaign_product_id": f"campaign_product_{len(unique):04d}",
                    "signature": signature,
                    "formula": row.get("formula", ""),
                    "fragments": row.get("fragments", ""),
                    "first_run": run_name,
                    "first_step": row.get("first_step", ""),
                    "first_time_fs": row.get("first_time_fs", ""),
                    "seen_in_runs": [],
                    "validated_events": [],
                    "validation_statuses": [],
                    "n_observations": 0,
                    "n_topology_persistent_observations": 0,
                    "n_relaxed_common_product_basin_observations": 0,
                }
            if run_name not in unique[signature]["seen_in_runs"]:
                unique[signature]["seen_in_runs"].append(run_name)
            unique[signature]["n_observations"] += 1
            for event_id, topology_row in _product_validation_matches(row, queue_rows, topology_by_event):
                event_ref = f"{run_name}:{event_id}"
                if event_ref not in unique[signature]["validated_events"]:
                    unique[signature]["validated_events"].append(event_ref)
                status = topology_row.get("status", "")
                if status and status not in unique[signature]["validation_statuses"]:
                    unique[signature]["validation_statuses"].append(status)
                if _truthy_csv(topology_row.get("topology_persistent", "")):
                    unique[signature]["n_topology_persistent_observations"] += 1
                if _truthy_csv(topology_row.get("relaxed_common_product_basin", "")):
                    unique[signature]["n_relaxed_common_product_basin_observations"] += 1
        for row in queue_rows:
            event_id = row.get("event_id", "")
            topology_row = topology_by_event.get(event_id, {})
            validation_events.append(
                {
                    "campaign_event_id": f"campaign_event_{len(validation_events):04d}",
                    "run": run_name,
                    "source_event_id": event_id,
                    "validation_status": topology_row.get("status", ""),
                    "topology_persistent": topology_row.get("topology_persistent", ""),
                    "relaxed_common_product_basin": topology_row.get("relaxed_common_product_basin", ""),
                    **row,
                }
            )

    products_path = output / "campaign_products.csv"
    with products_path.open("w", newline="") as handle:
        fieldnames = [
            "campaign_product_id",
            "formula",
            "fragments",
            "first_run",
            "first_step",
            "first_time_fs",
            "n_observations",
            "seen_in_runs",
            "validated_events",
            "validation_statuses",
            "n_topology_persistent_observations",
            "n_relaxed_common_product_basin_observations",
            "signature",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in unique.values():
            row = dict(record)
            row["seen_in_runs"] = ",".join(row["seen_in_runs"])
            row["validated_events"] = ",".join(row["validated_events"])
            row["validation_statuses"] = ",".join(row["validation_statuses"])
            writer.writerow(row)

    validation_path = output / "campaign_validation_queue.csv"
    with validation_path.open("w", newline="") as handle:
        fieldnames = [
            "campaign_event_id",
            "run",
            "source_event_id",
            "status",
            "validation_status",
            "topology_persistent",
            "relaxed_common_product_basin",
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
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for event in validation_events:
            writer.writerow({key: event.get(key, "") for key in fieldnames})
    (output / "campaign_validation_queue.json").write_text(
        json.dumps({"events": validation_events}, indent=2, sort_keys=True)
    )

    summary = {
        "n_runs": len(run_dirs),
        "n_unique_products": len(unique),
        "n_validation_events": len(validation_events),
        "n_flagged_steps": n_flagged_steps,
        "n_topology_persistent_events": n_topology_persistent_events,
        "n_relaxed_common_product_basin_events": n_relaxed_common_product_basin_events,
        "n_relaxed_same_topology_events": n_relaxed_same_topology_events,
        "n_relaxed_ts_bracketing_candidate_events": n_relaxed_ts_bracketing_candidate_events,
        "n_unrelaxed_topology_persistent_events": n_unrelaxed_topology_persistent_events,
        "runs": run_summaries,
    }
    (output / "campaign_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def run_replicas(
    atoms_factory: Callable[[], Atoms],
    calc_factory: Callable[[], object],
    base_config: NanoReactorConfig,
    output_dir: str | Path,
    n_replicas: int,
    seed_start: int = 1,
) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    run_dirs = []
    for replica in range(n_replicas):
        run_dir = output / f"replica_{replica:03d}"
        atoms = atoms_factory()
        atoms.calc = calc_factory()
        config = replace(base_config, output_dir=run_dir, seed=seed_start + replica)
        build_nanoreactor(atoms, config).run(config.steps)
        run_dirs.append(run_dir)
    summary = aggregate_run_directories(run_dirs, output)
    summary["n_replicas"] = n_replicas
    (output / "campaign_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def run_workflow_replicas(
    atoms_factory: Callable[[], Atoms],
    calc_factory: Callable[[], object],
    base_config: NanoReactorConfig,
    output_dir: str | Path,
    n_replicas: int,
    seed_start: int = 1,
    validation_calc_factory: Callable[[], object] | None = None,
    validation_kwargs: dict | None = None,
) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    run_dirs = []
    for replica in range(n_replicas):
        run_dir = output / f"replica_{replica:03d}"
        atoms = atoms_factory()
        atoms.calc = calc_factory()
        config = replace(base_config, output_dir=run_dir, seed=seed_start + replica)
        driver = build_nanoreactor(atoms, config)

        cache = {"calc": atoms.calc}

        def _validation_calc_factory():
            if validation_calc_factory is not None:
                return validation_calc_factory()
            return cache["calc"]

        run_reactor_validation_workflow(
            driver,
            steps=config.steps,
            validation_calc_factory=_validation_calc_factory,
            output_dir=run_dir,
            validation_kwargs=validation_kwargs,
        )
        run_dirs.append(run_dir)
    summary = aggregate_run_directories(run_dirs, output)
    summary["n_replicas"] = n_replicas
    (output / "campaign_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary
