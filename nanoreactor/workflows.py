from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from ase import Atoms
from ase.io import read

from nanoreactor.driver import NanoReactorDriver
from nanoreactor.products import enrich_products_with_validation
from nanoreactor.validation import run_validation_pipeline


def _read_frames(path: Path) -> list[Atoms]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    frames = read(path, ":")
    return list(frames)


def run_reactor_validation_workflow(
    driver: NanoReactorDriver,
    steps: int,
    validation_calc_factory: Callable[[], object],
    output_dir: str | Path,
    validation_kwargs: dict | None = None,
) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    reactor_summary = driver.run(steps)
    event_frames = _read_frames(output / "event_frames.xyz")
    if event_frames:
        validation_options = dict(validation_kwargs or {})
        if validation_options.get("topology_atom_indices") is None:
            validation_options["topology_atom_indices"] = driver.reactive_atom_indices
        validation_summary = run_validation_pipeline(
            event_frames,
            calc_factory=validation_calc_factory,
            output_dir=output,
            **validation_options,
        )
    else:
        validation_summary = {
            "status": "skipped_no_events",
            "n_input_frames": 0,
            "n_endpoint_events": 0,
            "n_topology_persistent_events": 0,
            "n_relaxed_common_product_basin_events": 0,
            "n_relaxed_same_topology_events": 0,
            "n_relaxed_ts_bracketing_candidate_events": 0,
            "n_unrelaxed_topology_persistent_events": 0,
            "n_neb_events": 0,
            "n_ts_refined_events": 0,
            "n_irc_probe_events": 0,
            "n_ts_candidates": 0,
            "n_ts_audit_records": 0,
        }
        (output / "validation_pipeline_summary.json").write_text(
            json.dumps(validation_summary, indent=2, sort_keys=True)
        )

    product_validation_path = enrich_products_with_validation(output)
    n_flagged_steps = int(reactor_summary.get("safety", {}).get("n_flagged_steps", 0) or 0)
    quality_status = "reactor_safety_flagged" if n_flagged_steps > 0 else "ok"
    workflow_status = "completed_with_safety_warnings" if n_flagged_steps > 0 else "completed"
    summary = {
        "status": workflow_status,
        "quality_status": quality_status,
        "reactor": reactor_summary,
        "validation": validation_summary,
        "products_validated": product_validation_path.name,
    }
    (output / "reactor_validation_workflow_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True)
    )
    return summary
