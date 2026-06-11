from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Callable

import numpy as np
from ase import Atoms
from ase.optimize import FIRE

from nanoreactor.product_relaxation import max_force
from nanoreactor.topology import bond_edges


def _role(frame: Atoms, fallback_index: int) -> str:
    role = str(frame.info.get("event_role", "")).lower()
    if role in {"before", "after", "before_relaxed", "after_relaxed"}:
        if role.startswith("before"):
            return "before"
        if role.startswith("after"):
            return "after"
        return role
    return "before" if fallback_index % 2 == 0 else "after"


def _event_id(frame: Atoms, pair_index: int) -> str:
    return str(frame.info.get("event_id", f"event_{pair_index:04d}"))


def _relax_endpoint(frame: Atoms, calc_factory: Callable[[], object], fmax: float, max_steps: int) -> tuple[Atoms, float, float, float]:
    atoms = frame.copy()
    atoms.calc = calc_factory()
    initial_energy = float(atoms.get_potential_energy())
    if max_steps > 0:
        optimizer = FIRE(atoms, logfile=None)
        optimizer.run(fmax=fmax, steps=max_steps)
    relaxed_energy = float(atoms.get_potential_energy())
    relaxed_fmax = max_force(atoms)
    atoms.info.update(frame.info)
    atoms.info["initial_energy_eV"] = initial_energy
    atoms.info["relaxed_energy_eV"] = relaxed_energy
    atoms.info["relaxed_fmax_eV_A"] = relaxed_fmax
    return atoms, initial_energy, relaxed_energy, relaxed_fmax


def _event_pairs(event_frames: list[Atoms]) -> list[tuple[str, Atoms, Atoms]]:
    pending: dict[str, dict[str, Atoms]] = {}
    order: list[str] = []
    for idx, frame in enumerate(event_frames):
        event_id = _event_id(frame, idx // 2)
        if event_id not in pending:
            pending[event_id] = {}
            order.append(event_id)
        pending[event_id][_role(frame, idx)] = frame

    pairs = []
    for event_id in order:
        frames = pending[event_id]
        if "before" in frames and "after" in frames:
            pairs.append((event_id, frames["before"], frames["after"]))
    return pairs


def relax_validation_endpoints(
    event_frames: list[Atoms],
    calc_factory: Callable[[], object],
    output_dir: str | Path,
    fmax: float = 0.05,
    max_steps: int = 100,
) -> list[dict]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    relaxed_images: list[Atoms] = []
    records: list[dict] = []

    for event_id, before, after in _event_pairs(event_frames):
        relaxed_before, initial_before, energy_before, fmax_before = _relax_endpoint(before, calc_factory, fmax, max_steps)
        relaxed_after, initial_after, energy_after, fmax_after = _relax_endpoint(after, calc_factory, fmax, max_steps)
        relaxed_before.info["event_id"] = event_id
        relaxed_before.info["event_role"] = "before_relaxed"
        relaxed_after.info["event_id"] = event_id
        relaxed_after.info["event_role"] = "after_relaxed"
        relaxed_images.extend([relaxed_before, relaxed_after])
        records.append(
            {
                "event_id": event_id,
                "status": "endpoints_relaxed",
                "formula": relaxed_before.get_chemical_formula(mode="hill"),
                "initial_before_energy_eV": initial_before,
                "relaxed_before_energy_eV": energy_before,
                "relaxed_before_fmax_eV_A": fmax_before,
                "initial_after_energy_eV": initial_after,
                "relaxed_after_energy_eV": energy_after,
                "relaxed_after_fmax_eV_A": fmax_after,
                "delta_relaxed_after_minus_before_eV": energy_after - energy_before,
                "steps_max": int(max_steps),
                "target_fmax_eV_A": float(fmax),
            }
        )

    fieldnames = [
        "event_id",
        "status",
        "formula",
        "initial_before_energy_eV",
        "relaxed_before_energy_eV",
        "relaxed_before_fmax_eV_A",
        "initial_after_energy_eV",
        "relaxed_after_energy_eV",
        "relaxed_after_fmax_eV_A",
        "delta_relaxed_after_minus_before_eV",
        "steps_max",
        "target_fmax_eV_A",
    ]
    with (output / "validation_endpoints.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record)
    (output / "validation_endpoints.json").write_text(
        json.dumps({"events": records}, indent=2, sort_keys=True)
    )

    if relaxed_images:
        from ase.io import write

        write(output / "validation_endpoints.xyz", relaxed_images)
    else:
        (output / "validation_endpoints.xyz").write_text("")
    return records


def analyze_relaxed_endpoint_topology(
    endpoint_frames: list[Atoms],
    output_dir: str | Path,
    atom_indices: list[int] | None = None,
    original_event_frames: list[Atoms] | None = None,
) -> list[dict]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    original_pairs = {
        event_id: (before, after)
        for event_id, before, after in _event_pairs(original_event_frames or [])
    }

    for event_id, before, after in _event_pairs(endpoint_frames):
        before_edges = bond_edges(before, atom_indices=atom_indices)
        after_edges = bond_edges(after, atom_indices=atom_indices)
        formed = sorted(after_edges - before_edges)
        broken = sorted(before_edges - after_edges)
        persistent = bool(formed or broken)
        status = "topology_persistent" if persistent else "relaxed_same_topology"
        relaxed_common_product_basin = False
        original_formed: list[tuple[int, int]] = []
        original_broken: list[tuple[int, int]] = []
        if not persistent and event_id in original_pairs:
            original_before, original_after = original_pairs[event_id]
            original_before_edges = bond_edges(original_before, atom_indices=atom_indices)
            original_after_edges = bond_edges(original_after, atom_indices=atom_indices)
            original_formed = sorted(original_after_edges - original_before_edges)
            original_broken = sorted(original_before_edges - original_after_edges)
            if original_before_edges != original_after_edges:
                if before_edges == original_after_edges:
                    status = "relaxed_to_after_topology"
                    relaxed_common_product_basin = True
                elif before_edges == original_before_edges:
                    status = "relaxed_to_before_topology"
                else:
                    status = "relaxed_to_common_new_topology"
                    relaxed_common_product_basin = True
        records.append(
            {
                "event_id": event_id,
                "status": status,
                "topology_persistent": persistent,
                "relaxed_common_product_basin": relaxed_common_product_basin,
                "formed_after_relaxation": formed,
                "broken_after_relaxation": broken,
                "formed_before_relaxation": original_formed,
                "broken_before_relaxation": original_broken,
                "n_bonds_before_relaxation": len(before_edges),
                "n_bonds_after_relaxation": len(after_edges),
            }
        )

    fieldnames = [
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
    ]
    with (output / "validation_topology_check.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    **record,
                    "formed_after_relaxation": json.dumps(record["formed_after_relaxation"]),
                    "broken_after_relaxation": json.dumps(record["broken_after_relaxation"]),
                    "formed_before_relaxation": json.dumps(record["formed_before_relaxation"]),
                    "broken_before_relaxation": json.dumps(record["broken_before_relaxation"]),
                }
            )
    (output / "validation_topology_check.json").write_text(
        json.dumps({"events": records}, indent=2, sort_keys=True)
    )
    return records


def validation_topology_summary_counts(topology_records: list[dict]) -> dict:
    return {
        "n_topology_persistent_events": sum(
            1 for record in topology_records if record["topology_persistent"]
        ),
        "n_relaxed_same_topology_events": sum(
            1 for record in topology_records if record.get("status") == "relaxed_same_topology"
        ),
        "n_relaxed_common_product_basin_events": sum(
            1 for record in topology_records if record.get("relaxed_common_product_basin")
        ),
    }


def validation_event_quality_counts(
    topology_records: list[dict],
    endpoint_records: list[dict],
    endpoint_fmax: float,
) -> dict:
    endpoint_by_id = {record.get("event_id", ""): record for record in endpoint_records}
    n_relaxed_ts_bracketing = 0
    n_unrelaxed_persistent = 0
    for topology_record in topology_records:
        if not topology_record.get("topology_persistent"):
            continue
        endpoint_record = endpoint_by_id.get(topology_record.get("event_id", ""), {})
        steps_max = int(endpoint_record.get("steps_max", 0) or 0)
        before_fmax = float(endpoint_record.get("relaxed_before_fmax_eV_A", float("inf")))
        after_fmax = float(endpoint_record.get("relaxed_after_fmax_eV_A", float("inf")))
        if steps_max <= 0:
            n_unrelaxed_persistent += 1
            continue
        if before_fmax <= endpoint_fmax and after_fmax <= endpoint_fmax:
            n_relaxed_ts_bracketing += 1
    return {
        "n_relaxed_ts_bracketing_candidate_events": n_relaxed_ts_bracketing,
        "n_unrelaxed_topology_persistent_events": n_unrelaxed_persistent,
    }


def _interpolate_images(before: Atoms, after: Atoms, n_images: int) -> list[Atoms]:
    if n_images < 2:
        raise ValueError("n_images must be at least 2")
    if len(before) != len(after):
        raise ValueError("NEB endpoints must have the same number of atoms")
    start = before.get_positions()
    end = after.get_positions()
    images = []
    for idx, fraction in enumerate(np.linspace(0.0, 1.0, n_images)):
        image = before.copy()
        image.set_positions((1.0 - fraction) * start + fraction * end)
        image.info.update(before.info)
        image.info["neb_image_index"] = idx
        image.info["neb_fraction"] = float(fraction)
        images.append(image)
    images[-1].info.update(after.info)
    images[-1].info["neb_image_index"] = n_images - 1
    images[-1].info["neb_fraction"] = 1.0
    return images


def _path_energies(images: list[Atoms], calc_factory: Callable[[], object]) -> tuple[list[float], list[float]]:
    energies = []
    fmax_values = []
    for image in images:
        image.calc = calc_factory()
        energies.append(float(image.get_potential_energy()))
        fmax_values.append(max_force(image))
    return energies, fmax_values


def build_neb_paths(
    endpoint_frames: list[Atoms],
    calc_factory: Callable[[], object],
    output_dir: str | Path,
    n_images: int = 7,
    fmax: float = 0.1,
    max_steps: int = 0,
    climb: bool = False,
) -> list[dict]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    all_images: list[Atoms] = []
    records: list[dict] = []

    for event_id, before, after in _event_pairs(endpoint_frames):
        images = _interpolate_images(before, after, n_images=n_images)
        for image in images:
            image.info["event_id"] = event_id
        if max_steps > 0 and len(images) > 2:
            try:
                from ase.mep import NEB
            except ImportError:
                from ase.neb import NEB

            for image in images:
                image.calc = calc_factory()
            try:
                neb = NEB(images, climb=climb, allow_shared_calculator=True)
            except TypeError:
                neb = NEB(images, climb=climb)
            optimizer = FIRE(neb, logfile=None)
            optimizer.run(fmax=fmax, steps=max_steps)
        energies, fmax_values = _path_energies(images, calc_factory)
        max_energy = max(energies) if energies else float("nan")
        barrier_forward = max_energy - energies[0] if energies else float("nan")
        barrier_reverse = max_energy - energies[-1] if energies else float("nan")
        for idx, image in enumerate(images):
            image.info["event_id"] = event_id
            image.info["neb_image_index"] = idx
            image.info["neb_energy_eV"] = energies[idx]
            image.info["neb_fmax_eV_A"] = fmax_values[idx]
        all_images.extend(images)
        records.append(
            {
                "event_id": event_id,
                "status": "neb_optimized" if max_steps > 0 else "neb_path_built",
                "n_images": int(n_images),
                "max_energy_eV": max_energy,
                "initial_energy_eV": energies[0],
                "final_energy_eV": energies[-1],
                "barrier_forward_eV": barrier_forward,
                "barrier_reverse_eV": barrier_reverse,
                "max_fmax_eV_A": max(fmax_values) if fmax_values else float("nan"),
                "steps_max": int(max_steps),
                "target_fmax_eV_A": float(fmax),
                "climb": bool(climb),
            }
        )

    fieldnames = [
        "event_id",
        "status",
        "n_images",
        "max_energy_eV",
        "initial_energy_eV",
        "final_energy_eV",
        "barrier_forward_eV",
        "barrier_reverse_eV",
        "max_fmax_eV_A",
        "steps_max",
        "target_fmax_eV_A",
        "climb",
    ]
    with (output / "validation_neb_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record)
    (output / "validation_neb_summary.json").write_text(
        json.dumps({"events": records}, indent=2, sort_keys=True)
    )
    if all_images:
        from ase.io import write

        write(output / "validation_neb_paths.xyz", all_images)
    else:
        (output / "validation_neb_paths.xyz").write_text("")
    return records


def extract_ts_candidates(
    neb_images: list[Atoms],
    output_dir: str | Path,
) -> list[dict]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[Atoms]] = {}
    order: list[str] = []
    for idx, image in enumerate(neb_images):
        event_id = str(image.info.get("event_id", f"event_{idx:04d}"))
        if event_id not in grouped:
            grouped[event_id] = []
            order.append(event_id)
        grouped[event_id].append(image)

    candidates: list[Atoms] = []
    records: list[dict] = []
    for event_id in order:
        images = grouped[event_id]
        energies = [float(image.info.get("neb_energy_eV", float("nan"))) for image in images]
        finite = [(idx, energy) for idx, energy in enumerate(energies) if np.isfinite(energy)]
        if finite:
            local_index, candidate_energy = max(finite, key=lambda item: item[1])
        else:
            local_index, candidate_energy = 0, float("nan")
        candidate = images[local_index].copy()
        path_initial_energy = energies[0] if energies else float("nan")
        path_final_energy = energies[-1] if energies else float("nan")
        barrier_forward = candidate_energy - path_initial_energy if np.isfinite(candidate_energy) and np.isfinite(path_initial_energy) else float("nan")
        barrier_reverse = candidate_energy - path_final_energy if np.isfinite(candidate_energy) and np.isfinite(path_final_energy) else float("nan")
        neb_image_index = int(candidate.info.get("neb_image_index", local_index))
        fmax_value = float(candidate.info.get("neb_fmax_eV_A", float("nan")))
        candidate.info["event_id"] = event_id
        candidate.info["ts_candidate"] = True
        candidate.info["ts_candidate_energy_eV"] = candidate_energy
        candidate.info["ts_candidate_neb_image_index"] = neb_image_index
        candidate.info["candidate_fmax_eV_A"] = fmax_value
        candidate.info["path_initial_energy_eV"] = path_initial_energy
        candidate.info["path_final_energy_eV"] = path_final_energy
        candidate.info["barrier_forward_eV"] = barrier_forward
        candidate.info["barrier_reverse_eV"] = barrier_reverse
        candidate.info["n_path_images"] = len(images)
        candidates.append(candidate)
        records.append(
            {
                "event_id": event_id,
                "status": "ts_candidate",
                "neb_image_index": neb_image_index,
                "candidate_energy_eV": candidate_energy,
                "candidate_fmax_eV_A": fmax_value,
                "path_initial_energy_eV": path_initial_energy,
                "path_final_energy_eV": path_final_energy,
                "barrier_forward_eV": barrier_forward,
                "barrier_reverse_eV": barrier_reverse,
                "n_path_images": len(images),
            }
        )

    fieldnames = [
        "event_id",
        "status",
        "neb_image_index",
        "candidate_energy_eV",
        "candidate_fmax_eV_A",
        "path_initial_energy_eV",
        "path_final_energy_eV",
        "barrier_forward_eV",
        "barrier_reverse_eV",
        "n_path_images",
    ]
    with (output / "validation_ts_candidates.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record)
    (output / "validation_ts_candidates.json").write_text(
        json.dumps({"candidates": records}, indent=2, sort_keys=True)
    )
    if candidates:
        from ase.io import write

        write(output / "validation_ts_candidates.xyz", candidates)
    else:
        (output / "validation_ts_candidates.xyz").write_text("")
    return records


def audit_ts_candidates(
    candidates: list[Atoms],
    calc_factory: Callable[[], object],
    output_dir: str | Path,
    max_candidate_fmax_eV_A: float = 5.0,
) -> list[dict]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    audited_images: list[Atoms] = []
    records: list[dict] = []

    for idx, candidate in enumerate(candidates):
        atoms = candidate.copy()
        atoms.calc = calc_factory()
        energy = float(atoms.get_potential_energy())
        fmax_value = max_force(atoms)
        event_id = str(candidate.info.get("event_id", f"event_{idx:04d}"))
        barrier_forward = float(candidate.info.get("barrier_forward_eV", float("nan")))
        barrier_reverse = float(candidate.info.get("barrier_reverse_eV", float("nan")))
        status = "queued_for_ts_refinement" if fmax_value <= max_candidate_fmax_eV_A else "needs_neb_refinement"
        atoms.info.update(candidate.info)
        atoms.info["event_id"] = event_id
        atoms.info["ts_audit_energy_eV"] = energy
        atoms.info["ts_audit_fmax_eV_A"] = fmax_value
        atoms.info["ts_refinement_status"] = status
        audited_images.append(atoms)
        records.append(
            {
                "event_id": event_id,
                "status": status,
                "queue_rank": 0,
                "audited_energy_eV": energy,
                "audited_fmax_eV_A": fmax_value,
                "barrier_forward_eV": barrier_forward,
                "barrier_reverse_eV": barrier_reverse,
                "max_candidate_fmax_eV_A": float(max_candidate_fmax_eV_A),
                "source_index": int(idx),
            }
        )

    def sort_key(record: dict) -> tuple[float, float]:
        barrier = record["barrier_forward_eV"]
        if not np.isfinite(barrier):
            barrier = record["audited_energy_eV"]
        return (-float(barrier), float(record["audited_fmax_eV_A"]))

    records.sort(key=sort_key)
    sorted_images = [audited_images[record["source_index"]] for record in records]
    for rank, record in enumerate(records, start=1):
        record["queue_rank"] = rank
        sorted_images[rank - 1].info["ts_queue_rank"] = rank

    fieldnames = [
        "event_id",
        "status",
        "queue_rank",
        "audited_energy_eV",
        "audited_fmax_eV_A",
        "barrier_forward_eV",
        "barrier_reverse_eV",
        "max_candidate_fmax_eV_A",
        "source_index",
    ]
    with (output / "validation_ts_refinement_queue.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record)
    (output / "validation_ts_refinement_queue.json").write_text(
        json.dumps({"queue": records}, indent=2, sort_keys=True)
    )
    if sorted_images:
        from ase.io import write

        write(output / "validation_ts_refinement_queue.xyz", sorted_images)
    else:
        (output / "validation_ts_refinement_queue.xyz").write_text("")
    return records


def _sorted_event_images(images: list[Atoms]) -> tuple[dict[str, list[Atoms]], list[str]]:
    grouped: dict[str, list[Atoms]] = {}
    order: list[str] = []
    for idx, image in enumerate(images):
        event_id = str(image.info.get("event_id", f"event_{idx:04d}"))
        if event_id not in grouped:
            grouped[event_id] = []
            order.append(event_id)
        grouped[event_id].append(image)
    for event_id in order:
        grouped[event_id].sort(key=lambda atoms: int(atoms.info.get("neb_image_index", 0)))
    return grouped, order


def _path_tangent(images: list[Atoms], candidate_index: int) -> np.ndarray:
    if len(images) < 2:
        raise ValueError("IRC probe requires at least two path images")
    if 0 < candidate_index < len(images) - 1:
        tangent = images[candidate_index + 1].get_positions() - images[candidate_index - 1].get_positions()
    elif candidate_index == 0:
        tangent = images[1].get_positions() - images[0].get_positions()
    else:
        tangent = images[-1].get_positions() - images[-2].get_positions()
    norm = float(np.linalg.norm(tangent))
    if norm <= 0.0 or not np.isfinite(norm):
        raise ValueError("IRC probe path tangent has zero or non-finite norm")
    return tangent / norm


def _relax_displaced_candidate(
    candidate: Atoms,
    displacement: np.ndarray,
    calc_factory: Callable[[], object],
    fmax: float,
    max_steps: int,
) -> tuple[Atoms, float, float]:
    atoms = candidate.copy()
    atoms.set_positions(candidate.get_positions() + displacement)
    atoms.calc = calc_factory()
    initial_energy = float(atoms.get_potential_energy())
    if max_steps > 0:
        optimizer = FIRE(atoms, logfile=None)
        optimizer.run(fmax=fmax, steps=max_steps)
    relaxed_energy = float(atoms.get_potential_energy())
    atoms.info.update(candidate.info)
    atoms.info["irc_initial_energy_eV"] = initial_energy
    atoms.info["irc_relaxed_energy_eV"] = relaxed_energy
    atoms.info["irc_relaxed_fmax_eV_A"] = max_force(atoms)
    return atoms, initial_energy, relaxed_energy


def probe_irc_connectivity(
    neb_images: list[Atoms],
    calc_factory: Callable[[], object],
    output_dir: str | Path,
    displacement_A: float = 0.05,
    endpoint_match_tolerance_A: float = 0.5,
    fmax: float = 0.05,
    max_steps: int = 200,
) -> list[dict]:
    """Relax small +/- tangent displacements from each NEB TS candidate.

    This is an IRC-style connectivity probe, not a rigorous mass-weighted IRC
    integrator. It is intended as a calculator-agnostic production handoff: if
    the two downhill branches relax near the NEB endpoints, the TS candidate is
    a better target for a formal TS/IRC workflow.
    """

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    grouped, order = _sorted_event_images(neb_images)
    records: list[dict] = []
    branch_images: list[Atoms] = []

    for event_id in order:
        images = grouped[event_id]
        if len(images) < 2:
            continue
        energies = [float(image.info.get("neb_energy_eV", float("nan"))) for image in images]
        finite = [(idx, energy) for idx, energy in enumerate(energies) if np.isfinite(energy)]
        if finite:
            candidate_index, candidate_energy = max(finite, key=lambda item: item[1])
        else:
            candidate_index, candidate_energy = 0, float("nan")
        candidate = images[candidate_index]
        tangent = _path_tangent(images, candidate_index)
        minus, minus_initial_energy, minus_energy = _relax_displaced_candidate(
            candidate,
            -float(displacement_A) * tangent,
            calc_factory,
            fmax,
            max_steps,
        )
        plus, plus_initial_energy, plus_energy = _relax_displaced_candidate(
            candidate,
            float(displacement_A) * tangent,
            calc_factory,
            fmax,
            max_steps,
        )
        initial_positions = images[0].get_positions()
        final_positions = images[-1].get_positions()
        minus_positions = minus.get_positions()
        plus_positions = plus.get_positions()
        minus_distance_to_initial = float(np.linalg.norm(minus_positions - initial_positions))
        minus_distance_to_final = float(np.linalg.norm(minus_positions - final_positions))
        plus_distance_to_initial = float(np.linalg.norm(plus_positions - initial_positions))
        plus_distance_to_final = float(np.linalg.norm(plus_positions - final_positions))
        minus_matches_initial = minus_distance_to_initial <= endpoint_match_tolerance_A
        minus_matches_final = minus_distance_to_final <= endpoint_match_tolerance_A
        plus_matches_initial = plus_distance_to_initial <= endpoint_match_tolerance_A
        plus_matches_final = plus_distance_to_final <= endpoint_match_tolerance_A
        if minus_matches_initial and plus_matches_final:
            connectivity = "minus_initial_plus_final"
        elif minus_matches_final and plus_matches_initial:
            connectivity = "minus_final_plus_initial"
        elif (minus_matches_initial and plus_matches_initial) or (minus_matches_final and plus_matches_final):
            connectivity = "same_basin"
        else:
            connectivity = "unresolved"

        minus.info["event_id"] = event_id
        minus.info["irc_branch"] = "minus"
        minus.info["irc_candidate_neb_image_index"] = int(candidate.info.get("neb_image_index", candidate_index))
        minus.info["irc_distance_to_initial_A"] = minus_distance_to_initial
        minus.info["irc_distance_to_final_A"] = minus_distance_to_final
        minus.info["irc_connectivity"] = connectivity
        plus.info["event_id"] = event_id
        plus.info["irc_branch"] = "plus"
        plus.info["irc_candidate_neb_image_index"] = int(candidate.info.get("neb_image_index", candidate_index))
        plus.info["irc_distance_to_initial_A"] = plus_distance_to_initial
        plus.info["irc_distance_to_final_A"] = plus_distance_to_final
        plus.info["irc_connectivity"] = connectivity
        branch_images.extend([minus, plus])

        records.append(
            {
                "event_id": event_id,
                "status": "irc_probe_completed",
                "connectivity": connectivity,
                "candidate_neb_image_index": int(candidate.info.get("neb_image_index", candidate_index)),
                "candidate_energy_eV": candidate_energy,
                "minus_initial_energy_eV": minus_initial_energy,
                "minus_relaxed_energy_eV": minus_energy,
                "minus_relaxed_fmax_eV_A": max_force(minus),
                "minus_distance_to_initial_A": minus_distance_to_initial,
                "minus_distance_to_final_A": minus_distance_to_final,
                "minus_endpoint_x_A": float(minus_positions[0, 0]),
                "plus_initial_energy_eV": plus_initial_energy,
                "plus_relaxed_energy_eV": plus_energy,
                "plus_relaxed_fmax_eV_A": max_force(plus),
                "plus_distance_to_initial_A": plus_distance_to_initial,
                "plus_distance_to_final_A": plus_distance_to_final,
                "plus_endpoint_x_A": float(plus_positions[0, 0]),
                "displacement_A": float(displacement_A),
                "endpoint_match_tolerance_A": float(endpoint_match_tolerance_A),
                "steps_max": int(max_steps),
                "target_fmax_eV_A": float(fmax),
            }
        )

    fieldnames = [
        "event_id",
        "status",
        "connectivity",
        "candidate_neb_image_index",
        "candidate_energy_eV",
        "minus_initial_energy_eV",
        "minus_relaxed_energy_eV",
        "minus_relaxed_fmax_eV_A",
        "minus_distance_to_initial_A",
        "minus_distance_to_final_A",
        "minus_endpoint_x_A",
        "plus_initial_energy_eV",
        "plus_relaxed_energy_eV",
        "plus_relaxed_fmax_eV_A",
        "plus_distance_to_initial_A",
        "plus_distance_to_final_A",
        "plus_endpoint_x_A",
        "displacement_A",
        "endpoint_match_tolerance_A",
        "steps_max",
        "target_fmax_eV_A",
    ]
    with (output / "validation_irc_probe.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record)
    (output / "validation_irc_probe.json").write_text(
        json.dumps({"events": records}, indent=2, sort_keys=True)
    )
    if branch_images:
        from ase.io import write

        write(output / "validation_irc_probe.xyz", branch_images)
    else:
        (output / "validation_irc_probe.xyz").write_text("")
    return records


def _candidate_index_from_path(images: list[Atoms]) -> tuple[int, float]:
    energies = [float(image.info.get("neb_energy_eV", float("nan"))) for image in images]
    finite = [(idx, energy) for idx, energy in enumerate(energies) if np.isfinite(energy)]
    if finite:
        return max(finite, key=lambda item: item[1])
    return 0, float("nan")


def _refine_dimer_from_candidate(
    candidate: Atoms,
    mode: np.ndarray,
    calc_factory: Callable[[], object],
    displacement_A: float,
    fmax: float,
    max_steps: int,
) -> tuple[Atoms, float]:
    from ase.mep.dimer import DimerControl, MinModeAtoms, MinModeTranslate

    atoms = candidate.copy()
    atoms.calc = calc_factory()
    control = DimerControl(
        logfile=None,
        eigenmode_logfile=None,
        initial_eigenmode_method="displacement",
        displacement_method="vector",
        mask=[True] * len(atoms),
        trial_trans_step=max(0.01, min(float(displacement_A), 0.05)),
        maximum_translation=0.2,
    )
    dimer_atoms = MinModeAtoms(
        atoms,
        control=control,
        eigenmodes=[mode],
        random_seed=0,
    )
    if displacement_A > 0:
        dimer_atoms.displace(
            displacement_vector=float(displacement_A) * mode,
            method="vector",
            log=False,
        )
    if max_steps > 0:
        optimizer = MinModeTranslate(dimer_atoms, logfile=None)
        optimizer.run(fmax=fmax, steps=max_steps)
    refined = dimer_atoms.get_atoms().copy()
    refined.calc = calc_factory()
    curvature = float(dimer_atoms.get_curvature())
    return refined, curvature


def refine_ts_from_neb_paths(
    neb_images: list[Atoms],
    calc_factory: Callable[[], object],
    output_dir: str | Path,
    displacement_A: float = 0.01,
    fmax: float = 0.05,
    max_steps: int = 200,
) -> list[dict]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    grouped, order = _sorted_event_images(neb_images)
    records: list[dict] = []
    refined_images: list[Atoms] = []

    for event_id in order:
        images = grouped[event_id]
        if len(images) < 2:
            continue
        candidate_index, candidate_energy = _candidate_index_from_path(images)
        candidate = images[candidate_index]
        mode = _path_tangent(images, candidate_index)
        refined, curvature = _refine_dimer_from_candidate(
            candidate,
            mode,
            calc_factory,
            displacement_A,
            fmax,
            max_steps,
        )
        refined_energy = float(refined.get_potential_energy())
        refined_fmax = max_force(refined)
        status = "ts_refined" if refined_fmax <= fmax and curvature < 0.0 else "ts_refinement_incomplete"
        refined.info.update(candidate.info)
        refined.info["event_id"] = event_id
        refined.info["ts_refinement_status"] = status
        refined.info["ts_refined_energy_eV"] = refined_energy
        refined.info["ts_refined_fmax_eV_A"] = refined_fmax
        refined.info["ts_refined_curvature"] = curvature
        refined.info["ts_refined_source_neb_image_index"] = int(candidate.info.get("neb_image_index", candidate_index))
        refined_images.append(refined)
        records.append(
            {
                "event_id": event_id,
                "status": status,
                "source_neb_image_index": int(candidate.info.get("neb_image_index", candidate_index)),
                "source_candidate_energy_eV": candidate_energy,
                "refined_energy_eV": refined_energy,
                "refined_fmax_eV_A": refined_fmax,
                "curvature": curvature,
                "refined_x_A": float(refined.get_positions()[0, 0]),
                "displacement_A": float(displacement_A),
                "steps_max": int(max_steps),
                "target_fmax_eV_A": float(fmax),
            }
        )

    fieldnames = [
        "event_id",
        "status",
        "source_neb_image_index",
        "source_candidate_energy_eV",
        "refined_energy_eV",
        "refined_fmax_eV_A",
        "curvature",
        "refined_x_A",
        "displacement_A",
        "steps_max",
        "target_fmax_eV_A",
    ]
    with (output / "validation_ts_refined.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record)
    (output / "validation_ts_refined.json").write_text(
        json.dumps({"events": records}, indent=2, sort_keys=True)
    )
    if refined_images:
        from ase.io import write

        write(output / "validation_ts_refined.xyz", refined_images)
    else:
        (output / "validation_ts_refined.xyz").write_text("")
    return records


def _read_xyz_if_nonempty(path: Path) -> list[Atoms]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    from ase.io import read

    frames = read(path, ":")
    return list(frames)


def run_validation_pipeline(
    event_frames: list[Atoms],
    calc_factory: Callable[[], object],
    output_dir: str | Path,
    endpoint_fmax: float = 0.05,
    endpoint_max_steps: int = 100,
    neb_n_images: int = 7,
    neb_fmax: float = 0.1,
    neb_max_steps: int = 0,
    neb_climb: bool = False,
    ts_displacement_A: float = 0.01,
    ts_fmax: float = 0.05,
    ts_max_steps: int = 200,
    irc_displacement_A: float = 0.05,
    irc_endpoint_match_tolerance_A: float = 0.5,
    irc_fmax: float = 0.05,
    irc_max_steps: int = 200,
    audit_max_candidate_fmax_eV_A: float = 5.0,
    topology_atom_indices: list[int] | None = None,
) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    endpoint_records = relax_validation_endpoints(
        event_frames,
        calc_factory=calc_factory,
        output_dir=output,
        fmax=endpoint_fmax,
        max_steps=endpoint_max_steps,
    )
    endpoint_images = _read_xyz_if_nonempty(output / "validation_endpoints.xyz")
    topology_records = analyze_relaxed_endpoint_topology(
        endpoint_images,
        output_dir=output,
        atom_indices=topology_atom_indices,
        original_event_frames=event_frames,
    )
    neb_records = build_neb_paths(
        endpoint_images,
        calc_factory=calc_factory,
        output_dir=output,
        n_images=neb_n_images,
        fmax=neb_fmax,
        max_steps=neb_max_steps,
        climb=neb_climb,
    )
    neb_images = _read_xyz_if_nonempty(output / "validation_neb_paths.xyz")
    ts_refined_records = refine_ts_from_neb_paths(
        neb_images,
        calc_factory=calc_factory,
        output_dir=output,
        displacement_A=ts_displacement_A,
        fmax=ts_fmax,
        max_steps=ts_max_steps,
    )
    irc_records = probe_irc_connectivity(
        neb_images,
        calc_factory=calc_factory,
        output_dir=output,
        displacement_A=irc_displacement_A,
        endpoint_match_tolerance_A=irc_endpoint_match_tolerance_A,
        fmax=irc_fmax,
        max_steps=irc_max_steps,
    )
    ts_candidate_records = extract_ts_candidates(neb_images, output_dir=output)
    ts_candidates = _read_xyz_if_nonempty(output / "validation_ts_candidates.xyz")
    ts_audit_records = audit_ts_candidates(
        ts_candidates,
        calc_factory=calc_factory,
        output_dir=output,
        max_candidate_fmax_eV_A=audit_max_candidate_fmax_eV_A,
    )

    topology_counts = validation_topology_summary_counts(topology_records)
    quality_counts = validation_event_quality_counts(
        topology_records,
        endpoint_records,
        endpoint_fmax=endpoint_fmax,
    )
    summary = {
        "status": "completed",
        "n_input_frames": len(event_frames),
        "n_endpoint_events": len(endpoint_records),
        **topology_counts,
        **quality_counts,
        "n_neb_events": len(neb_records),
        "n_ts_refined_events": len(ts_refined_records),
        "n_irc_probe_events": len(irc_records),
        "n_ts_candidates": len(ts_candidate_records),
        "n_ts_audit_records": len(ts_audit_records),
        "parameters": {
            "endpoint_fmax": float(endpoint_fmax),
            "endpoint_max_steps": int(endpoint_max_steps),
            "neb_n_images": int(neb_n_images),
            "neb_fmax": float(neb_fmax),
            "neb_max_steps": int(neb_max_steps),
            "neb_climb": bool(neb_climb),
            "ts_displacement_A": float(ts_displacement_A),
            "ts_fmax": float(ts_fmax),
            "ts_max_steps": int(ts_max_steps),
            "irc_displacement_A": float(irc_displacement_A),
            "irc_endpoint_match_tolerance_A": float(irc_endpoint_match_tolerance_A),
            "irc_fmax": float(irc_fmax),
            "irc_max_steps": int(irc_max_steps),
            "audit_max_candidate_fmax_eV_A": float(audit_max_candidate_fmax_eV_A),
            "topology_atom_indices": topology_atom_indices,
        },
        "artifacts": [
            "validation_endpoints.csv",
            "validation_endpoints.json",
            "validation_endpoints.xyz",
            "validation_topology_check.csv",
            "validation_topology_check.json",
            "validation_neb_summary.csv",
            "validation_neb_summary.json",
            "validation_neb_paths.xyz",
            "validation_ts_refined.csv",
            "validation_ts_refined.json",
            "validation_ts_refined.xyz",
            "validation_irc_probe.csv",
            "validation_irc_probe.json",
            "validation_irc_probe.xyz",
            "validation_ts_candidates.csv",
            "validation_ts_candidates.json",
            "validation_ts_candidates.xyz",
            "validation_ts_refinement_queue.csv",
            "validation_ts_refinement_queue.json",
            "validation_ts_refinement_queue.xyz",
        ],
    }
    (output / "validation_pipeline_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True)
    )
    return summary
