from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from ase import Atoms

from nanoreactor.geometry import minimum_pair_distance


@dataclass(slots=True)
class SafetyThresholds:
    max_force_eV_A: float = 50.0
    min_pair_distance_A: float = 0.35
    max_temperature_K: float = 10000.0
    max_wall_energy_eV: float = 20.0
    max_energy_disagreement_eV: float = float("inf")
    max_force_disagreement_eV_A: float = float("inf")


@dataclass(slots=True)
class SafetyResult:
    step: int
    time_fs: float
    status: str
    reasons: list[str]
    max_force_eV_A: float
    min_pair_distance_A: float
    temperature_K: float
    wall_energy_eV: float
    energy_total_eV: float
    energy_disagreement_eV: float
    force_disagreement_eV_A: float


class SafetyMonitor:
    def __init__(self, output_dir: str | Path, thresholds: SafetyThresholds | None = None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.thresholds = thresholds or SafetyThresholds()
        self.results: list[SafetyResult] = []
        self.candidates: list[Atoms] = []

    def observe(
        self,
        atoms: Atoms,
        step: int,
        time_fs: float,
        forces_eV_A,
        temperature_K: float,
        wall_energy_eV: float,
        energy_total_eV: float,
        uncertainty_metrics: dict | None = None,
    ) -> SafetyResult:
        uncertainty_metrics = uncertainty_metrics or {}
        forces = np.asarray(forces_eV_A, dtype=float)
        finite = bool(
            np.isfinite(forces).all()
            and np.isfinite(temperature_K)
            and np.isfinite(wall_energy_eV)
            and np.isfinite(energy_total_eV)
        )
        max_force = float(np.max(np.linalg.norm(forces, axis=1))) if len(forces) else 0.0
        min_dist = minimum_pair_distance(atoms)
        energy_disagreement = float(uncertainty_metrics.get("energy_disagreement_eV", 0.0))
        force_disagreement = float(uncertainty_metrics.get("force_disagreement_eV_A", 0.0))
        reasons: list[str] = []
        if not finite:
            reasons.append("nonfinite")
        if max_force > self.thresholds.max_force_eV_A:
            reasons.append("high_force")
        if min_dist < self.thresholds.min_pair_distance_A:
            reasons.append("short_pair_distance")
        if temperature_K > self.thresholds.max_temperature_K:
            reasons.append("high_temperature")
        if wall_energy_eV > self.thresholds.max_wall_energy_eV:
            reasons.append("high_wall_energy")
        if energy_disagreement > self.thresholds.max_energy_disagreement_eV:
            reasons.append("high_energy_disagreement")
        if force_disagreement > self.thresholds.max_force_disagreement_eV_A:
            reasons.append("high_force_disagreement")
        status = "flagged" if reasons else "ok"
        result = SafetyResult(
            step=int(step),
            time_fs=float(time_fs),
            status=status,
            reasons=reasons,
            max_force_eV_A=max_force,
            min_pair_distance_A=float(min_dist),
            temperature_K=float(temperature_K),
            wall_energy_eV=float(wall_energy_eV),
            energy_total_eV=float(energy_total_eV),
            energy_disagreement_eV=energy_disagreement,
            force_disagreement_eV_A=force_disagreement,
        )
        self.results.append(result)
        if reasons:
            candidate = atoms.copy()
            candidate.info.update(
                {
                    "safety_step": int(step),
                    "safety_time_fs": float(time_fs),
                    "safety_reasons": ",".join(reasons),
                    "max_force_eV_A": max_force,
                    "min_pair_distance_A": float(min_dist),
                    "temperature_K": float(temperature_K),
                    "wall_energy_eV": float(wall_energy_eV),
                    "energy_total_eV": float(energy_total_eV),
                    "energy_disagreement_eV": energy_disagreement,
                    "force_disagreement_eV_A": force_disagreement,
                }
            )
            self.candidates.append(candidate)
        return result

    def summary(self) -> dict:
        reason_counts: Counter[str] = Counter()
        for result in self.results:
            reason_counts.update(result.reasons)
        flagged = [result for result in self.results if result.status == "flagged"]
        return {
            "n_steps": len(self.results),
            "n_flagged_steps": len(flagged),
            "reason_counts": dict(reason_counts),
            "max_force_eV_A": max((r.max_force_eV_A for r in self.results), default=0.0),
            "min_pair_distance_A": min((r.min_pair_distance_A for r in self.results), default=float("inf")),
            "max_temperature_K": max((r.temperature_K for r in self.results), default=0.0),
            "max_wall_energy_eV": max((r.wall_energy_eV for r in self.results), default=0.0),
            "max_energy_disagreement_eV": max((r.energy_disagreement_eV for r in self.results), default=0.0),
            "max_force_disagreement_eV_A": max((r.force_disagreement_eV_A for r in self.results), default=0.0),
        }

    def write_outputs(self) -> None:
        with (self.output_dir / "safety.csv").open("w", newline="") as handle:
            fieldnames = [
                "step",
                "time_fs",
                "status",
                "reasons",
                "max_force_eV_A",
                "min_pair_distance_A",
                "temperature_K",
                "wall_energy_eV",
                "energy_total_eV",
                "energy_disagreement_eV",
                "force_disagreement_eV_A",
            ]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for result in self.results:
                row = asdict(result)
                row["reasons"] = ",".join(result.reasons)
                writer.writerow(row)

        (self.output_dir / "safety_summary.json").write_text(
            json.dumps(self.summary(), indent=2, sort_keys=True)
        )

        if self.candidates:
            from ase.io import write

            write(self.output_dir / "active_learning_candidates.xyz", self.candidates)
