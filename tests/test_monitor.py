import csv
import json

import numpy as np
from ase import Atoms

from nanoreactor.monitor import SafetyMonitor, SafetyThresholds


def test_safety_monitor_flags_high_force_and_bad_distance(tmp_path):
    monitor = SafetyMonitor(
        thresholds=SafetyThresholds(
            max_force_eV_A=1.0,
            min_pair_distance_A=0.5,
            max_temperature_K=1000.0,
            max_wall_energy_eV=2.0,
        ),
        output_dir=tmp_path,
    )
    atoms = Atoms("He2", positions=[[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]])
    forces = np.array([[3.0, 0.0, 0.0], [-3.0, 0.0, 0.0]])

    result = monitor.observe(
        atoms=atoms,
        step=5,
        time_fs=2.5,
        forces_eV_A=forces,
        temperature_K=1200.0,
        wall_energy_eV=3.0,
        energy_total_eV=1.2,
    )
    monitor.write_outputs()

    assert result.status == "flagged"
    assert set(result.reasons) == {"high_force", "short_pair_distance", "high_temperature", "high_wall_energy"}
    rows = list(csv.DictReader((tmp_path / "safety.csv").open()))
    assert rows[0]["status"] == "flagged"
    summary = json.loads((tmp_path / "safety_summary.json").read_text())
    assert summary["n_flagged_steps"] == 1
    assert summary["reason_counts"]["high_force"] == 1
    assert (tmp_path / "active_learning_candidates.xyz").exists()


def test_safety_monitor_marks_clean_step(tmp_path):
    monitor = SafetyMonitor(output_dir=tmp_path)
    atoms = Atoms("He2", positions=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    forces = np.zeros((2, 3))

    result = monitor.observe(
        atoms=atoms,
        step=1,
        time_fs=0.5,
        forces_eV_A=forces,
        temperature_K=300.0,
        wall_energy_eV=0.0,
        energy_total_eV=-0.1,
    )

    assert result.status == "ok"
    assert result.reasons == []


def test_safety_monitor_flags_committee_disagreement_and_writes_metrics(tmp_path):
    monitor = SafetyMonitor(
        output_dir=tmp_path,
        thresholds=SafetyThresholds(
            max_force_eV_A=10.0,
            min_pair_distance_A=0.5,
            max_temperature_K=1000.0,
            max_wall_energy_eV=2.0,
            max_energy_disagreement_eV=0.1,
            max_force_disagreement_eV_A=0.2,
        ),
    )
    atoms = Atoms("He2", positions=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])

    result = monitor.observe(
        atoms=atoms,
        step=2,
        time_fs=1.0,
        forces_eV_A=np.zeros((2, 3)),
        temperature_K=300.0,
        wall_energy_eV=0.0,
        energy_total_eV=-0.1,
        uncertainty_metrics={
            "energy_disagreement_eV": 0.15,
            "force_disagreement_eV_A": 0.25,
        },
    )
    monitor.write_outputs()

    assert result.status == "flagged"
    assert set(result.reasons) == {"high_energy_disagreement", "high_force_disagreement"}
    rows = list(csv.DictReader((tmp_path / "safety.csv").open()))
    assert rows[0]["energy_disagreement_eV"] == "0.15"
    assert rows[0]["force_disagreement_eV_A"] == "0.25"
    summary = json.loads((tmp_path / "safety_summary.json").read_text())
    assert summary["reason_counts"]["high_energy_disagreement"] == 1
