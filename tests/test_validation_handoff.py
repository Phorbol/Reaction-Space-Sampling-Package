import csv
import json

from ase import Atoms

from nanoreactor.topology import EventDetector


def test_event_detector_captures_before_after_frames_and_writes_validation_queue(tmp_path):
    bonded = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.70, 0.0, 0.0]])
    broken = Atoms("H2", positions=[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    detector = EventDetector()

    assert detector.update(bonded, step=0, time_fs=0.0, energy_components={"energy_phys_eV": -1.0}) is False
    assert detector.update(broken, step=1, time_fs=1.0, energy_components={"energy_phys_eV": 0.2}) is True
    detector.write_validation_outputs(tmp_path)

    assert detector.events[0]["event_id"] == "event_0000"
    assert detector.events[0]["frame_before_index"] == 0
    assert detector.events[0]["frame_after_index"] == 1
    assert len(detector.event_frames) == 2
    rows = list(csv.DictReader((tmp_path / "validation_queue.csv").open()))
    assert rows[0]["event_id"] == "event_0000"
    assert rows[0]["status"] == "pending"
    assert "pending_since_step" in rows[0]
    assert "persistence_steps" in rows[0]
    queue = json.loads((tmp_path / "validation_queue.json").read_text())
    assert queue["events"][0]["event_id"] == "event_0000"
    assert (tmp_path / "event_frames.xyz").exists()


def test_event_detector_ignores_transient_graph_change_until_persistent():
    bonded = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.70, 0.0, 0.0]])
    broken = Atoms("H2", positions=[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    detector = EventDetector(min_persistence_steps=2)

    assert detector.update(bonded, step=0, time_fs=0.0, energy_components={}) is False
    assert detector.update(broken, step=1, time_fs=1.0, energy_components={}) is False
    assert detector.update(bonded, step=2, time_fs=2.0, energy_components={}) is False
    assert detector.events == []

    assert detector.update(broken, step=3, time_fs=3.0, energy_components={}) is False
    assert detector.update(broken, step=4, time_fs=4.0, energy_components={}) is True
    assert detector.events[0]["step"] == 4
    assert detector.events[0]["pending_since_step"] == 3


def test_event_detector_uses_stable_topology_representative_for_before_endpoint():
    stable_bonded = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.70, 0.0, 0.0]])
    near_transition_bonded = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.76, 0.0, 0.0]])
    broken = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.90, 0.0, 0.0]])
    detector = EventDetector(min_persistence_steps=1)

    assert detector.update(stable_bonded, step=0, time_fs=0.0, energy_components={"energy_phys_eV": -1.0}) is False
    assert detector.update(near_transition_bonded, step=1, time_fs=1.0, energy_components={"energy_phys_eV": 0.2}) is False
    assert detector.update(broken, step=2, time_fs=2.0, energy_components={"energy_phys_eV": 0.5}) is True

    before = detector.event_frames[0]
    assert before.get_distance(0, 1) == stable_bonded.get_distance(0, 1)
    assert detector.events[0]["before_endpoint_source"] == "stable_topology_representative"


def test_event_detector_prefers_topology_margin_over_energy_for_unbonded_before_endpoint():
    far_unbonded = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.40, 0.0, 0.0]])
    near_unbonded = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.90, 0.0, 0.0]])
    bonded = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.70, 0.0, 0.0]])
    detector = EventDetector(min_persistence_steps=1)

    assert detector.update(far_unbonded, step=0, time_fs=0.0, energy_components={"energy_phys_eV": 0.5}) is False
    assert detector.update(near_unbonded, step=1, time_fs=1.0, energy_components={"energy_phys_eV": -1.0}) is False
    assert detector.update(bonded, step=2, time_fs=2.0, energy_components={"energy_phys_eV": -2.0}) is True

    before = detector.event_frames[0]
    assert before.get_distance(0, 1) == far_unbonded.get_distance(0, 1)
