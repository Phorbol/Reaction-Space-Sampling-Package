from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.data import covalent_radii

from nanoreactor.geometry import minimum_image_displacement


def bond_edges(
    atoms: Atoms,
    scale_default: float = 1.25,
    scale_hydrogen: float = 1.25,
    scale_metal: float = 1.45,
    atom_indices: list[int] | None = None,
):
    positions = atoms.get_positions()
    numbers = atoms.get_atomic_numbers()
    pbc = atoms.pbc
    cell = atoms.cell.array
    indices = list(range(len(atoms))) if atom_indices is None else [int(i) for i in atom_indices]
    edges: set[tuple[int, int]] = set()
    for local_i, i in enumerate(indices[:-1]):
        js = indices[local_i + 1 :]
        disp = positions[js] - positions[i]
        if np.asarray(pbc, dtype=bool).any() and len(js) > 0:
            disp = minimum_image_displacement(disp, cell, pbc)
        dist = np.linalg.norm(disp, axis=1)
        for local_j, d in enumerate(dist):
            j = js[local_j]
            scale = scale_default
            if numbers[i] == 1 or numbers[j] == 1:
                scale = scale_hydrogen
            if numbers[i] > 20 or numbers[j] > 20:
                scale = scale_metal
            cutoff = scale * (covalent_radii[numbers[i]] + covalent_radii[numbers[j]])
            if d < cutoff:
                edges.add((i, j))
    return edges


def bond_graph_margin(atoms: Atoms, edges: set[tuple[int, int]], atom_indices: list[int] | None = None) -> float:
    positions = atoms.get_positions()
    numbers = atoms.get_atomic_numbers()
    pbc = atoms.pbc
    cell = atoms.cell.array
    indices = list(range(len(atoms))) if atom_indices is None else [int(i) for i in atom_indices]
    margins: list[float] = []
    for local_i, i in enumerate(indices[:-1]):
        js = indices[local_i + 1 :]
        disp = positions[js] - positions[i]
        if np.asarray(pbc, dtype=bool).any() and len(js) > 0:
            disp = minimum_image_displacement(disp, cell, pbc)
        dist = np.linalg.norm(disp, axis=1)
        for local_j, d in enumerate(dist):
            j = js[local_j]
            scale = 1.25
            if numbers[i] == 1 or numbers[j] == 1:
                scale = 1.25
            if numbers[i] > 20 or numbers[j] > 20:
                scale = 1.45
            cutoff = scale * (covalent_radii[numbers[i]] + covalent_radii[numbers[j]])
            if (i, j) in edges:
                margins.append(float(cutoff - d))
            else:
                margins.append(float(d - cutoff))
    return min(margins) if margins else float("inf")


def connected_components_from_edges(
    edges: set[tuple[int, int]],
    atom_indices: list[int] | None,
    n_atoms: int,
) -> list[list[int]]:
    indices = list(range(n_atoms)) if atom_indices is None else [int(i) for i in atom_indices]
    adjacency = {idx: set() for idx in indices}
    selected = set(indices)
    for i, j in edges:
        if i in selected and j in selected:
            adjacency[i].add(j)
            adjacency[j].add(i)
    components: list[list[int]] = []
    seen: set[int] = set()
    for start in indices:
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        component: list[int] = []
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbor in sorted(adjacency[node]):
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        components.append(sorted(component))
    return components


@dataclass
class EventDetector:
    min_persistence_steps: int = 1
    atom_indices: list[int] | None = None
    previous_edges: set[tuple[int, int]] | None = None
    previous_atoms: Atoms | None = None
    pending_edges: set[tuple[int, int]] | None = None
    pending_before_atoms: Atoms | None = None
    pending_before_source: str = "previous_frame"
    pending_since_step: int | None = None
    pending_since_time_fs: float | None = None
    pending_count: int = 0
    stable_representatives: dict[tuple[tuple[int, int], ...], tuple[Atoms, float, float]] = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    event_frames: list[Atoms] = field(default_factory=list)

    @staticmethod
    def _edge_key(edges: set[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
        return tuple(sorted(edges))

    def _record_stable_representative(self, edges: set[tuple[int, int]], atoms: Atoms, energy_components: dict) -> None:
        key = self._edge_key(edges)
        energy = float(energy_components.get("energy_phys_eV", float("inf")))
        margin = bond_graph_margin(atoms, edges, atom_indices=self.atom_indices)
        current = self.stable_representatives.get(key)
        if current is None or margin > current[1] + 1e-9 or (abs(margin - current[1]) <= 1e-9 and energy < current[2]):
            self.stable_representatives[key] = (atoms.copy(), margin, energy)

    def _representative_for(self, edges: set[tuple[int, int]]) -> tuple[Atoms | None, str]:
        representative = self.stable_representatives.get(self._edge_key(edges))
        if representative is None:
            return None, "previous_frame"
        return representative[0].copy(), "stable_topology_representative"

    def update(self, atoms: Atoms, step: int, time_fs: float, energy_components: dict) -> bool:
        current = bond_edges(atoms, atom_indices=self.atom_indices)
        if self.previous_edges is None:
            self.previous_edges = current
            self.previous_atoms = atoms.copy()
            self._record_stable_representative(current, atoms, energy_components)
            return False
        if current == self.previous_edges:
            self.pending_edges = None
            self.pending_before_atoms = None
            self.pending_before_source = "previous_frame"
            self.pending_since_step = None
            self.pending_since_time_fs = None
            self.pending_count = 0
            self.previous_edges = current
            self.previous_atoms = atoms.copy()
            self._record_stable_representative(current, atoms, energy_components)
            return False

        if self.pending_edges != current:
            self.pending_edges = current
            representative, source = self._representative_for(self.previous_edges)
            self.pending_before_atoms = representative
            self.pending_before_source = source
            if self.pending_before_atoms is None:
                self.pending_before_atoms = self.previous_atoms.copy() if self.previous_atoms is not None else atoms.copy()
            self.pending_since_step = int(step)
            self.pending_since_time_fs = float(time_fs)
            self.pending_count = 1
        else:
            self.pending_count += 1

        if self.pending_count < max(1, int(self.min_persistence_steps)):
            return False

        formed = sorted(current - self.previous_edges)
        broken = sorted(self.previous_edges - current)
        event_id = f"event_{len(self.events):04d}"
        before_index = len(self.event_frames)
        if self.pending_before_atoms is not None:
            before = self.pending_before_atoms.copy()
        elif self.previous_atoms is None:
            before = atoms.copy()
        else:
            before = self.previous_atoms.copy()
        after = atoms.copy()
        before.info["event_id"] = event_id
        before.info["event_role"] = "before"
        before.info["event_step"] = int(step)
        before.info["event_time_fs"] = float(time_fs)
        after.info["event_id"] = event_id
        after.info["event_role"] = "after"
        after.info["event_step"] = int(step)
        after.info["event_time_fs"] = float(time_fs)
        self.event_frames.extend([before, after])
        event = {
            "event_id": event_id,
            "step": step,
            "time_fs": time_fs,
            "formed": [[int(i), int(j)] for i, j in formed],
            "broken": [[int(i), int(j)] for i, j in broken],
            "frame_before_index": before_index,
            "frame_after_index": before_index + 1,
            "before_endpoint_source": self.pending_before_source,
            "pending_since_step": self.pending_since_step,
            "pending_since_time_fs": self.pending_since_time_fs,
            "persistence_steps": self.pending_count,
        }
        event.update({k: float(v) for k, v in energy_components.items() if isinstance(v, (int, float))})
        self.events.append(event)
        self.previous_edges = current
        self.previous_atoms = atoms.copy()
        self._record_stable_representative(current, atoms, energy_components)
        self.pending_edges = None
        self.pending_before_atoms = None
        self.pending_before_source = "previous_frame"
        self.pending_since_step = None
        self.pending_since_time_fs = None
        self.pending_count = 0
        return True

    def write_validation_outputs(self, output_dir: str | Path) -> None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        with (output / "validation_queue.csv").open("w", newline="") as handle:
            fieldnames = [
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
            ]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for event in self.events:
                writer.writerow(
                    {
                        "event_id": event.get("event_id", ""),
                        "status": "pending",
                        "step": event.get("step", ""),
                        "time_fs": event.get("time_fs", ""),
                        "formed": json.dumps(event.get("formed", [])),
                        "broken": json.dumps(event.get("broken", [])),
                        "frame_before_index": event.get("frame_before_index", ""),
                        "frame_after_index": event.get("frame_after_index", ""),
                        "before_endpoint_source": event.get("before_endpoint_source", ""),
                        "pending_since_step": event.get("pending_since_step", ""),
                        "pending_since_time_fs": event.get("pending_since_time_fs", ""),
                        "persistence_steps": event.get("persistence_steps", ""),
                        "energy_phys_eV": event.get("energy_phys_eV", ""),
                        "energy_total_eV": event.get("energy_total_eV", ""),
                    }
                )
        (output / "validation_queue.json").write_text(
            json.dumps({"events": self.events}, indent=2, sort_keys=True)
        )
        if self.event_frames:
            from ase.io import write

            write(output / "event_frames.xyz", self.event_frames)
        else:
            (output / "event_frames.xyz").write_text("")
