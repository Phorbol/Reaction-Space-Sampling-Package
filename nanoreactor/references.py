from __future__ import annotations

from dataclasses import dataclass, field

from ase import Atoms

from nanoreactor.biases import RMSDReferenceListBias
from nanoreactor.geometry import minimum_pair_distance
from nanoreactor.state import ReactorState


@dataclass(slots=True)
class ReferenceCriteria:
    dump_interval_fs: float = 500.0
    rmsd_min_A: float = 0.3
    max_wall_energy_eV: float = float("inf")
    min_pair_distance_A: float = 0.3
    max_temperature_K: float = float("inf")
    force_topology_changes: bool = True


@dataclass(slots=True)
class LinkedReferenceCriteria:
    dump_interval_fs: float
    min_distance: float = 0.0
    max_wall_energy_eV: float = float("inf")
    min_pair_distance_A: float = 0.3
    max_temperature_K: float = float("inf")


@dataclass
class ReferenceManager:
    bias: RMSDReferenceListBias
    criteria: ReferenceCriteria = field(default_factory=ReferenceCriteria)
    linked_biases: list = field(default_factory=list)
    linked_criteria: list[LinkedReferenceCriteria | None] = field(default_factory=list)
    last_dump_time_fs: float | None = None
    linked_last_dump_time_fs: list[float | None] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=lambda: {
        "added": 0,
        "pruned": 0,
        "rejected_too_close": 0,
        "rejected_bad_geometry": 0,
        "rejected_hot": 0,
        "rejected_wall": 0,
        "skipped_interval": 0,
    })

    def initialize(self, atoms: Atoms) -> None:
        if self.bias.n_refs == 0:
            self.bias.add_reference(atoms, step=0)
            for linked_bias in self.linked_biases:
                linked_bias.add_reference(atoms, step=0)
            self.linked_last_dump_time_fs = [0.0 for _linked_bias in self.linked_biases]
            self.stats["added"] += 1
            self.last_dump_time_fs = 0.0

    def _ensure_linked_state(self) -> None:
        while len(self.linked_criteria) < len(self.linked_biases):
            self.linked_criteria.append(None)
        while len(self.linked_last_dump_time_fs) < len(self.linked_biases):
            self.linked_last_dump_time_fs.append(None)

    def _maybe_update_linked(
        self,
        atoms: Atoms,
        state: ReactorState,
        wall_energy_eV: float,
        primary_added: bool,
    ) -> None:
        self._ensure_linked_state()
        for idx, (linked_bias, criteria) in enumerate(zip(self.linked_biases, self.linked_criteria, strict=True)):
            if criteria is None:
                if primary_added:
                    linked_bias.add_reference(atoms, step=state.step)
                    self.linked_last_dump_time_fs[idx] = state.time_fs
                continue
            if state.temperature_K > criteria.max_temperature_K:
                continue
            if wall_energy_eV > criteria.max_wall_energy_eV:
                continue
            if minimum_pair_distance(atoms) < criteria.min_pair_distance_A:
                continue
            last_time = self.linked_last_dump_time_fs[idx]
            if last_time is not None and state.time_fs - last_time + 1e-12 < criteria.dump_interval_fs:
                continue
            if linked_bias.min_distance(atoms) < criteria.min_distance:
                self.linked_last_dump_time_fs[idx] = state.time_fs
                continue
            linked_bias.add_reference(atoms, step=state.step)
            self.linked_last_dump_time_fs[idx] = state.time_fs

    def maybe_update(
        self,
        atoms: Atoms,
        state: ReactorState,
        wall_energy_eV: float,
        topology_changed: bool = False,
    ) -> bool:
        force_update = topology_changed and self.criteria.force_topology_changes
        primary_added = False
        if self.last_dump_time_fs is not None:
            elapsed = state.time_fs - self.last_dump_time_fs
            if elapsed + 1e-12 < self.criteria.dump_interval_fs and not force_update:
                self.stats["skipped_interval"] += 1
                self._maybe_update_linked(atoms, state, wall_energy_eV, primary_added=False)
                return False

        if state.temperature_K > self.criteria.max_temperature_K:
            self.stats["rejected_hot"] += 1
            self._maybe_update_linked(atoms, state, wall_energy_eV, primary_added=False)
            return False
        if wall_energy_eV > self.criteria.max_wall_energy_eV:
            self.stats["rejected_wall"] += 1
            self._maybe_update_linked(atoms, state, wall_energy_eV, primary_added=False)
            return False
        if minimum_pair_distance(atoms) < self.criteria.min_pair_distance_A:
            self.stats["rejected_bad_geometry"] += 1
            self._maybe_update_linked(atoms, state, wall_energy_eV, primary_added=False)
            return False

        min_rmsd = self.bias.min_rmsd(atoms)
        if not force_update and min_rmsd < self.criteria.rmsd_min_A:
            self.stats["rejected_too_close"] += 1
            self.last_dump_time_fs = state.time_fs
            self._maybe_update_linked(atoms, state, wall_energy_eV, primary_added=False)
            return False

        before = self.bias.n_refs
        self.bias.add_reference(atoms, step=state.step)
        primary_added = True
        self.stats["added"] += 1
        pruned = max(0, before + 1 - self.bias.n_refs)
        self.stats["pruned"] += pruned
        self.last_dump_time_fs = state.time_fs
        self._maybe_update_linked(atoms, state, wall_energy_eV, primary_added=primary_added)
        return True
