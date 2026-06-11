from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from ase import Atoms

from nanoreactor.integrators import LangevinIntegrator
from nanoreactor.monitor import SafetyMonitor
from nanoreactor.potentials import ASEPotentialAdapter
from nanoreactor.products import ProductExtractor
from nanoreactor.references import ReferenceManager
from nanoreactor.reporting import Reporter
from nanoreactor.state import ReactorState
from nanoreactor.topology import EventDetector


@dataclass
class NanoReactorDriver:
    atoms: Atoms
    potential: ASEPotentialAdapter
    biases: Sequence
    integrator: LangevinIntegrator
    reference_manager: ReferenceManager
    output_dir: str | Path
    trajectory_interval: int = 10
    log_interval: int = 10
    safety_monitor: SafetyMonitor | None = None
    topology_min_persistence_steps: int = 1
    topology_min_persistence_fs: float | None = None
    reactive_atom_indices: list[int] | None = None
    md_log_debug: bool = False

    @staticmethod
    def _public_config(obj) -> dict:
        config = {"class": obj.__class__.__name__}
        if is_dataclass(obj):
            items = ((field.name, getattr(obj, field.name)) for field in fields(obj))
        else:
            items = vars(obj).items()
        for key, value in items:
            if key.startswith("_") or key in {"references", "reference_steps", "rng", "velocities_A_fs"}:
                continue
            if isinstance(value, (str, int, float, bool, type(None))):
                config[key] = value
            elif isinstance(value, Path):
                config[key] = str(value)
            elif isinstance(value, (list, tuple)) and all(isinstance(x, (str, int, float, bool, type(None))) for x in value):
                config[key] = list(value)
        return config

    def run(self, steps: int) -> dict:
        reporter = Reporter(self.output_dir)
        detector = EventDetector(
            min_persistence_steps=self.topology_min_persistence_steps,
            atom_indices=self.reactive_atom_indices,
        )
        self.reference_manager.initialize(self.atoms)
        reporter.write_manifest(
            {
                "driver": {
                    "steps": int(steps),
                    "trajectory_interval": self.trajectory_interval,
                    "log_interval": self.log_interval,
                    "topology_min_persistence_steps": self.topology_min_persistence_steps,
                    "topology_min_persistence_fs": self.topology_min_persistence_fs,
                    "md_log_debug": self.md_log_debug,
                },
                "integrator": {
                    "type": self.integrator.__class__.__name__,
                    "timestep_fs": self.integrator.timestep_fs,
                    "temperature_K": self.integrator.temperature_K,
                    "friction_ps_inv": self.integrator.friction_ps_inv,
                    "seed": self.integrator.seed,
                    "frozen_atom_indices": getattr(self.integrator, "frozen_atom_indices", None),
                },
                "potential": {"adapter": self.potential.__class__.__name__},
                "calculator": {
                    "class": self.atoms.calc.__class__.__name__ if self.atoms.calc is not None else None,
                    "repr": repr(self.atoms.calc) if self.atoms.calc is not None else None,
                    "backend": getattr(self.atoms.calc, "nanoreactor_backend", None),
                },
                "biases": [self._public_config(bias) for bias in self.biases],
                "reference_manager": {
                    "criteria": self._public_config(self.reference_manager.criteria),
                    "bias_class": self.reference_manager.bias.__class__.__name__,
                },
                "products": {"enabled": True, "dedup_key": "fixed-index bond graph signature"},
                "reactive_region": {"atom_indices": self.reactive_atom_indices},
                "safety_monitor": {
                    "enabled": True,
                    "thresholds": self._public_config((self.safety_monitor or SafetyMonitor(self.output_dir)).thresholds),
                },
                "natoms": len(self.atoms),
                "symbols": self.atoms.get_chemical_symbols(),
                "pbc": [bool(x) for x in self.atoms.pbc],
            }
        )

        state = ReactorState.initial()
        final_energy = float("nan")
        try:
            products = ProductExtractor(self.output_dir, atom_indices=self.reactive_atom_indices)
            safety_monitor = self.safety_monitor or SafetyMonitor(self.output_dir)
            products.observe(self.atoms, step=0, time_fs=0.0, energy_phys_eV=None)
            reporter.write_md_log_line(
                "step=0 time_fs=0 gaussian_added=true gaussian_source=initial "
                f"n_refs={self.reference_manager.bias.n_refs} "
                "dt_since_last_gaussian_fs=0 steps_since_last_gaussian=0 rmsd_damping_factor=0 "
                "wall_energy_eV=0 rmsd_bias_energy_eV=0 undamped_rmsd_bias_energy_eV=0 bias_total_eV=0"
            )
            for step in range(1, steps + 1):
                state.step = step
                state.time_fs = step * self.integrator.timestep_fs
                potential = self.potential.compute(self.atoms)
                total_energy = potential.energy_eV
                total_forces = np.array(potential.forces_eV_A, dtype=float, copy=True)
                components = {"energy_phys_eV": potential.energy_eV}
                components.update(
                    {k: float(v) for k, v in potential.metadata.items() if isinstance(v, (int, float))}
                )
                wall_energy = 0.0
                bias_total_energy = 0.0
                for bias in self.biases:
                    result = bias.energy_forces(self.atoms, state)
                    total_energy += result.energy_eV
                    bias_total_energy += result.energy_eV
                    total_forces += result.forces_eV_A
                    components.update(result.components)
                    if "wall_energy_eV" in result.components:
                        wall_energy += float(result.components["wall_energy_eV"])
                final_energy = float(total_energy)
                temperature = self.integrator.step(self.atoms, total_forces)
                state.temperature_K = temperature
                components["energy_total_eV"] = final_energy
                components["temperature_K"] = temperature
                safety = safety_monitor.observe(
                    atoms=self.atoms,
                    step=step,
                    time_fs=state.time_fs,
                    forces_eV_A=total_forces,
                    temperature_K=temperature,
                    wall_energy_eV=wall_energy,
                    energy_total_eV=final_energy,
                    uncertainty_metrics=potential.metadata,
                )
                components["max_force_eV_A"] = safety.max_force_eV_A
                components["min_pair_distance_A"] = safety.min_pair_distance_A
                components["safety_flagged"] = 1 if safety.status == "flagged" else 0
                topology_changed = detector.update(self.atoms, step, state.time_fs, components)
                if topology_changed:
                    products.observe(
                        self.atoms,
                        step=step,
                        time_fs=state.time_fs,
                        energy_phys_eV=potential.energy_eV,
                    )
                last_ref_time = self.reference_manager.last_dump_time_fs
                gaussian_added = self.reference_manager.maybe_update(
                    self.atoms,
                    state,
                    wall_energy_eV=wall_energy,
                    topology_changed=topology_changed,
                )
                if gaussian_added:
                    if topology_changed and self.reference_manager.criteria.force_topology_changes:
                        gaussian_source = "topology_forced"
                    else:
                        gaussian_source = "routine"
                    dt_since_last_gaussian = (
                        state.time_fs - last_ref_time if last_ref_time is not None else float("nan")
                    )
                else:
                    gaussian_source = "none"
                    dt_since_last_gaussian = (
                        state.time_fs - self.reference_manager.last_dump_time_fs
                        if self.reference_manager.last_dump_time_fs is not None
                        else float("nan")
                    )
                if step % self.log_interval == 0 or step == 1 or step == steps:
                    row = {"step": step, "time_fs": state.time_fs}
                    row.update({k: v for k, v in components.items() if isinstance(v, (int, float))})
                    row["n_refs"] = self.reference_manager.bias.n_refs
                    reporter.write_bias_row(row)
                if self.md_log_debug or gaussian_added or step % self.log_interval == 0 or step == 1 or step == steps:
                    reporter.write_md_log_line(
                        f"step={step} time_fs={state.time_fs:.12g} "
                        f"gaussian_added={str(bool(gaussian_added)).lower()} "
                        f"gaussian_source={gaussian_source} "
                        f"dt_since_last_gaussian_fs={dt_since_last_gaussian:.12g} "
                        f"n_refs={self.reference_manager.bias.n_refs} "
                        f"min_rmsd_A={float(components.get('min_rmsd_A', float('nan'))):.12g} "
                        f"steps_since_last_gaussian={int(components.get('steps_since_last_gaussian', -1))} "
                        f"rmsd_damping_factor={float(components.get('rmsd_damping_factor', 1.0)):.12g} "
                        f"matched_topology_refs={int(components.get('matched_topology_refs', 0))} "
                        f"total_refs={int(components.get('total_refs', self.reference_manager.bias.n_refs))} "
                        f"fragment_count={int(components.get('fragment_count', 0))} "
                        f"wall_energy_eV={wall_energy:.12g} "
                        f"rmsd_bias_energy_eV={float(components.get('rmsd_bias_energy_eV', 0.0)):.12g} "
                        f"undamped_rmsd_bias_energy_eV={float(components.get('undamped_rmsd_bias_energy_eV', 0.0)):.12g} "
                        f"bias_total_eV={bias_total_energy:.12g} "
                        f"temperature_K={temperature:.12g} "
                        f"safety_flagged={components['safety_flagged']}"
                    )
                if step % self.trajectory_interval == 0 or step == steps:
                    reporter.append_traj(self.atoms)

            reporter.write_refs(self.atoms, self.reference_manager.bias.references)
            reporter.write_events(detector.events)
            detector.write_validation_outputs(self.output_dir)
            products.write_outputs()
            safety_monitor.write_outputs()
            reporter.write_final(self.atoms)
        finally:
            reporter.close()

        summary = {
            "steps": int(steps),
            "n_refs": self.reference_manager.bias.n_refs,
            "final_total_energy_eV": final_energy,
            "reference_stats": dict(self.reference_manager.stats),
            "n_events": len(detector.events),
            "n_products": len(products.records),
            "safety": safety_monitor.summary(),
        }
        reporter.write_run_summary(summary)
        return summary
