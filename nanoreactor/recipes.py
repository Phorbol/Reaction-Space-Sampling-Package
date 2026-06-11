from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.units import Hartree, _amu, _Nav

from nanoreactor.biases import LogFermiSphereWall, RMSDReferenceListBias, SpectralCVReferenceListBias
from nanoreactor.driver import NanoReactorDriver
from nanoreactor.integrators import LangevinIntegrator
from nanoreactor.monitor import SafetyMonitor, SafetyThresholds
from nanoreactor.potentials import ASEPotentialAdapter
from nanoreactor.references import LinkedReferenceCriteria, ReferenceCriteria, ReferenceManager


@dataclass(slots=True)
class NanoReactorConfig:
    output_dir: str | Path
    steps: int = 1000
    timestep_fs: float = 0.5
    temperature_K: float = 800.0
    friction_ps_inv: float = 10.0
    wall_radius_A: float | None = None
    density_g_cm3: float = 3.0
    wall_center: str = "origin"
    wall_temperature_K: float = 3000.0
    wall_beta_A_inv: float = 6.0
    cv_mode: str = "auto"
    rmsd_kpush_eV: float = 1.0
    rmsd_kpush_Eh_per_atom: float | None = None
    rmsd_mode: str | None = None
    rmsd_alpha_A_inv2: float = 3.571
    rmsd_damping_kappa: float = 0.03
    rmsd_topology_aware: bool = True
    rmsd_fragment_internal: bool = True
    rmsd_max_refs: int = 30
    spectral_cv_kpush_eV: float = 0.0
    spectral_cv_kpush_Eh_per_atom: float | None = None
    spectral_cv_alpha: float = 3.0
    spectral_cv_k_eigenvalues: int = 3
    spectral_cv_max_refs: int = 30
    spectral_cv_damping_kappa: float = 0.03
    spectral_cv_sigma_scale_default: float = 1.15
    spectral_cv_sigma_scale_hydrogen: float | None = None
    spectral_cv_sigma_scale_metal: float | None = 1.35
    spectral_cv_sigma_mode: str = "covalent"
    spectral_cv_switch_n: int | None = None
    spectral_cv_switch_m: int = 6
    spectral_cv_reference_dump_interval_fs: float | None = None
    spectral_cv_reference_min_distance: float = 0.0
    reactive_atom_indices: list[int] | None = None
    wall_atom_indices: list[int] | None = None
    rmsd_atom_indices: list[int] | None = None
    frozen_atom_indices: list[int] | None = None
    use_pbc_for_rmsd: bool = False
    reference_dump_interval_fs: float = 500.0
    reference_rmsd_min_A: float = 0.3
    reference_force_topology_changes: bool = True
    max_wall_energy_eV: float = float("inf")
    min_pair_distance_A: float = 0.3
    max_temperature_K: float = 10000.0
    trajectory_interval: int = 10
    log_interval: int = 10
    md_log_debug: bool = False
    topology_min_persistence_fs: float = 20.0
    seed: int | None = None
    monitor_max_force_eV_A: float = 50.0
    monitor_min_pair_distance_A: float = 0.35
    monitor_max_temperature_K: float = 10000.0
    monitor_max_wall_energy_eV: float = 20.0
    monitor_max_energy_disagreement_eV: float = float("inf")
    monitor_max_force_disagreement_eV_A: float = float("inf")


def radius_from_density(atoms: Atoms, density_g_cm3: float, safety_factor: float = 1.0) -> float:
    if density_g_cm3 <= 0.0:
        raise ValueError("density_g_cm3 must be positive")
    mass_g_per_mol = float(np.sum(atoms.get_masses()))
    mass_g = mass_g_per_mol / _Nav
    volume_cm3 = mass_g / density_g_cm3
    radius_cm = (3.0 * volume_cm3 / (4.0 * np.pi)) ** (1.0 / 3.0)
    return float(radius_cm * 1.0e8 * safety_factor)


def build_nanoreactor(atoms: Atoms, config: NanoReactorConfig) -> NanoReactorDriver:
    radius = config.wall_radius_A
    if radius is None:
        radius = radius_from_density(atoms, config.density_g_cm3)
    rmsd_atom_indices = config.rmsd_atom_indices if config.rmsd_atom_indices is not None else config.reactive_atom_indices
    if rmsd_atom_indices is None:
        n_rmsd_atoms = len(atoms)
    else:
        n_rmsd_atoms = len(rmsd_atom_indices)
    rmsd_kpush_eV = config.rmsd_kpush_eV
    if config.rmsd_kpush_Eh_per_atom is not None:
        rmsd_kpush_eV = float(config.rmsd_kpush_Eh_per_atom * Hartree * n_rmsd_atoms)
    topology_aware = config.rmsd_topology_aware
    fragment_internal = config.rmsd_fragment_internal
    if config.rmsd_mode is not None:
        if config.rmsd_mode == "fragment-topology":
            topology_aware = True
            fragment_internal = True
        elif config.rmsd_mode == "global-topology":
            topology_aware = True
            fragment_internal = False
        elif config.rmsd_mode == "global":
            topology_aware = False
            fragment_internal = False
        else:
            raise ValueError("rmsd_mode must be 'fragment-topology', 'global-topology', or 'global'")
    rmsd = RMSDReferenceListBias(
        kpush_eV=rmsd_kpush_eV,
        alpha_A_inv2=config.rmsd_alpha_A_inv2,
        max_refs=config.rmsd_max_refs,
        atom_indices=rmsd_atom_indices,
        use_pbc=config.use_pbc_for_rmsd,
        damping_kappa=config.rmsd_damping_kappa,
        topology_aware=topology_aware,
        fragment_internal_rmsd=fragment_internal,
    )
    linked_biases = []
    linked_criteria = []
    runtime_biases = []
    spectral_cv_kpush_eV = config.spectral_cv_kpush_eV
    if config.spectral_cv_kpush_Eh_per_atom is not None:
        spectral_cv_kpush_eV = float(config.spectral_cv_kpush_Eh_per_atom * Hartree * n_rmsd_atoms)
    if config.cv_mode == "auto":
        rmsd_runtime_enabled = True
        spectral_runtime_enabled = spectral_cv_kpush_eV > 0.0
    elif config.cv_mode == "rmsd":
        rmsd_runtime_enabled = True
        spectral_runtime_enabled = False
    elif config.cv_mode == "graph":
        rmsd_runtime_enabled = False
        spectral_runtime_enabled = True
    elif config.cv_mode == "rmsd+graph":
        rmsd_runtime_enabled = True
        spectral_runtime_enabled = True
    else:
        raise ValueError("cv_mode must be 'auto', 'rmsd', 'graph', or 'rmsd+graph'")
    if spectral_runtime_enabled:
        spectral_cv = SpectralCVReferenceListBias(
            kpush_eV=spectral_cv_kpush_eV,
            alpha=config.spectral_cv_alpha,
            k_eigenvalues=config.spectral_cv_k_eigenvalues,
            max_refs=config.spectral_cv_max_refs,
            atom_indices=rmsd_atom_indices,
            use_pbc=config.use_pbc_for_rmsd,
            damping_kappa=config.spectral_cv_damping_kappa,
            sigma_scale_default=config.spectral_cv_sigma_scale_default,
            sigma_scale_hydrogen=config.spectral_cv_sigma_scale_hydrogen,
            sigma_scale_metal=config.spectral_cv_sigma_scale_metal,
            sigma_mode=config.spectral_cv_sigma_mode,
            switch_n=config.spectral_cv_switch_n,
            switch_m=config.spectral_cv_switch_m,
        )
        linked_biases.append(spectral_cv)
        linked_criteria.append(
            LinkedReferenceCriteria(
                dump_interval_fs=(
                    config.reference_dump_interval_fs
                    if config.spectral_cv_reference_dump_interval_fs is None
                    else config.spectral_cv_reference_dump_interval_fs
                ),
                min_distance=config.spectral_cv_reference_min_distance,
                max_wall_energy_eV=config.max_wall_energy_eV,
                min_pair_distance_A=config.min_pair_distance_A,
                max_temperature_K=config.max_temperature_K,
            )
        )
        runtime_biases.append(spectral_cv)
    manager = ReferenceManager(
        bias=rmsd,
        linked_biases=linked_biases,
        linked_criteria=linked_criteria,
        criteria=ReferenceCriteria(
            dump_interval_fs=config.reference_dump_interval_fs,
            rmsd_min_A=config.reference_rmsd_min_A,
            max_wall_energy_eV=config.max_wall_energy_eV,
            min_pair_distance_A=config.min_pair_distance_A,
            max_temperature_K=config.max_temperature_K,
            force_topology_changes=config.reference_force_topology_changes,
        ),
    )
    wall = LogFermiSphereWall(
        radius_A=radius,
        temperature_K=config.wall_temperature_K,
        beta_A_inv=config.wall_beta_A_inv,
        center=config.wall_center,
        atom_indices=config.wall_atom_indices if config.wall_atom_indices is not None else config.reactive_atom_indices,
    )
    topology_min_persistence_steps = max(1, int(math.ceil(config.topology_min_persistence_fs / config.timestep_fs)))
    return NanoReactorDriver(
        atoms=atoms,
        potential=ASEPotentialAdapter(),
        biases=[wall, *([rmsd] if rmsd_runtime_enabled else []), *runtime_biases],
        integrator=LangevinIntegrator(
            timestep_fs=config.timestep_fs,
            temperature_K=config.temperature_K,
            friction_ps_inv=config.friction_ps_inv,
            seed=config.seed,
            frozen_atom_indices=config.frozen_atom_indices,
        ),
        reference_manager=manager,
        output_dir=config.output_dir,
        trajectory_interval=config.trajectory_interval,
        log_interval=config.log_interval,
        md_log_debug=config.md_log_debug,
        topology_min_persistence_steps=topology_min_persistence_steps,
        topology_min_persistence_fs=config.topology_min_persistence_fs,
        reactive_atom_indices=config.reactive_atom_indices,
        safety_monitor=SafetyMonitor(
            output_dir=config.output_dir,
            thresholds=SafetyThresholds(
                max_force_eV_A=config.monitor_max_force_eV_A,
                min_pair_distance_A=config.monitor_min_pair_distance_A,
                max_temperature_K=config.monitor_max_temperature_K,
                max_wall_energy_eV=config.monitor_max_wall_energy_eV,
                max_energy_disagreement_eV=config.monitor_max_energy_disagreement_eV,
                max_force_disagreement_eV_A=config.monitor_max_force_disagreement_eV_A,
            ),
        ),
    )


def make_mace_calculator(
    model_path: str | Path,
    device: str = "cuda",
    default_dtype: str = "float32",
    enable_cueq: bool = False,
    head: str | None = None,
    **kwargs,
):
    from mace.calculators import MACECalculator

    if head is not None:
        kwargs["head"] = head
    calc = MACECalculator(
        model_paths=str(model_path),
        device=device,
        default_dtype=default_dtype,
        enable_cueq=enable_cueq,
        **kwargs,
    )
    calc.nanoreactor_backend = {
        "backend": "mace",
        "model_path": str(model_path),
        "device": device,
        "dtype": default_dtype,
        "enable_cueq": bool(enable_cueq),
    }
    if head is not None:
        calc.nanoreactor_backend["head"] = head
    return calc
