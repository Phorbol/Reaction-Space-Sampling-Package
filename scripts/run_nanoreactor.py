#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ase.io import read

from nanoreactor.recipes import NanoReactorConfig, build_nanoreactor, make_mace_calculator


def parse_indices(value: str | None) -> list[int] | None:
    if value is None or value == "":
        return None
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_args():
    parser = argparse.ArgumentParser(description="Run an ASE-backed CREST-like NanoReactor.")
    parser.add_argument("input", help="Input structure readable by ASE")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--backend", choices=["existing", "mace"], default="mace")
    parser.add_argument("--mace-model", default="/root/.cache/mace/mace-omat-0-small.model")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--enable-cueq", action="store_true")
    parser.add_argument("--mace-head", help="Optional MACE multi-head model head, e.g. omol")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--timestep-fs", type=float, default=0.5)
    parser.add_argument("--temperature-K", type=float, default=800.0)
    parser.add_argument("--friction-ps-inv", type=float, default=10.0)
    parser.add_argument("--wall-radius-A", type=float)
    parser.add_argument("--density-g-cm3", type=float, default=3.0)
    parser.add_argument("--wall-center", choices=["origin", "com"], default="origin")
    parser.add_argument("--wall-temperature-K", type=float, default=3000.0)
    parser.add_argument("--wall-beta-A-inv", type=float, default=6.0)
    parser.add_argument("--cv-mode", choices=["auto", "rmsd", "graph", "rmsd+graph"], default="auto")
    parser.add_argument("--rmsd-mode", choices=["fragment-topology", "global-topology", "global"])
    parser.add_argument("--rmsd-kpush-eV", type=float, default=1.0)
    parser.add_argument(
        "--rmsd-kpush-Eh-per-atom",
        type=float,
        help="CREST-like per-RMSD-atom Gaussian height in Hartree; converted to eV as value * N_RMSD * Hartree",
    )
    parser.add_argument("--rmsd-alpha-A-inv2", type=float, default=3.571)
    parser.add_argument(
        "--rmsd-damping-kappa",
        type=float,
        default=0.03,
        help="Smoothly ramps each newly deposited RMSD Gaussian as tanh(0.5 * kappa * age_steps); set <=0 to disable",
    )
    parser.add_argument("--no-rmsd-topology-aware", action="store_true", help="Allow RMSD bias to compare references across different fragment partitions")
    parser.add_argument("--no-rmsd-fragment-internal", action="store_true", help="Use whole selected-system RMSD instead of fragment-internal RMSD")
    parser.add_argument("--rmsd-max-refs", type=int, default=30)
    parser.add_argument("--spectral-cv-kpush-eV", type=float, default=0.0)
    parser.add_argument(
        "--spectral-cv-kpush-Eh-per-atom",
        type=float,
        help="NanoReactor-style Graph CV Gaussian height in Hartree per selected atom; converted to eV as value * N_selected * Hartree",
    )
    parser.add_argument("--spectral-cv-alpha", type=float, default=3.0)
    parser.add_argument("--spectral-cv-k-eigenvalues", type=int, default=3)
    parser.add_argument("--spectral-cv-max-refs", type=int, default=30)
    parser.add_argument("--spectral-cv-damping-kappa", type=float, default=0.03)
    parser.add_argument("--spectral-cv-sigma-scale-default", type=float, default=1.15)
    parser.add_argument("--spectral-cv-sigma-scale-hydrogen", type=float)
    parser.add_argument("--spectral-cv-sigma-scale-metal", type=float, default=1.35)
    parser.add_argument("--spectral-cv-sigma-mode", choices=["covalent", "paper-organic"], default="covalent")
    parser.add_argument("--spectral-cv-switch-n", type=int)
    parser.add_argument("--spectral-cv-switch-m", type=int, default=6)
    parser.add_argument("--spectral-cv-reference-dump-interval-fs", type=float)
    parser.add_argument("--spectral-cv-reference-min-distance", type=float, default=0.0)
    parser.add_argument("--reactive-atom-indices", help="Comma-separated 0-based atom indices for wall/topology/products/RMSD defaults")
    parser.add_argument("--wall-atom-indices", help="Comma-separated 0-based atom indices for wall only")
    parser.add_argument("--rmsd-atom-indices", help="Comma-separated 0-based atom indices for RMSD bias only")
    parser.add_argument("--frozen-atom-indices", help="Comma-separated 0-based atom indices held fixed during MD")
    parser.add_argument("--use-pbc-for-rmsd", action="store_true")
    parser.add_argument("--reference-dump-interval-fs", type=float, default=500.0)
    parser.add_argument("--reference-rmsd-min-A", type=float, default=0.3)
    parser.add_argument("--no-reference-force-topology-changes", action="store_true")
    parser.add_argument("--min-pair-distance-A", type=float, default=0.3)
    parser.add_argument("--trajectory-interval", type=int, default=10)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--md-log-debug", action="store_true", help="Write md.log every step instead of only at log interval and Gaussian additions")
    parser.add_argument("--topology-min-persistence-fs", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--monitor-max-force-eV-A", type=float, default=50.0)
    parser.add_argument("--monitor-min-pair-distance-A", type=float, default=0.35)
    parser.add_argument("--monitor-max-temperature-K", type=float, default=10000.0)
    parser.add_argument("--monitor-max-wall-energy-eV", type=float, default=20.0)
    parser.add_argument("--monitor-max-energy-disagreement-eV", type=float, default=float("inf"))
    parser.add_argument("--monitor-max-force-disagreement-eV-A", type=float, default=float("inf"))
    return parser.parse_args()


def main():
    args = parse_args()
    atoms = read(args.input)
    if args.backend == "mace":
        atoms.calc = make_mace_calculator(
            args.mace_model,
            device=args.device,
            default_dtype=args.dtype,
            enable_cueq=args.enable_cueq,
            head=args.mace_head,
        )
    elif atoms.calc is None:
        raise SystemExit("--backend existing requires atoms.calc to be set by the caller; use --backend mace for CLI runs")

    config = NanoReactorConfig(
        output_dir=Path(args.output_dir),
        steps=args.steps,
        timestep_fs=args.timestep_fs,
        temperature_K=args.temperature_K,
        friction_ps_inv=args.friction_ps_inv,
        wall_radius_A=args.wall_radius_A,
        density_g_cm3=args.density_g_cm3,
        wall_center=args.wall_center,
        wall_temperature_K=args.wall_temperature_K,
        wall_beta_A_inv=args.wall_beta_A_inv,
        cv_mode=args.cv_mode,
        rmsd_mode=args.rmsd_mode,
        rmsd_kpush_eV=args.rmsd_kpush_eV,
        rmsd_kpush_Eh_per_atom=args.rmsd_kpush_Eh_per_atom,
        rmsd_alpha_A_inv2=args.rmsd_alpha_A_inv2,
        rmsd_damping_kappa=args.rmsd_damping_kappa,
        rmsd_topology_aware=not args.no_rmsd_topology_aware,
        rmsd_fragment_internal=not args.no_rmsd_fragment_internal,
        rmsd_max_refs=args.rmsd_max_refs,
        spectral_cv_kpush_eV=args.spectral_cv_kpush_eV,
        spectral_cv_kpush_Eh_per_atom=args.spectral_cv_kpush_Eh_per_atom,
        spectral_cv_alpha=args.spectral_cv_alpha,
        spectral_cv_k_eigenvalues=args.spectral_cv_k_eigenvalues,
        spectral_cv_max_refs=args.spectral_cv_max_refs,
        spectral_cv_damping_kappa=args.spectral_cv_damping_kappa,
        spectral_cv_sigma_scale_default=args.spectral_cv_sigma_scale_default,
        spectral_cv_sigma_scale_hydrogen=args.spectral_cv_sigma_scale_hydrogen,
        spectral_cv_sigma_scale_metal=args.spectral_cv_sigma_scale_metal,
        spectral_cv_sigma_mode=args.spectral_cv_sigma_mode,
        spectral_cv_switch_n=args.spectral_cv_switch_n,
        spectral_cv_switch_m=args.spectral_cv_switch_m,
        spectral_cv_reference_dump_interval_fs=args.spectral_cv_reference_dump_interval_fs,
        spectral_cv_reference_min_distance=args.spectral_cv_reference_min_distance,
        reactive_atom_indices=parse_indices(args.reactive_atom_indices),
        wall_atom_indices=parse_indices(args.wall_atom_indices),
        rmsd_atom_indices=parse_indices(args.rmsd_atom_indices),
        frozen_atom_indices=parse_indices(args.frozen_atom_indices),
        use_pbc_for_rmsd=args.use_pbc_for_rmsd,
        reference_dump_interval_fs=args.reference_dump_interval_fs,
        reference_rmsd_min_A=args.reference_rmsd_min_A,
        reference_force_topology_changes=not args.no_reference_force_topology_changes,
        min_pair_distance_A=args.min_pair_distance_A,
        trajectory_interval=args.trajectory_interval,
        log_interval=args.log_interval,
        md_log_debug=args.md_log_debug,
        topology_min_persistence_fs=args.topology_min_persistence_fs,
        seed=args.seed,
        monitor_max_force_eV_A=args.monitor_max_force_eV_A,
        monitor_min_pair_distance_A=args.monitor_min_pair_distance_A,
        monitor_max_temperature_K=args.monitor_max_temperature_K,
        monitor_max_wall_energy_eV=args.monitor_max_wall_energy_eV,
        monitor_max_energy_disagreement_eV=args.monitor_max_energy_disagreement_eV,
        monitor_max_force_disagreement_eV_A=args.monitor_max_force_disagreement_eV_A,
    )
    driver = build_nanoreactor(atoms, config)
    summary = driver.run(config.steps)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
