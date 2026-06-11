#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ase.io import read

from nanoreactor.campaign import run_replicas, run_workflow_replicas
from nanoreactor.recipes import NanoReactorConfig, make_mace_calculator


def parse_indices(value: str | None) -> list[int] | None:
    if value is None or value == "":
        return None
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_args():
    parser = argparse.ArgumentParser(description="Run a multi-replica NanoReactor campaign.")
    parser.add_argument("input", help="Input structure readable by ASE")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--replicas", type=int, default=4)
    parser.add_argument("--backend", choices=["mace"], default="mace")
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
    parser.add_argument("--seed-start", type=int, default=1)
    parser.add_argument("--monitor-max-force-eV-A", type=float, default=50.0)
    parser.add_argument("--monitor-min-pair-distance-A", type=float, default=0.35)
    parser.add_argument("--monitor-max-temperature-K", type=float, default=10000.0)
    parser.add_argument("--monitor-max-wall-energy-eV", type=float, default=20.0)
    parser.add_argument("--monitor-max-energy-disagreement-eV", type=float, default=float("inf"))
    parser.add_argument("--monitor-max-force-disagreement-eV-A", type=float, default=float("inf"))
    parser.add_argument("--with-validation", action="store_true", help="Run endpoint/NEB/TS/IRC validation for each replica")
    parser.add_argument("--endpoint-fmax", type=float, default=0.05)
    parser.add_argument("--endpoint-max-steps", type=int, default=100)
    parser.add_argument("--neb-n-images", type=int, default=7)
    parser.add_argument("--neb-fmax", type=float, default=0.1)
    parser.add_argument("--neb-max-steps", type=int, default=0)
    parser.add_argument("--neb-climb", action="store_true")
    parser.add_argument("--ts-displacement-A", type=float, default=0.01)
    parser.add_argument("--ts-fmax", type=float, default=0.05)
    parser.add_argument("--ts-max-steps", type=int, default=200)
    parser.add_argument("--irc-displacement-A", type=float, default=0.05)
    parser.add_argument("--irc-endpoint-match-tolerance-A", type=float, default=0.5)
    parser.add_argument("--irc-fmax", type=float, default=0.05)
    parser.add_argument("--irc-max-steps", type=int, default=200)
    parser.add_argument("--audit-max-candidate-fmax-eV-A", type=float, default=5.0)
    parser.add_argument(
        "--validation-topology-atom-indices",
        help="Comma-separated 0-based atom indices for relaxed topology checks; defaults to --reactive-atom-indices",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_path = Path(args.input)

    def atoms_factory():
        return read(input_path)

    if args.backend == "mace":
        def calc_factory():
            return make_mace_calculator(
                args.mace_model,
                device=args.device,
                default_dtype=args.dtype,
                enable_cueq=args.enable_cueq,
                head=args.mace_head,
            )
    else:
        raise SystemExit(f"Unsupported backend: {args.backend}")

    base_config = NanoReactorConfig(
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
        rmsd_kpush_eV=args.rmsd_kpush_eV,
        rmsd_kpush_Eh_per_atom=args.rmsd_kpush_Eh_per_atom,
        rmsd_alpha_A_inv2=args.rmsd_alpha_A_inv2,
        rmsd_damping_kappa=args.rmsd_damping_kappa,
        rmsd_topology_aware=not args.no_rmsd_topology_aware,
        rmsd_fragment_internal=not args.no_rmsd_fragment_internal,
        rmsd_max_refs=args.rmsd_max_refs,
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
        seed=args.seed_start,
        monitor_max_force_eV_A=args.monitor_max_force_eV_A,
        monitor_min_pair_distance_A=args.monitor_min_pair_distance_A,
        monitor_max_temperature_K=args.monitor_max_temperature_K,
        monitor_max_wall_energy_eV=args.monitor_max_wall_energy_eV,
        monitor_max_energy_disagreement_eV=args.monitor_max_energy_disagreement_eV,
        monitor_max_force_disagreement_eV_A=args.monitor_max_force_disagreement_eV_A,
    )
    if args.with_validation:
        validation_kwargs = {
            "endpoint_fmax": args.endpoint_fmax,
            "endpoint_max_steps": args.endpoint_max_steps,
            "neb_n_images": args.neb_n_images,
            "neb_fmax": args.neb_fmax,
            "neb_max_steps": args.neb_max_steps,
            "neb_climb": args.neb_climb,
            "ts_displacement_A": args.ts_displacement_A,
            "ts_fmax": args.ts_fmax,
            "ts_max_steps": args.ts_max_steps,
            "irc_displacement_A": args.irc_displacement_A,
            "irc_endpoint_match_tolerance_A": args.irc_endpoint_match_tolerance_A,
            "irc_fmax": args.irc_fmax,
            "irc_max_steps": args.irc_max_steps,
            "audit_max_candidate_fmax_eV_A": args.audit_max_candidate_fmax_eV_A,
            "topology_atom_indices": parse_indices(args.validation_topology_atom_indices),
        }
        summary = run_workflow_replicas(
            atoms_factory=atoms_factory,
            calc_factory=calc_factory,
            base_config=base_config,
            output_dir=Path(args.output_dir),
            n_replicas=args.replicas,
            seed_start=args.seed_start,
            validation_kwargs=validation_kwargs,
        )
    else:
        summary = run_replicas(
            atoms_factory=atoms_factory,
            calc_factory=calc_factory,
            base_config=base_config,
            output_dir=Path(args.output_dir),
            n_replicas=args.replicas,
            seed_start=args.seed_start,
        )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
