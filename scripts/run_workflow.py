import os
import sys
import argparse
import json
from ase.io import read
from ase.constraints import FixAtoms
from reaction_space import (
    ReactionSpacePipeline,
    Constraints,
    BondFormatter,
    ReactionSpaceConfig,
    DescriptorProvider,
    ReactionTSWorkflow,
    TSConfig,
)


def infer_indices(atoms):
    molecule_indices = [atom.index for atom in atoms if atom.symbol in ["C", "H"]]
    active_surface_indices = [atom.index for atom in atoms if atom.symbol == "Pt" and atom.position[-1] > 5]
    return molecule_indices, active_surface_indices

def parse_indices(text: str):
    if not text:
        return []
    items = []
    for part in text.split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            a, b = p.split("-", 1)
            a = int(a.strip())
            b = int(b.strip())
            items.extend(list(range(a, b + 1)))
        else:
            items.append(int(p))
    return sorted(set(items))

def try_import_shared():
    try:
        from shared import TSDescentOptimizer, get_vib_mode, plot_descent_profile, get_clean_irc_path, plot_irc
        return {
            "TSDescentOptimizer": TSDescentOptimizer,
            "get_vib_mode": get_vib_mode,
            "plot_descent_profile": plot_descent_profile,
            "get_clean_irc_path": get_clean_irc_path,
            "plot_irc": plot_irc,
        }
    except Exception:
        return {}


def main():
    parser = argparse.ArgumentParser(description="Full workflow: Identification -> TS -> Frequency -> IRC")
    parser.add_argument("--work_dir", type=str, default=".")
    parser.add_argument("--structure", type=str, required=True)
    parser.add_argument("--mace_model", type=str, default="")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--cache_npy", type=str, default="")
    parser.add_argument("--cutoff", type=float, default=5.0)
    parser.add_argument("--combination_max", type=int, default=2)
    parser.add_argument("--min_cluster_size", type=int, default=2)
    parser.add_argument("--min_samples", type=int, default=1)
    parser.add_argument("--pca_components", type=int, default=25)
    parser.add_argument("--l2_threshold", type=float, default=0.3)
    parser.add_argument("--max_modes", type=int, default=20)
    parser.add_argument("--freq", type=int, default=1)
    parser.add_argument("--irc-type", type=str, default="fake", choices=["fake", "true"])
    parser.add_argument("--fix_symbols", type=str, default="")
    parser.add_argument("--ts_steps", type=int, default=500)
    parser.add_argument("--ts_fmax", type=float, default=0.05)
    parser.add_argument("--traj_prefix", type=str, default="ccqn")
    parser.add_argument("--plot_profile", type=int, default=0)
    parser.add_argument("--plot_irc", type=int, default=0)
    parser.add_argument("--use_l2_dedup", type=int, default=0)
    parser.add_argument("--save_json", type=str, default="reaction_modes.json")
    parser.add_argument("--modes_json", type=str, default="")
    parser.add_argument("--mol_indices", type=str, default="")
    parser.add_argument("--surface_indices", type=str, default="")
    args = parser.parse_args()

    shared = try_import_shared()

    if os.path.exists(args.work_dir):
        os.chdir(args.work_dir)
        print(f"Working Directory: {os.getcwd()}")
    else:
        print(f"Warning: Directory {args.work_dir} not found. Running in current dir.")

    atoms = read(args.structure)
    if not args.mace_model:
        print("No MACE model provided")
        sys.exit(1)

    cache_path = args.cache_npy if args.cache_npy else None
    provider = DescriptorProvider(model_path=args.mace_model, device=args.device, cache_path=cache_path)
    if args.mol_indices or args.surface_indices:
        indices_mol = parse_indices(args.mol_indices)
        indices_surf = parse_indices(args.surface_indices)
    else:
        indices_mol, indices_surf = infer_indices(atoms)

    cfg = ReactionSpaceConfig(
        cutoff=args.cutoff,
        combination_max=args.combination_max,
        min_cluster_size=args.min_cluster_size,
        min_samples=args.min_samples,
        pca_components=args.pca_components,
        l2_threshold=args.l2_threshold,
    )
    ts_cfg = TSConfig(fmax=args.ts_fmax, steps=args.ts_steps, trajectory_prefix=args.traj_prefix)

    vib_provider = None
    if args.freq == 1 and "get_vib_mode" in shared:
        def vib_provider(a, calculator, constraint, name, cutoff_cm):
            return shared["get_vib_mode"](a, calculator=calculator, constraint=constraint, name=name, cutoff_cm=cutoff_cm, output_all_imag_modes=True)

    true_irc_provider = None
    if args.irc_type == "true" and "get_clean_irc_path" in shared:
        def true_irc_provider(ts_structure, irc_log_prefix, fmax, steps, dx, eta):
            return shared["get_clean_irc_path"](ts_structure, irc_log_prefix=irc_log_prefix, fmax=fmax, steps=steps, dx=dx, eta=eta)

    descent_cls = shared.get("TSDescentOptimizer", None) if args.irc_type == "fake" else None
    wf = ReactionTSWorkflow(
        atoms=atoms,
        descriptor_provider=provider,
        space_config=cfg,
        ts_config=ts_cfg,
        descent_optimizer_cls=descent_cls,
        vib_mode_provider=vib_provider,
        true_irc_provider=true_irc_provider,
    )

    # Identification and optional L2 dedup + HDBSCAN, JSON save, or load from modes_json
    descriptors = provider.get(atoms)
    pipe = ReactionSpacePipeline(
        atoms=atoms,
        molecule_indices=indices_mol,
        active_surface_indices=indices_surf,
        constraints=Constraints(rigid_groups=[]),
        aggregation="sum",
        config=cfg,
    )
    all_combinations = []
    candidate_combos = []
    l2_representatives = []
    hdb_reps = []
    labels = []
    Xr = []
    if args.modes_json:
        try:
            with open(args.modes_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            def parse_combos(raw):
                return [ [(int(p[0]), int(p[1])) for p in combo] for combo in raw ]
            all_combinations = parse_combos(data.get("all_combinations", []))
            candidate_combos = parse_combos(data.get("candidate_combinations", []))
            l2_representatives = parse_combos(data.get("l2_representatives", []))
            hdb_reps = parse_combos(data.get("hdbscan_representatives", []))
            labels = data.get("labels", [])
            if not candidate_combos:
                candidate_combos = all_combinations
            if not hdb_reps:
                hdb_reps, labels, Xr = pipe.cluster_hdbscan(candidate_combos, descriptors)
            print(f"Loaded modes from {args.modes_json}")
        except Exception as e:
            print(f"Failed to load modes_json '{args.modes_json}': {e}. Falling back to identification.")
    if not all_combinations:
        all_combinations = pipe.generate_combinations()
        candidate_combos = all_combinations
        if args.use_l2_dedup == 1:
            combo_classes, l2_representatives = pipe.classify_equivalence(all_combinations, descriptors, l2_threshold=cfg.l2_threshold)
            candidate_combos = l2_representatives if l2_representatives else all_combinations
        hdb_reps, labels, Xr = pipe.cluster_hdbscan(candidate_combos, descriptors)

    def serialize_combos(combos):
        return [[[i, j] for (i, j) in combo] for combo in combos]

    save_payload = {
        "all_combinations": serialize_combos(all_combinations),
        "candidate_combinations": serialize_combos(candidate_combos),
        "l2_representatives": serialize_combos(l2_representatives),
        "hdbscan_representatives": serialize_combos(hdb_reps),
        "labels": list(map(int, labels)),
        "config": {
            "cutoff": cfg.cutoff,
            "combination_max": cfg.combination_max,
            "min_cluster_size": cfg.min_cluster_size,
            "min_samples": cfg.min_samples,
            "pca_components": cfg.pca_components,
            "l2_threshold": cfg.l2_threshold,
        },
    }
    try:
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(save_payload, f, indent=2)
        print(f"Saved identification results to {args.save_json}")
    except Exception as e:
        print(f"Failed to save JSON: {e}")

    constraint = None
    if args.freq == 1 and args.fix_symbols:
        syms = [s.strip() for s in args.fix_symbols.split(",") if s.strip()]
        indices_fix = [a.index for a in atoms if a.symbol in syms]
        constraint = FixAtoms(indices_fix) if indices_fix else None

    # Use hdbscan representatives as TS run inputs
    reps_for_ts = hdb_reps[: args.max_modes] if hdb_reps else candidate_combos[: args.max_modes]
    # Temporarily run via workflow which internally recomputes reps; for consistency, we keep max_modes
    results = wf.run(molecule_indices=indices_mol, active_surface_indices=indices_surf, max_modes=args.max_modes, irc_type=args.irc_type, constraint=constraint)
    for r in results:
        label = "[OK]" if r.ts_success else "[FAIL]"
        print(f"{label} bonds={r.bonds} ts_traj={r.ts_trajectory} vib={r.vib_mode_available} irc_len={r.irc_path_len} irc_type={r.irc_type} err={r.error}")

    if args.plot_profile == 1 and "plot_descent_profile" in shared:
        print("Plotting descent profile via shared.plot_descent_profile requires the IRC path; handled in shared usage.")

    if args.plot_irc == 1 and "plot_irc" in shared:
        print("Plotting IRC via shared.plot_irc requires the IRC path; handled in shared usage.")


if __name__ == "__main__":
    main()
