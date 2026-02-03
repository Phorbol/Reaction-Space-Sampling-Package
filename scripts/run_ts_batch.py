import os
import sys
import argparse
from ase.io import read
from reaction_space import (
    ReactionSpacePipeline,
    Constraints,
    BondFormatter,
    ReactionSpaceConfig,
    DescriptorProvider,
    ReactiveTSBatchRunner,
    TSConfig,
)
from reaction_space.vib import VibrationsAnalyzer
from ase.constraints import FixAtoms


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

def main():
    parser = argparse.ArgumentParser()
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
    parser.add_argument("--ts_steps", type=int, default=500)
    parser.add_argument("--ts_fmax", type=float, default=0.05)
    parser.add_argument("--traj_prefix", type=str, default="ccqn")
    parser.add_argument("--freq", type=int, default=0)
    parser.add_argument("--irc-type", type=str, default="fake", choices=["fake", "true"])
    parser.add_argument("--fix_symbols", type=str, default="")
    parser.add_argument("--plot_profile", type=int, default=0)
    parser.add_argument("--plot_irc", type=int, default=0)
    parser.add_argument("--mol_indices", type=str, default="")
    parser.add_argument("--surface_indices", type=str, default="")
    args = parser.parse_args()

    if os.path.exists(args.work_dir):
        os.chdir(args.work_dir)
        print(f"Working Directory: {os.getcwd()}")
    else:
        print(f"Warning: Directory {args.work_dir} not found. Running in current dir.")

    try:
        atoms = read(args.structure)
    except FileNotFoundError:
        print(f"Error: {args.structure} not found")
        sys.exit(1)

    if not args.mace_model:
        print("No MACE model provided")
        sys.exit(1)

    cache_path = args.cache_npy if args.cache_npy else None
    provider = DescriptorProvider(model_path=args.mace_model, device=args.device, cache_path=cache_path)
    descriptors = provider.get(atoms)

    if args.mol_indices or args.surface_indices:
        molecule_indices = parse_indices(args.mol_indices)
        active_surface_indices = parse_indices(args.surface_indices)
    else:
        molecule_indices, active_surface_indices = infer_indices(atoms)
    cfg = ReactionSpaceConfig(
        cutoff=args.cutoff,
        combination_max=args.combination_max,
        min_cluster_size=args.min_cluster_size,
        min_samples=args.min_samples,
        pca_components=args.pca_components,
        l2_threshold=args.l2_threshold,
    )
    pipe = ReactionSpacePipeline(
        atoms=atoms,
        molecule_indices=molecule_indices,
        active_surface_indices=active_surface_indices,
        constraints=Constraints(rigid_groups=[]),
        aggregation="sum",
        config=cfg,
    )
    all_combinations = pipe.generate_combinations()
    reps, labels, Xr = pipe.cluster_hdbscan(all_combinations, descriptors)
    if len(reps) > args.max_modes:
        reps = reps[: args.max_modes]
    ts_cfg = TSConfig(fmax=args.ts_fmax, steps=args.ts_steps, trajectory_prefix=args.traj_prefix)
    runner = ReactiveTSBatchRunner(atoms=atoms, optimizer_cls=None, ts_config=ts_cfg)
    results = runner.run(reps)
    # Frequency and IRC (optional)
    shared = {}
    try:
        from shared import TSDescentOptimizer, get_vib_mode, plot_descent_profile, get_clean_irc_path, plot_irc
        shared = {
            "TSDescentOptimizer": TSDescentOptimizer,
            "get_vib_mode": get_vib_mode,
            "plot_descent_profile": plot_descent_profile,
            "get_clean_irc_path": get_clean_irc_path,
            "plot_irc": plot_irc,
        }
    except Exception:
        pass

    constraint = None
    if args.freq == 1 and args.fix_symbols:
        syms = [s.strip() for s in args.fix_symbols.split(",") if s.strip()]
        indices_fix = [a.index for a in atoms if a.symbol in syms]
        constraint = FixAtoms(indices_fix) if indices_fix else None

    vib = VibrationsAnalyzer()
    for r in results:
        if r["success"]:
            mode = None
            if args.freq == 1:
                atoms.calc = atoms.calc  # ensure calculator remains
                if "get_vib_mode" in shared:
                    mode = shared["get_vib_mode"](atoms, calculator=atoms.calc, constraint=constraint, name="vib", cutoff_cm=50.0, output_all_imag_modes=True)
                else:
                    mode = vib.find_mode(atoms, calculator=atoms.calc, constraint=constraint, name="vib", cutoff_cm=50.0)
            irc_len = 0
            if mode is not None:
                if args.irc_type == "fake":
                    if "TSDescentOptimizer" in shared:
                        opt = shared["TSDescentOptimizer"](atoms, mode, delta=0.1, log_prefix="irc")
                        path = opt.run(fmax=args.ts_fmax, steps=args.ts_steps)
                        irc_len = len(path) if path else 0
                        if args.plot_profile == 1 and "plot_descent_profile" in shared and path:
                            shared["plot_descent_profile"](path, title="Approximate IRC Profile", save_path="profile.png")
                    else:
                        irc_len = 0
                else:
                    if "get_clean_irc_path" in shared:
                        path = shared["get_clean_irc_path"](atoms, irc_log_prefix="my_irc_run", fmax=args.ts_fmax, steps=args.ts_steps, dx=0.1, eta=1e-4)
                        irc_len = len(path) if path else 0
                        if args.plot_irc == 1 and "plot_irc" in shared and path:
                            shared["plot_irc"](path, title="My Reaction Profile")
            print(f"[OK] bonds={r['bonds']} -> {r['trajectory']} vib={'1' if mode is not None else '0'} irc_len={irc_len}")
        else:
            print(f"[FAIL] bonds={r['bonds']} -> {r['error']}")


if __name__ == "__main__":
    main()
