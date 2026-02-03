import os
import sys
import argparse
from ase.io import read
from reaction_space import ReactionSpacePipeline, Constraints, BondFormatter
from reaction_space.descriptors import DescriptorProvider
from reaction_space.config import ReactionSpaceConfig


def infer_indices(atoms):
    molecule_indices = [atom.index for atom in atoms if atom.symbol in ["C", "H"]]
    active_surface_indices = [atom.index for atom in atoms if atom.symbol == "Pt" and atom.position[-1] > 5]
    return molecule_indices, active_surface_indices


def load_descriptors(atoms, model_path, device, cache_path):
    provider = DescriptorProvider(model_path=model_path, device=device, cache_path=cache_path)
    if not provider.is_available():
        return None
    try:
        return provider.get(atoms)
    except Exception as e:
        print(f"DescriptorProvider error: {e}")
        return None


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

    descriptors = None
    if args.mace_model:
        cache_path = args.cache_npy if args.cache_npy else None
        descriptors = load_descriptors(atoms, args.mace_model, args.device, cache_path)
        if descriptors is None:
            print("Failed to compute descriptors via MACE")
            sys.exit(1)
    else:
        print("No MACE model provided")
        sys.exit(1)

    N = len(atoms)
    molecule_indices, active_surface_indices = infer_indices(atoms)

    config = ReactionSpaceConfig(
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
        config=config,
    )

    all_combinations = pipe.generate_combinations()
    print(f"Generated {len(all_combinations)} combinations")

    representative_combos, labels, X_reduced = pipe.cluster_hdbscan(all_combinations, descriptors)

    print("Selected representative reaction modes:")
    for idx, combo in enumerate(representative_combos):
        print(f"Mode {idx+1}: {BondFormatter.fmt_combo(combo, atoms)}")

    pipe.plot_hdbscan(X_reduced, labels, representative_combos, all_combinations, output="hdbscan_visualization.png")
    print("Saved hdbscan_visualization.png")


if __name__ == "__main__":
    main()
