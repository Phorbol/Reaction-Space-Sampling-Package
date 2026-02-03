import numpy as np
from ase import Atoms
from reaction_space.pipeline import ReactionSpacePipeline


def build_dummy_atoms():
    positions = [(0, 0, 0), (0, 0, 2.8), (0, 0, 5.6), (5, 0, 0), (5, 0, 2.8)]
    symbols = ["H", "H", "H", "C", "C"]
    return Atoms(symbols=symbols, positions=positions)


def build_dummy_descriptors(n_atoms: int, dim: int = 8, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_atoms, dim))
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    return X


def test_pipeline_end_to_end():
    atoms = build_dummy_atoms()
    pipeline = ReactionSpacePipeline(
        atoms=atoms,
        molecule_indices=[0, 1, 2],
        active_surface_indices=[3, 4],
        cutoff=3.0,
        combination_max=2,
    )
    combos = pipeline.generate_combinations()
    assert len(combos) > 0
    descriptors = build_dummy_descriptors(n_atoms=len(atoms), dim=16)
    combo_classes, reps = pipeline.classify_equivalence(combos, descriptors, l2_threshold=0.5)
    assert len(combo_classes) >= 1
    assert len(reps) >= 1
    rep_db, labels_db = pipeline.cluster_dbscan(combos, descriptors, eps=1.5, min_samples=2)
    assert len(labels_db) == len(combos)
    rep_hdb, labels_hdb, X_red = pipeline.cluster_hdbscan(combos, descriptors, min_cluster_size=2, min_samples=1, pca_components=8)
    assert X_red.shape[0] == len(combos)
