from typing import List, Tuple, Optional, Dict
import numpy as np
from ase import Atoms
from .generators import ReactionCombinationGenerator, Constraints
from .vectorizers import ModeVectorizer
from .clustering.dbscan import DBSCANClassifier
from .clustering.hdbscan import HDBSCANClassifier
from .clustering.l2 import ComboEquivalenceClassifier
from .visualization import ReactionSpaceVisualizer
from .config import ReactionSpaceConfig


class ReactionSpacePipeline:
    def __init__(
        self,
        atoms: Atoms,
        molecule_indices: List[int],
        active_surface_indices: Optional[List[int]] = None,
        cutoff: float = 3.0,
        combination_max: int = 3,
        constraints: Optional[Constraints] = None,
        aggregation: str = "sum",
        config: Optional[ReactionSpaceConfig] = None,
    ):
        cfg = config or ReactionSpaceConfig(
            cutoff=cutoff,
            combination_max=combination_max,
        )
        self.config = cfg
        self.generator = ReactionCombinationGenerator(
            atoms=atoms,
            molecule_indices=molecule_indices,
            active_surface_indices=active_surface_indices,
            cutoff=cfg.cutoff,
            combination_max=cfg.combination_max,
            constraints=constraints,
        )
        self.vectorizer = ModeVectorizer(aggregation=aggregation)
        self.visualizer = ReactionSpaceVisualizer(aggregation=aggregation)

    def generate_combinations(self) -> List[List[Tuple[int, int]]]:
        return self.generator.generate()

    def classify_equivalence(self, combinations: List[List[Tuple[int, int]]], atom_descriptors: np.ndarray, l2_threshold: float = None):
        lt = self.config.l2_threshold if l2_threshold is None else l2_threshold
        classifier = ComboEquivalenceClassifier(l2_threshold=lt)
        combo_classes = classifier.classify(combinations, atom_descriptors)
        representatives = classifier.representatives(combo_classes)
        return combo_classes, representatives

    def cluster_dbscan(self, combinations: List[List[Tuple[int, int]]], atom_descriptors: np.ndarray, eps: float = 0.5, min_samples: int = 5):
        clf = DBSCANClassifier(eps=eps, min_samples=min_samples, aggregation=self.vectorizer.aggregation)
        return clf.classify(combinations, atom_descriptors)

    def cluster_hdbscan(self, combinations: List[List[Tuple[int, int]]], atom_descriptors: np.ndarray, min_cluster_size: int = None, min_samples: Optional[int] = None, pca_components: int = None):
        mcs = self.config.min_cluster_size if min_cluster_size is None else min_cluster_size
        ms = self.config.min_samples if min_samples is None else min_samples
        pc = self.config.pca_components if pca_components is None else pca_components
        clf = HDBSCANClassifier(min_cluster_size=mcs, min_samples=ms, pca_components=pc, aggregation=self.vectorizer.aggregation)
        return clf.classify(combinations, atom_descriptors)

    def plot_reaction_space(self, all_combinations, combo_classes, atom_descriptors, method: str = "pca", output: str = "reaction_modes_visualization.png"):
        self.visualizer.plot_reaction_space(all_combinations, combo_classes, atom_descriptors, method=method, output=output)

    def plot_dbscan(self, all_combinations: List[List[Tuple[int, int]]], labels: np.ndarray, representative_combos: List[List[Tuple[int, int]]], atom_descriptors: np.ndarray, method: str = "pca", output: str = "dbscan_visualization.png"):
        self.visualizer.plot_dbscan(all_combinations, labels, representative_combos, atom_descriptors, method=method, output=output)

    def plot_hdbscan(self, X_reduced: np.ndarray, labels: np.ndarray, representative_combos: List[List[Tuple[int, int]]], all_combinations: List[List[Tuple[int, int]]], output: str = "hdbscan_visualization.png"):
        self.visualizer.plot_hdbscan(X_reduced, labels, representative_combos, all_combinations, output=output)
