from typing import List, Tuple, Dict
import numpy as np
from collections import defaultdict
from ..vectorizers import ModeVectorizer


class AtomClustererL2:
    def cluster(self, descriptors: np.ndarray, threshold: float) -> np.ndarray:
        n_atoms = descriptors.shape[0]
        labels = -1 * np.ones(n_atoms, dtype=int)
        current_label_id = 0
        for i in range(n_atoms):
            if labels[i] != -1:
                continue
            labels[i] = current_label_id
            diff = descriptors - descriptors[i]
            dists = np.linalg.norm(diff, axis=1)
            mask = (dists < threshold) & (labels == -1)
            labels[mask] = current_label_id
            current_label_id += 1
        return labels


class ComboEquivalenceClassifier:
    def __init__(self, l2_threshold: float = 0.1):
        self.l2_threshold = l2_threshold

    def classify(self, combinations: List[List[Tuple[int, int]]], atom_descriptors: np.ndarray) -> Dict[Tuple, List[List[Tuple[int, int]]]]:
        atom_labels = AtomClustererL2().cluster(atom_descriptors, threshold=self.l2_threshold)
        combo_classes = defaultdict(list)
        for combo in combinations:
            bond_signatures = []
            for i, j in combo:
                l_i, l_j = atom_labels[i], atom_labels[j]
                bond_signatures.append(tuple(sorted((l_i, l_j))))
            canonical_combo_descriptor = tuple(sorted(bond_signatures))
            combo_classes[canonical_combo_descriptor].append(combo)
        return dict(combo_classes)

    def representatives(self, combo_classes: Dict[Tuple, List[List[Tuple[int, int]]]]) -> List[List[Tuple[int, int]]]:
        representative_list = []
        for combo_group in combo_classes.values():
            if combo_group:
                representative_list.append(sorted(combo_group)[0])
        return sorted(representative_list)
