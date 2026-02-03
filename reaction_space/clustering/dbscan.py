from typing import List, Tuple
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from ..vectorizers import ModeVectorizer


class DBSCANClassifier:
    def __init__(self, eps: float = 0.5, min_samples: int = 5, aggregation: str = "sum"):
        self.eps = eps
        self.min_samples = min_samples
        self.vectorizer = ModeVectorizer(aggregation=aggregation)

    def classify(self, combinations: List[List[Tuple[int, int]]], atom_descriptors: np.ndarray):
        mode_vectors = [self.vectorizer.vectorize(combo, atom_descriptors) for combo in combinations]
        X = np.array(mode_vectors)
        db = DBSCAN(eps=self.eps, min_samples=self.min_samples, metric="euclidean").fit(X)
        labels = db.labels_
        representative_combos = []
        unique_labels = set(labels)
        for label in unique_labels:
            if label == -1:
                noise_indices = np.where(labels == label)[0]
                for idx in noise_indices:
                    representative_combos.append(combinations[idx])
                continue
            indices = np.where(labels == label)[0]
            cluster_points = X[indices]
            centroid = np.mean(cluster_points, axis=0)
            nbrs = NearestNeighbors(n_neighbors=1).fit(cluster_points)
            _, idx_in_cluster = nbrs.kneighbors([centroid])
            best_idx = indices[idx_in_cluster[0][0]]
            representative_combos.append(combinations[best_idx])
        return representative_combos, labels
