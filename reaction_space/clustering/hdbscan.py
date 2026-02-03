from typing import List, Tuple, Optional
import numpy as np
import hdbscan
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from ..vectorizers import ModeVectorizer


class HDBSCANClassifier:
    def __init__(
        self,
        min_cluster_size: int = 10,
        min_samples: Optional[int] = None,
        pca_components: int = 20,
        aggregation: str = "sum",
        cluster_selection_epsilon: float = 0.5,
        metric: str = "euclidean",
        cluster_selection_method: str = "eom",
    ):
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.pca_components = pca_components
        self.vectorizer = ModeVectorizer(aggregation=aggregation)
        self.cluster_selection_epsilon = cluster_selection_epsilon
        self.metric = metric
        self.cluster_selection_method = cluster_selection_method

    def classify(self, combinations: List[List[Tuple[int, int]]], atom_descriptors: np.ndarray):
        vectors = [self.vectorizer.vectorize(c, atom_descriptors) for c in combinations]
        X = np.array(vectors)
        if X.shape[1] > self.pca_components:
            pca = PCA(n_components=self.pca_components)
            X_reduced = pca.fit_transform(X)
        else:
            X_reduced = X
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            cluster_selection_epsilon=self.cluster_selection_epsilon,
            metric=self.metric,
            cluster_selection_method=self.cluster_selection_method,
        )
        labels = clusterer.fit_predict(X_reduced)
        unique_labels = set(labels)
        representative_combos = []
        for label in sorted(unique_labels):
            if label == -1:
                continue
            indices = np.where(labels == label)[0]
            cluster_points = X_reduced[indices]
            centroid = np.mean(cluster_points, axis=0)
            nbrs = NearestNeighbors(n_neighbors=1).fit(cluster_points)
            _, idx_in_cluster = nbrs.kneighbors([centroid])
            best_original_idx = indices[idx_in_cluster[0][0]]
            representative_combos.append(combinations[best_original_idx])
        return representative_combos, labels, X_reduced
