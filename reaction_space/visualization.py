from typing import List, Tuple, Dict
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from .vectorizers import ModeVectorizer


class ReactionSpaceVisualizer:
    def __init__(self, aggregation: str = "sum"):
        self.vectorizer = ModeVectorizer(aggregation=aggregation)

    def plot_reaction_space(self, all_combinations, combo_classes, atom_descriptors, method: str = "pca", output: str = "reaction_modes_visualization.png"):
        vectors = []
        labels = []
        is_rep = []
        for cluster_id, group in enumerate(combo_classes.values()):
            representative_combo = sorted(group)[0]
            for combo in group:
                vectors.append(self.vectorizer.vectorize(combo, atom_descriptors))
                labels.append(cluster_id)
                is_rep.append(sorted(combo) == representative_combo)
        X = np.array(vectors)
        y = np.array(labels)
        is_rep = np.array(is_rep)
        if method.lower() == "tsne":
            reducer = TSNE(n_components=2, perplexity=min(30, len(vectors) - 1), random_state=42)
        else:
            reducer = PCA(n_components=2)
        X_2d = reducer.fit_transform(X)
        plt.figure(figsize=(10, 7), dpi=100)
        num_clusters = len(combo_classes)
        colors = cm.rainbow(np.linspace(0, 1, num_clusters))
        for i in range(num_clusters):
            mask = (y == i) & (~is_rep)
            if np.any(mask):
                plt.scatter(X_2d[mask, 0], X_2d[mask, 1], color=colors[i], marker="o", s=30, alpha=0.3)
        for i in range(num_clusters):
            mask = (y == i) & (is_rep)
            if np.any(mask):
                plt.scatter(X_2d[mask, 0], X_2d[mask, 1], color=colors[i], marker="*", s=250, edgecolors="black", linewidth=1.2)
        plt.title(f"Reaction Mode Clusters\nTotal: {len(all_combinations)} -> Unique: {num_clusters}")
        plt.xlabel(f"{method.upper()} Dim 1")
        plt.ylabel(f"{method.upper()} Dim 2")
        plt.tight_layout()
        plt.savefig(output)

    def plot_dbscan(self, all_combinations: List[List[Tuple[int, int]]], labels: np.ndarray, representative_combos: List[List[Tuple[int, int]]], atom_descriptors: np.ndarray, method: str = "pca", output: str = "dbscan_visualization.png"):
        all_vectors = [self.vectorizer.vectorize(combo, atom_descriptors) for combo in all_combinations]
        X = np.array(all_vectors)
        rep_vectors = [self.vectorizer.vectorize(combo, atom_descriptors) for combo in representative_combos]
        X_rep = np.array(rep_vectors)
        if method.lower() == "tsne":
            reducer = TSNE(n_components=2, perplexity=min(30, len(X) - 1), random_state=42)
            X_2d = reducer.fit_transform(X)
            reducer = PCA(n_components=2)
            X_2d = reducer.fit_transform(X)
            X_rep_2d = reducer.transform(X_rep)
        else:
            reducer = PCA(n_components=2)
            X_2d = reducer.fit_transform(X)
            X_rep_2d = reducer.transform(X_rep)
        plt.figure(figsize=(12, 9), dpi=100)
        unique_labels = set(labels)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        cmap = cm.get_cmap("nipy_spectral")
        colors = cmap(np.linspace(0, 1, n_clusters))
        noise_mask = (labels == -1)
        if np.any(noise_mask):
            plt.scatter(X_2d[noise_mask, 0], X_2d[noise_mask, 1], c="lightgray", marker=".", s=10, alpha=0.3, label="Noise")
        label_to_color = {}
        color_idx = 0
        for lbl in sorted(unique_labels):
            if lbl == -1:
                continue
            label_to_color[lbl] = colors[color_idx]
            color_idx += 1
            mask = (labels == lbl)
            plt.scatter(X_2d[mask, 0], X_2d[mask, 1], color=label_to_color[lbl], marker="o", s=20, alpha=0.2)
        plt.scatter(X_rep_2d[:, 0], X_rep_2d[:, 1], c="gold", marker="*", s=150, edgecolors="black", linewidth=1, label="Selected Representative", zorder=10)
        plt.title(f"DBSCAN Clustering Results\nTotal Modes: {len(X)} -> Unique Clusters: {n_clusters}")
        plt.xlabel(f"{method.upper()} Dim 1")
        plt.ylabel(f"{method.upper()} Dim 2")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output)

    def plot_hdbscan(self, X_reduced: np.ndarray, labels: np.ndarray, representative_combos: List[List[Tuple[int, int]]], all_combinations: List[List[Tuple[int, int]]], output: str = "hdbscan_visualization.png"):
        rep_indices = []
        combo_to_idx = {str(c): i for i, c in enumerate(all_combinations)}
        for rep in representative_combos:
            if str(rep) in combo_to_idx:
                rep_indices.append(combo_to_idx[str(rep)])
        if X_reduced.shape[1] > 2:
            pca_viz = PCA(n_components=2)
            X_2d = pca_viz.fit_transform(X_reduced)
        else:
            X_2d = X_reduced
        plt.figure(figsize=(12, 9), dpi=100)
        unique_labels = set(labels)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        if n_clusters > 0:
            cmap = cm.get_cmap("nipy_spectral")
            colors = cmap(np.linspace(0, 1, n_clusters))
        noise_mask = (labels == -1)
        if np.any(noise_mask):
            plt.scatter(X_2d[noise_mask, 0], X_2d[noise_mask, 1], c="lightgray", s=10, alpha=0.2, label="Noise")
        label_to_color = {}
        c_idx = 0
        for lbl in sorted(unique_labels):
            if lbl == -1:
                continue
            col = colors[c_idx]
            label_to_color[lbl] = col
            c_idx += 1
            mask = (labels == lbl)
            plt.scatter(X_2d[mask, 0], X_2d[mask, 1], color=col, s=20, alpha=0.4)
        if rep_indices:
            X_rep = X_2d[rep_indices]
            plt.scatter(X_rep[:, 0], X_rep[:, 1], c="gold", marker="*", s=200, edgecolors="k", linewidth=1.5, label="Representative", zorder=10)
        plt.title(f"HDBSCAN Results\nTotal: {len(labels)} -> Clusters: {n_clusters} (Noise: {np.sum(noise_mask)})")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output)
