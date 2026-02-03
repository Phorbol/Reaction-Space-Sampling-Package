from typing import List, Tuple
import numpy as np


class ModeVectorizer:
    def __init__(self, aggregation: str = "sum"):
        self.aggregation = aggregation

    def vectorize(self, combo: List[Tuple[int, int]], atom_descriptors: np.ndarray) -> np.ndarray:
        dim = atom_descriptors.shape[1]
        acc = np.zeros(dim)
        count = 0
        for i, j in combo:
            acc += atom_descriptors[i] + atom_descriptors[j]
            count += 1
        if self.aggregation == "mean" and count > 0:
            return acc / count
        return acc
