from dataclasses import dataclass
from typing import Optional


@dataclass
class ReactionSpaceConfig:
    cutoff: float = 5.0
    combination_max: int = 2
    min_cluster_size: int = 2
    min_samples: Optional[int] = 1
    pca_components: int = 25
    l2_threshold: float = 0.3
