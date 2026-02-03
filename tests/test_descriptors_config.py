import os
import numpy as np
from ase import Atoms
from reaction_space.descriptors import DescriptorProvider
from reaction_space.config import ReactionSpaceConfig
from reaction_space.pipeline import ReactionSpacePipeline


def test_descriptor_provider_precomputed_and_cache(tmp_path):
    atoms = Atoms(symbols=["H", "H"], positions=[(0, 0, 0), (0, 0, 0.74)])
    pre = np.random.RandomState(0).randn(len(atoms), 8)
    cache_file = tmp_path / "desc.npy"
    provider = DescriptorProvider(cache_path=str(cache_file))
    provider.set_precomputed(pre)
    arr = provider.get(atoms)
    assert arr.shape == (len(atoms), 8)
    assert os.path.exists(cache_file) is False
    provider2 = DescriptorProvider(cache_path=str(cache_file))
    provider2.set_precomputed(pre)
    a2 = provider2.get(atoms)
    assert np.allclose(arr, a2)


def test_pipeline_with_config():
    atoms = Atoms(symbols=["H", "H", "C"], positions=[(0, 0, 0), (0, 0, 0.74), (5, 0, 0)])
    descriptors = np.random.RandomState(1).randn(len(atoms), 16)
    cfg = ReactionSpaceConfig(cutoff=3.0, combination_max=2, min_cluster_size=2, min_samples=1, pca_components=8, l2_threshold=0.5)
    pipe = ReactionSpacePipeline(atoms=atoms, molecule_indices=[0, 1], active_surface_indices=[2], constraints=None, aggregation="sum", config=cfg)
    combos = pipe.generate_combinations()
    assert len(combos) >= 1
    rep, labels, Xr = pipe.cluster_hdbscan(combos, descriptors)
    assert Xr.shape[0] == len(combos)
