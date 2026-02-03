import numpy as np
from ase import Atoms
from reaction_space.workflow import ReactionTSWorkflow
from reaction_space.descriptors import DescriptorProvider
from reaction_space.config import ReactionSpaceConfig
from reaction_space.ts_runner import TSConfig


class FakeDescent:
    def __init__(self, atoms, mode, delta=0.1, log_prefix="irc"):
        self.atoms = atoms
        self.mode = mode
        self.delta = delta
        self.log_prefix = log_prefix

    def run(self, fmax=0.05, steps=10):
        return [self.atoms.copy() for _ in range(3)]


def test_workflow_fake_path():
    atoms = Atoms(symbols=["H", "H", "C"], positions=[(0, 0, 0), (0, 0, 0.74), (5, 0, 0)])
    desc = np.random.RandomState(1).randn(len(atoms), 16)
    provider = DescriptorProvider()
    provider.set_precomputed(desc)
    cfg = ReactionSpaceConfig(cutoff=3.0, combination_max=2, min_cluster_size=2, min_samples=1, pca_components=8, l2_threshold=0.5)
    ts_cfg = TSConfig(fmax=0.05, steps=10, trajectory_prefix="t")
    wf = ReactionTSWorkflow(atoms=atoms, descriptor_provider=provider, space_config=cfg, ts_config=ts_cfg, descent_optimizer_cls=FakeDescent)
    res = wf.run(molecule_indices=[0, 1], active_surface_indices=[2], max_modes=1, irc_type="fake")
    assert len(res) == 1
    assert res[0].mode_index == 0


def fake_vib_provider(atoms, calculator, constraint, name, cutoff_cm):
    return object()


def test_workflow_with_custom_vib_provider():
    atoms = Atoms(symbols=["H", "H", "C"], positions=[(0, 0, 0), (0, 0, 0.74), (5, 0, 0)])
    desc = np.random.RandomState(2).randn(len(atoms), 16)
    provider = DescriptorProvider()
    provider.set_precomputed(desc)
    cfg = ReactionSpaceConfig(cutoff=3.0, combination_max=2, min_cluster_size=2, min_samples=1, pca_components=8, l2_threshold=0.5)
    ts_cfg = TSConfig(fmax=0.05, steps=10, trajectory_prefix="t")
    wf = ReactionTSWorkflow(atoms=atoms, descriptor_provider=provider, space_config=cfg, ts_config=ts_cfg, descent_optimizer_cls=FakeDescent, vib_mode_provider=fake_vib_provider)
    res = wf.run(molecule_indices=[0, 1], active_surface_indices=[2], max_modes=1, irc_type="fake")
    assert len(res) == 1
    assert res[0].vib_mode_available == 1
