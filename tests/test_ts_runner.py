from ase import Atoms
from reaction_space.ts_runner import ReactiveTSBatchRunner, TSConfig


class FakeOptimizer:
    def __init__(self, atoms, **kwargs):
        self.atoms = atoms
        self.kwargs = kwargs

    def run(self, fmax=0.05, steps=500):
        return None


def test_ts_runner_with_fake_optimizer():
    atoms = Atoms(symbols=["H", "H"], positions=[(0, 0, 0), (0, 0, 0.74)])
    ts_cfg = TSConfig(fmax=0.05, steps=10, trajectory_prefix="test_traj")
    runner = ReactiveTSBatchRunner(atoms=atoms, optimizer_cls=FakeOptimizer, ts_config=ts_cfg)
    combos = [[(0, 1)]]
    res = runner.run(combos)
    assert len(res) == 1
    assert res[0]["success"] is True
    assert res[0]["trajectory"].startswith("test_traj_")
