from typing import List, Tuple, Optional, Any, Dict
from dataclasses import dataclass
from ase import Atoms
import traceback


@dataclass
class TSConfig:
    uphill_use_slsqp: int = 0
    uphill_use_alm: int = 0
    uphill_use_adam: int = 0
    uphill_max_iter: int = 500
    e_vector_method: str = "ic"
    ic_mode: str = "weighted"
    cos_phi: float = 0.3
    trajectory_prefix: str = "ccqn"
    fmax: float = 0.05
    steps: int = 500


class ReactiveTSBatchRunner:
    def __init__(self, atoms: Atoms, optimizer_cls: Optional[Any] = None, ts_config: Optional[TSConfig] = None):
        self.atoms = atoms
        self.optimizer_cls = optimizer_cls
        self.ts_config = ts_config or TSConfig()

    def _get_optimizer(self):
        if self.optimizer_cls is not None:
            return self.optimizer_cls
        module = __import__("algo.ccqn.ccqn_optimizer_gpu", fromlist=["CCQNGPUOptimizer"])
        return getattr(module, "CCQNGPUOptimizer")

    def run(self, reactive_combos: List[List[Tuple[int, int]]]) -> List[Dict[str, Any]]:
        Optim = self._get_optimizer()
        results = []
        for idx, bonds in enumerate(reactive_combos):
            traj_name = f"{self.ts_config.trajectory_prefix}_{idx}.traj"
            try:
                opt = Optim(
                    self.atoms,
                    uphill_use_slsqp=self.ts_config.uphill_use_slsqp,
                    uphill_use_alm=self.ts_config.uphill_use_alm,
                    uphill_use_adam=self.ts_config.uphill_use_adam,
                    uphill_max_iter=self.ts_config.uphill_max_iter,
                    reactive_bonds=bonds,
                    e_vector_method=self.ts_config.e_vector_method,
                    ic_mode=self.ts_config.ic_mode,
                    cos_phi=self.ts_config.cos_phi,
                    trajectory=traj_name,
                )
                opt.run(fmax=self.ts_config.fmax, steps=self.ts_config.steps)
                results.append({"index": idx, "bonds": bonds, "success": True, "trajectory": traj_name, "error": ""})
            except Exception as e:
                results.append({"index": idx, "bonds": bonds, "success": False, "trajectory": traj_name, "error": str(e), "trace": traceback.format_exc()})
        return results
