from typing import List, Tuple, Optional, Any, Dict
from dataclasses import dataclass
import numpy as np
from ase import Atoms
from .pipeline import ReactionSpacePipeline
from .config import ReactionSpaceConfig
from .generators import Constraints
from .descriptors import DescriptorProvider
from .ts_runner import ReactiveTSBatchRunner, TSConfig
from .vib import VibrationsAnalyzer
from .irc import IRCRunner


@dataclass
class WorkflowResult:
    mode_index: int
    bonds: List[Tuple[int, int]]
    ts_success: int
    ts_trajectory: str
    vib_mode_available: int
    irc_path_len: int
    irc_type: str
    error: str


class ReactionTSWorkflow:
    def __init__(self, atoms: Atoms, descriptor_provider: DescriptorProvider, space_config: ReactionSpaceConfig, ts_config: TSConfig, descent_optimizer_cls: Optional[Any] = None, vib_mode_provider: Optional[Any] = None, true_irc_provider: Optional[Any] = None):
        self.atoms = atoms
        self.descriptor_provider = descriptor_provider
        self.space_config = space_config
        self.ts_config = ts_config
        self.descent_optimizer_cls = descent_optimizer_cls
        self.vib_mode_provider = vib_mode_provider
        self.true_irc_provider = true_irc_provider

    def run(self, molecule_indices: List[int], active_surface_indices: Optional[List[int]] = None, max_modes: int = 20, irc_type: str = "fake", constraint: Optional[Any] = None) -> List[WorkflowResult]:
        descriptors = self.descriptor_provider.get(self.atoms)
        pipe = ReactionSpacePipeline(
            atoms=self.atoms,
            molecule_indices=molecule_indices,
            active_surface_indices=active_surface_indices,
            constraints=Constraints(rigid_groups=[]),
            aggregation="sum",
            config=self.space_config,
        )
        combos = pipe.generate_combinations()
        reps, labels, Xr = pipe.cluster_hdbscan(combos, descriptors)
        if len(reps) > max_modes:
            reps = reps[:max_modes]
        runner = ReactiveTSBatchRunner(atoms=self.atoms, optimizer_cls=None, ts_config=self.ts_config)
        ts_results = runner.run(reps)
        vib = VibrationsAnalyzer()
        irc = IRCRunner(descent_optimizer_cls=self.descent_optimizer_cls, true_irc_provider=self.true_irc_provider)
        out: List[WorkflowResult] = []
        for i, r in enumerate(ts_results):
            err = r.get("error", "")
            ts_ok = 1 if r["success"] else 0
            traj = r.get("trajectory", "")
            mode = None
            if ts_ok:
                if self.vib_mode_provider is not None:
                    mode = self.vib_mode_provider(self.atoms, calculator=self.atoms.calc, constraint=constraint, name=f"vib_{i}", cutoff_cm=50.0)
                else:
                    if constraint is not None:
                        self.atoms.set_constraint(constraint)
                    mode = vib.find_mode(self.atoms, calculator=self.atoms.calc, constraint=constraint, name=f"vib_{i}", cutoff_cm=50.0)
            vib_ok = 1 if mode is not None else 0
            irc_path = []
            if vib_ok:
                if irc_type == "fake":
                    irc_path = irc.run_fake(self.atoms, mode, fmax=self.ts_config.fmax, steps=self.ts_config.steps, delta=0.1, log_prefix="irc")
                else:
                    irc_path = irc.run_true(self.atoms, self.atoms.calc, fmax=self.ts_config.fmax, steps=self.ts_config.steps, dx=0.1, eta=1e-4)
            out.append(
                WorkflowResult(
                    mode_index=i,
                    bonds=r["bonds"],
                    ts_success=ts_ok,
                    ts_trajectory=traj,
                    vib_mode_available=vib_ok,
                    irc_path_len=len(irc_path),
                    irc_type=irc_type,
                    error=err,
                )
            )
        return out
