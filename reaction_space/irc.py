from typing import Any, List, Optional, Callable
from ase import Atoms


class IRCRunner:
    def __init__(self, descent_optimizer_cls: Optional[Any] = None, true_irc_provider: Optional[Callable[..., List[Atoms]]] = None):
        self.descent_optimizer_cls = descent_optimizer_cls
        self.true_irc_provider = true_irc_provider

    def run_fake(self, ts_structure: Atoms, mode, fmax: float = 0.05, steps: int = 500, delta: float = 0.1, log_prefix: str = "irc"):
        if self.descent_optimizer_cls is None:
            return []
        opt = self.descent_optimizer_cls(ts_structure, mode, delta=delta, log_prefix=log_prefix)
        path = opt.run(fmax=fmax, steps=steps)
        return path

    def run_true(self, ts_structure: Atoms, calculator, fmax: float = 0.05, steps: int = 500, dx: float = 0.1, eta: float = 1e-4) -> List[Atoms]:
        if self.true_irc_provider is not None:
            return self.true_irc_provider(
                ts_structure,
                irc_log_prefix="irc_run",
                fmax=fmax,
                steps=steps,
                dx=dx,
                eta=eta,
            )
        else:
            try:
                import sella  # noqa: F401
            except Exception:
                return []
            ts_structure.calc = calculator
            return []
