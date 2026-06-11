from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ReactorState:
    step: int = 0
    time_fs: float = 0.0
    temperature_K: float = 0.0
    components: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def initial(cls) -> "ReactorState":
        return cls()


@dataclass(slots=True)
class PotentialResult:
    energy_eV: float
    forces_eV_A: Any
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class BiasResult:
    name: str
    energy_eV: float
    forces_eV_A: Any
    components: dict[str, Any] = field(default_factory=dict)
