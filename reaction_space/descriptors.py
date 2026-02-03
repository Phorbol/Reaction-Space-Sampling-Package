import os
import numpy as np
from typing import Optional
from ase import Atoms


class DescriptorProvider:
    def __init__(self, model_path: Optional[str] = None, device: str = "cpu", cache_path: Optional[str] = None):
        self.model_path = model_path
        self.device = device
        self.cache_path = cache_path
        self._precomputed: Optional[np.ndarray] = None

    def set_precomputed(self, descriptors: np.ndarray):
        self._precomputed = np.asarray(descriptors)

    def is_available(self) -> bool:
        return self._precomputed is not None or (self.model_path is not None and os.path.exists(str(self.model_path)))

    def get(self, atoms: Atoms) -> np.ndarray:
        if self._precomputed is not None:
            return self._precomputed
        if self.cache_path and os.path.exists(self.cache_path):
            return np.load(self.cache_path)
        if not self.model_path:
            raise RuntimeError("DescriptorProvider requires model_path or precomputed descriptors")
        try:
            from mace.calculators import MACECalculator
            calc = MACECalculator(model_path=self.model_path, device=self.device, default_dtype="float64")
            atoms.calc = calc
            if hasattr(calc, "get_descriptors"):
                desc = calc.get_descriptors(atoms)
            else:
                desc = calc.results.get("atomic_descriptors")
            if desc is None:
                raise RuntimeError("Descriptors not available from calculator")
            arr = np.asarray(desc)
            if self.cache_path:
                np.save(self.cache_path, arr)
            return arr
        except Exception as e:
            raise RuntimeError(f"Failed to compute descriptors: {e}")
