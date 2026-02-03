import numpy as np
from typing import Optional
from ase import Atoms
from ase.vibrations import Vibrations
from ase.constraints import FixAtoms


class VibrationsAnalyzer:
    def find_mode(self, atoms: Atoms, calculator, constraint: Optional[FixAtoms] = None, name: str = "vib", cutoff_cm: float = 50.0, output_all_imag_modes: int = 0):
        atoms.calc = calculator
        if constraint is not None:
            atoms.set_constraint(constraint)
        vib = Vibrations(atoms, name=name)
        vib.run()
        freqs = vib.get_frequencies()
        imag_idx = np.where(freqs < 0)[0]
        if imag_idx.size == 0:
            vib.clean()
            return None
        idx = imag_idx[0]
        mode = vib.get_mode(idx)
        vib.clean()
        return mode
