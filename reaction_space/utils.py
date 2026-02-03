from typing import List, Tuple
from ase import Atoms


class BondFormatter:
    @staticmethod
    def fmt_bond(bond: Tuple[int, int], atoms: Atoms) -> str:
        i, j = sorted(bond)
        return f"{i}[{atoms[i].symbol}]-{j}[{atoms[j].symbol}]"

    @staticmethod
    def fmt_combo(combo: List[Tuple[int, int]], atoms: Atoms) -> str:
        return ", ".join([BondFormatter.fmt_bond(b, atoms) for b in combo])
