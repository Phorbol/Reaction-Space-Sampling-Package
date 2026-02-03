from typing import List, Tuple, Dict, Optional, Set
import itertools
import numpy as np
from ase import Atoms


class Constraints:
    def __init__(self, rigid_groups: Optional[List[List[int]]] = None):
        self.rigid_groups = rigid_groups or []
        self._rigid_sets: List[Set[int]] = [set(g) for g in self.rigid_groups]

    def is_rigid_internal(self, i: int, j: int) -> bool:
        for s in self._rigid_sets:
            if i in s and j in s:
                return True
        return False


class ReactionCombinationGenerator:
    def __init__(
        self,
        atoms: Atoms,
        molecule_indices: List[int],
        active_surface_indices: Optional[List[int]] = None,
        cutoff: float = 3.0,
        combination_max: int = 3,
        constraints: Optional[Constraints] = None,
    ):
        self.atoms = atoms
        self.molecule_indices = sorted(list(set(molecule_indices)))
        self.active_surface_indices = sorted(list(set(active_surface_indices or [])))
        self.cutoff = float(cutoff)
        self.combination_max = int(combination_max)
        self.constraints = constraints or Constraints()

    def generate(self) -> List[List[Tuple[int, int]]]:
        active_indices = sorted(list(set(self.molecule_indices + self.active_surface_indices)))
        molecule_set = set(self.molecule_indices)

        intramolecular_bonds = set()
        interfacial_bonds = set()

        for i, j in itertools.combinations(active_indices, 2):
            if i not in molecule_set and j not in molecule_set:
                continue
            if self.constraints.is_rigid_internal(i, j):
                continue
            if self.atoms.get_distance(i, j, mic=True) <= self.cutoff:
                bond = tuple(sorted((i, j)))
                if i in molecule_set and j in molecule_set:
                    intramolecular_bonds.add(bond)
                else:
                    interfacial_bonds.add(bond)

        potential_bonds_list = sorted(list(intramolecular_bonds | interfacial_bonds))
        all_combinations: List[List[Tuple[int, int]]] = []
        for r in range(1, self.combination_max + 1):
            bond_combos_for_r = itertools.combinations(potential_bonds_list, r)
            all_combinations.extend([list(combo) for combo in bond_combos_for_r])
        return all_combinations
