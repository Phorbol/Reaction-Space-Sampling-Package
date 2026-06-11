import csv

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from nanoreactor.product_relaxation import relax_fragments, relax_products


class HarmonicCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, k=1.0):
        super().__init__()
        self.k = k

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        pos = atoms.get_positions()
        self.results["energy"] = 0.5 * self.k * float(np.sum(pos * pos))
        self.results["forces"] = -self.k * pos


def test_relax_products_writes_relaxed_xyz_and_csv(tmp_path):
    images = [Atoms("He", positions=[[1.0, 0.0, 0.0]])]

    records = relax_products(
        images,
        calc_factory=lambda: HarmonicCalculator(k=0.2),
        output_dir=tmp_path,
        fmax=0.01,
        max_steps=5,
    )

    assert len(records) == 1
    assert records[0]["relaxed_energy_eV"] < records[0]["initial_energy_eV"]
    assert np.isfinite(records[0]["relaxed_fmax_eV_A"])
    assert (tmp_path / "products_relaxed.xyz").exists()
    rows = list(csv.DictReader((tmp_path / "products_relaxed.csv").open()))
    assert rows[0]["product_id"] == "product_0000"


def test_relax_fragments_writes_fragment_relaxation_outputs(tmp_path):
    fragment = Atoms("He", positions=[[1.0, 0.0, 0.0]])
    fragment.info["fragment_id"] = "product_0001_frag_000"
    fragment.info["product_id"] = "product_0001"

    records = relax_fragments(
        [fragment],
        calc_factory=lambda: HarmonicCalculator(k=0.2),
        output_dir=tmp_path,
        fmax=0.01,
        max_steps=5,
    )

    assert records[0]["fragment_id"] == "product_0001_frag_000"
    assert (tmp_path / "fragments_relaxed.csv").exists()
    assert (tmp_path / "fragments_relaxed.xyz").exists()
