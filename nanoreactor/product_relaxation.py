from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable

import numpy as np
from ase import Atoms
from ase.optimize import FIRE


def max_force(atoms: Atoms) -> float:
    forces = atoms.get_forces()
    if len(forces) == 0:
        return 0.0
    return float(np.max(np.linalg.norm(forces, axis=1)))


def relax_products(
    images: list[Atoms],
    calc_factory: Callable[[], object],
    output_dir: str | Path,
    fmax: float = 0.05,
    max_steps: int = 100,
) -> list[dict]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    relaxed_images: list[Atoms] = []
    records: list[dict] = []
    for idx, image in enumerate(images):
        atoms = image.copy()
        atoms.calc = calc_factory()
        product_id = str(image.info.get("product_id", f"product_{idx:04d}"))
        initial_energy = float(atoms.get_potential_energy())
        if max_steps > 0:
            optimizer = FIRE(atoms, logfile=None)
            optimizer.run(fmax=fmax, steps=max_steps)
        relaxed_energy = float(atoms.get_potential_energy())
        relaxed_fmax = max_force(atoms)
        atoms.info.update(image.info)
        atoms.info["product_id"] = product_id
        atoms.info["initial_energy_eV"] = initial_energy
        atoms.info["relaxed_energy_eV"] = relaxed_energy
        atoms.info["relaxed_fmax_eV_A"] = relaxed_fmax
        relaxed_images.append(atoms)
        records.append(
            {
                "product_id": product_id,
                "formula": atoms.get_chemical_formula(mode="hill"),
                "initial_energy_eV": initial_energy,
                "relaxed_energy_eV": relaxed_energy,
                "delta_energy_eV": relaxed_energy - initial_energy,
                "relaxed_fmax_eV_A": relaxed_fmax,
                "steps_max": int(max_steps),
                "target_fmax_eV_A": float(fmax),
            }
        )

    with (output / "products_relaxed.csv").open("w", newline="") as handle:
        fieldnames = [
            "product_id",
            "formula",
            "initial_energy_eV",
            "relaxed_energy_eV",
            "delta_energy_eV",
            "relaxed_fmax_eV_A",
            "steps_max",
            "target_fmax_eV_A",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record)

    from ase.io import write

    write(output / "products_relaxed.xyz", relaxed_images)
    return records


def relax_fragments(
    fragments: list[Atoms],
    calc_factory: Callable[[], object],
    output_dir: str | Path,
    fmax: float = 0.05,
    max_steps: int = 100,
) -> list[dict]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    relaxed_images: list[Atoms] = []
    records: list[dict] = []
    for idx, fragment in enumerate(fragments):
        atoms = fragment.copy()
        atoms.calc = calc_factory()
        fragment_id = str(fragment.info.get("fragment_id", f"fragment_{idx:04d}"))
        product_id = str(fragment.info.get("product_id", ""))
        initial_energy = float(atoms.get_potential_energy())
        if max_steps > 0:
            optimizer = FIRE(atoms, logfile=None)
            optimizer.run(fmax=fmax, steps=max_steps)
        relaxed_energy = float(atoms.get_potential_energy())
        relaxed_fmax = max_force(atoms)
        atoms.info.update(fragment.info)
        atoms.info["fragment_id"] = fragment_id
        atoms.info["product_id"] = product_id
        atoms.info["initial_energy_eV"] = initial_energy
        atoms.info["relaxed_energy_eV"] = relaxed_energy
        atoms.info["relaxed_fmax_eV_A"] = relaxed_fmax
        relaxed_images.append(atoms)
        records.append(
            {
                "fragment_id": fragment_id,
                "product_id": product_id,
                "formula": atoms.get_chemical_formula(mode="hill"),
                "initial_energy_eV": initial_energy,
                "relaxed_energy_eV": relaxed_energy,
                "delta_energy_eV": relaxed_energy - initial_energy,
                "relaxed_fmax_eV_A": relaxed_fmax,
                "steps_max": int(max_steps),
                "target_fmax_eV_A": float(fmax),
            }
        )

    with (output / "fragments_relaxed.csv").open("w", newline="") as handle:
        fieldnames = [
            "fragment_id",
            "product_id",
            "formula",
            "initial_energy_eV",
            "relaxed_energy_eV",
            "delta_energy_eV",
            "relaxed_fmax_eV_A",
            "steps_max",
            "target_fmax_eV_A",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record)

    from ase.io import write

    write(output / "fragments_relaxed.xyz", relaxed_images)
    return records
