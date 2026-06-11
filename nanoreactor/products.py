from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from ase import Atoms
from ase.formula import Formula

from nanoreactor.topology import bond_edges


def connected_components(n_atoms: int, edges: set[tuple[int, int]]) -> list[list[int]]:
    parent = list(range(n_atoms))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        root_a = find(a)
        root_b = find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    for i, j in edges:
        union(i, j)
    groups: dict[int, list[int]] = {}
    for idx in range(n_atoms):
        groups.setdefault(find(idx), []).append(idx)
    return sorted((sorted(v) for v in groups.values()), key=lambda comp: (comp[0], len(comp)))


def component_formula(atoms: Atoms, indices: list[int]) -> str:
    symbols = [atoms[i].symbol for i in indices]
    return Formula("".join(symbols)).format("hill")


def fragment_formulae(atoms: Atoms, edges: set[tuple[int, int]]) -> list[str]:
    return [component_formula(atoms, comp) for comp in connected_components(len(atoms), edges)]


def extract_fragments(atoms: Atoms, product_id: str) -> list[Atoms]:
    edges = bond_edges(atoms)
    fragments = []
    parent_map = None
    if "parent_indices" in atoms.info:
        parent_map = [item.strip() for item in str(atoms.info["parent_indices"]).split(",") if item.strip()]
    for idx, comp in enumerate(connected_components(len(atoms), edges)):
        frag = atoms[comp]
        fragment_id = f"{product_id}_frag_{idx:03d}"
        frag.info["product_id"] = product_id
        frag.info["fragment_id"] = fragment_id
        if parent_map is not None and len(parent_map) == len(atoms):
            frag.info["parent_indices"] = ",".join(parent_map[i] for i in comp)
        else:
            frag.info["parent_indices"] = ",".join(str(i) for i in comp)
        frag.info["fragment_formula"] = frag.get_chemical_formula(mode="hill")
        fragments.append(frag)
    return fragments


def graph_signature(atoms: Atoms, atom_indices: list[int] | None = None) -> str:
    edges = sorted(bond_edges(atoms, atom_indices=atom_indices))
    if atom_indices is None:
        symbols = atoms.get_chemical_symbols()
    else:
        symbols = [atoms[int(i)].symbol for i in atom_indices]
    edge_part = ",".join(f"{i}-{j}" for i, j in edges)
    return f"{','.join(symbols)}|{edge_part}"


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as handle:
        return list(csv.DictReader(handle))


def _truthy_csv(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def _same_csv_number(left: object, right: object) -> bool:
    try:
        return abs(float(left) - float(right)) < 1e-9
    except (TypeError, ValueError):
        return str(left) == str(right)


def enrich_products_with_validation(
    output_dir: str | Path,
    output_name: str = "products_validated.csv",
) -> Path:
    output = Path(output_dir)
    product_rows = _read_csv(output / "products.csv")
    queue_rows = _read_csv(output / "validation_queue.csv")
    topology_by_event = {
        row.get("event_id", ""): row for row in _read_csv(output / "validation_topology_check.csv")
    }

    enriched_rows = []
    for product_row in product_rows:
        validated_events: list[str] = []
        validation_statuses: list[str] = []
        n_topology_persistent = 0
        n_product_basin = 0
        for queue_row in queue_rows:
            if not _same_csv_number(product_row.get("first_step", ""), queue_row.get("step", "")):
                continue
            if product_row.get("first_time_fs") and queue_row.get("time_fs"):
                if not _same_csv_number(product_row.get("first_time_fs", ""), queue_row.get("time_fs", "")):
                    continue
            event_id = queue_row.get("event_id", "")
            topology_row = topology_by_event.get(event_id)
            if topology_row is None:
                continue
            validated_events.append(event_id)
            status = topology_row.get("status", "")
            if status and status not in validation_statuses:
                validation_statuses.append(status)
            if _truthy_csv(topology_row.get("topology_persistent", "")):
                n_topology_persistent += 1
            if _truthy_csv(topology_row.get("relaxed_common_product_basin", "")):
                n_product_basin += 1
        enriched_rows.append(
            {
                **product_row,
                "validated_events": ",".join(validated_events),
                "validation_statuses": ",".join(validation_statuses),
                "n_topology_persistent_observations": n_topology_persistent,
                "n_relaxed_common_product_basin_observations": n_product_basin,
            }
        )

    output_path = output / output_name
    fieldnames = list(product_rows[0].keys()) if product_rows else []
    for fieldname in [
        "validated_events",
        "validation_statuses",
        "n_topology_persistent_observations",
        "n_relaxed_common_product_basin_observations",
    ]:
        if fieldname not in fieldnames:
            fieldnames.append(fieldname)
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in enriched_rows:
            writer.writerow(row)
    return output_path


@dataclass(slots=True)
class ProductRecord:
    product_id: str
    signature: str
    formula: str
    fragments: str
    first_step: int
    first_time_fs: float
    energy_phys_eV: float | None
    xyz_index: int
    parent_indices: str = ""


class ProductExtractor:
    def __init__(self, output_dir: str | Path, atom_indices: list[int] | None = None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.atom_indices = atom_indices
        self.records: list[ProductRecord] = []
        self.images: list[Atoms] = []
        self.fragments: list[Atoms] = []
        self._seen: dict[str, str] = {}

    def _product_atoms(self, atoms: Atoms) -> tuple[Atoms, str]:
        if self.atom_indices is None:
            return atoms.copy(), ""
        indices = [int(i) for i in self.atom_indices]
        selected = atoms[indices]
        parent_indices = ",".join(str(i) for i in indices)
        selected.info["parent_indices"] = parent_indices
        return selected, parent_indices

    def observe(
        self,
        atoms: Atoms,
        step: int,
        time_fs: float,
        energy_phys_eV: float | None = None,
    ) -> bool:
        product_atoms, parent_indices = self._product_atoms(atoms)
        signature = graph_signature(atoms, atom_indices=self.atom_indices)
        if signature in self._seen:
            return False
        edges = bond_edges(product_atoms)
        product_id = f"product_{len(self.records):04d}"
        formula = product_atoms.get_chemical_formula(mode="hill")
        fragments = ",".join(fragment_formulae(product_atoms, edges))
        image = product_atoms.copy()
        image.info["product_id"] = product_id
        image.info["graph_signature"] = signature
        image.info["fragments"] = fragments
        image.info["first_step"] = int(step)
        image.info["first_time_fs"] = float(time_fs)
        if parent_indices:
            image.info["parent_indices"] = parent_indices
        if energy_phys_eV is not None:
            image.info["energy_phys_eV"] = float(energy_phys_eV)
        self.images.append(image)
        self.fragments.extend(extract_fragments(image, product_id=product_id))
        record = ProductRecord(
            product_id=product_id,
            signature=signature,
            formula=formula,
            fragments=fragments,
            first_step=int(step),
            first_time_fs=float(time_fs),
            energy_phys_eV=None if energy_phys_eV is None else float(energy_phys_eV),
            xyz_index=len(self.images) - 1,
            parent_indices=parent_indices,
        )
        self.records.append(record)
        self._seen[signature] = product_id
        return True

    def reaction_graph(self) -> dict:
        nodes = [asdict(record) for record in self.records]
        edges = []
        for prev, cur in zip(self.records, self.records[1:]):
            edges.append(
                {
                    "source": prev.product_id,
                    "target": cur.product_id,
                    "first_seen_step": cur.first_step,
                    "first_seen_time_fs": cur.first_time_fs,
                }
            )
        return {"nodes": nodes, "edges": edges}

    def write_outputs(self) -> None:
        products_csv = self.output_dir / "products.csv"
        with products_csv.open("w", newline="") as handle:
            fieldnames = [
                "product_id",
                "formula",
                "fragments",
                "first_step",
                "first_time_fs",
                "energy_phys_eV",
                "xyz_index",
                "signature",
                "parent_indices",
            ]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for record in self.records:
                writer.writerow(asdict(record))

        (self.output_dir / "reaction_graph.json").write_text(
            json.dumps(self.reaction_graph(), indent=2, sort_keys=True)
        )

        if self.images:
            from ase.io import write

            write(self.output_dir / "products.xyz", self.images)
        else:
            (self.output_dir / "products.xyz").write_text("")

        fragments_csv = self.output_dir / "fragments.csv"
        with fragments_csv.open("w", newline="") as handle:
            fieldnames = ["fragment_id", "product_id", "formula", "natoms", "parent_indices"]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for frag in self.fragments:
                writer.writerow(
                    {
                        "fragment_id": frag.info.get("fragment_id", ""),
                        "product_id": frag.info.get("product_id", ""),
                        "formula": frag.get_chemical_formula(mode="hill"),
                        "natoms": len(frag),
                        "parent_indices": frag.info.get("parent_indices", ""),
                    }
                )
        if self.fragments:
            from ase.io import write

            write(self.output_dir / "fragments.xyz", self.fragments)
        else:
            (self.output_dir / "fragments.xyz").write_text("")
