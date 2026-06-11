import csv
import json

from ase import Atoms

from nanoreactor.products import (
    ProductExtractor,
    connected_components,
    enrich_products_with_validation,
    extract_fragments,
    graph_signature,
)
from nanoreactor.topology import bond_edges


def test_graph_signature_changes_when_bond_graph_changes():
    h2 = Atoms("H2", positions=[[0, 0, 0], [0.70, 0, 0]])
    separated = Atoms("H2", positions=[[0, 0, 0], [3.0, 0, 0]])

    assert graph_signature(h2) != graph_signature(separated)


def test_bond_edges_treats_equilibrium_h2_as_bonded():
    h2 = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])

    assert bond_edges(h2) == {(0, 1)}


def test_connected_components_from_edges():
    comps = connected_components(5, {(0, 1), (2, 3)})

    assert comps == [[0, 1], [2, 3], [4]]


def test_product_extractor_deduplicates_writes_products_and_reaction_graph(tmp_path):
    h2_a = Atoms("H2", positions=[[0, 0, 0], [0.70, 0, 0]])
    h2_b = Atoms("H2", positions=[[0, 0, 0], [0.71, 0, 0]])
    broken = Atoms("H2", positions=[[0, 0, 0], [3.0, 0, 0]])
    extractor = ProductExtractor(output_dir=tmp_path)

    assert extractor.observe(h2_a, step=0, time_fs=0.0, energy_phys_eV=-1.0) is True
    assert extractor.observe(h2_b, step=1, time_fs=1.0, energy_phys_eV=-0.9) is False
    assert extractor.observe(broken, step=2, time_fs=2.0, energy_phys_eV=0.1) is True
    extractor.write_outputs()

    rows = list(csv.DictReader((tmp_path / "products.csv").open()))
    assert len(rows) == 2
    assert rows[0]["formula"] == "H2"
    assert rows[0]["fragments"] == "H2"
    assert rows[1]["fragments"] == "H,H"
    graph = json.loads((tmp_path / "reaction_graph.json").read_text())
    assert len(graph["nodes"]) == 2
    assert (tmp_path / "products.xyz").exists()


def test_extract_fragments_returns_connected_component_atoms_with_metadata():
    atoms = Atoms("OH2", positions=[[0, 0, 0], [0.95, 0, 0], [4.0, 0, 0]])

    fragments = extract_fragments(atoms, product_id="product_0007")

    assert len(fragments) == 2
    assert fragments[0].info["product_id"] == "product_0007"
    assert fragments[0].info["fragment_id"] == "product_0007_frag_000"
    assert fragments[0].get_chemical_formula(mode="hill") == "HO"
    assert fragments[1].get_chemical_formula(mode="hill") == "H"


def test_product_extractor_writes_fragments_csv_and_xyz(tmp_path):
    broken = Atoms("OH2", positions=[[0, 0, 0], [0.95, 0, 0], [4.0, 0, 0]])
    extractor = ProductExtractor(output_dir=tmp_path)

    extractor.observe(broken, step=2, time_fs=2.0, energy_phys_eV=0.1)
    extractor.write_outputs()

    text = (tmp_path / "fragments.csv").read_text()
    assert "product_0000_frag_000" in text
    assert "product_0000_frag_001" in text
    assert (tmp_path / "fragments.xyz").exists()


def test_bond_graph_and_products_can_be_restricted_to_reactive_indices(tmp_path):
    atoms = Atoms(
        "Cu2H2",
        positions=[
            [0.0, 0.0, 0.0],
            [2.4, 0.0, 0.0],
            [0.0, 0.0, 2.0],
            [0.7, 0.0, 2.0],
        ],
    )
    extractor = ProductExtractor(output_dir=tmp_path, atom_indices=[2, 3])

    assert bond_edges(atoms, atom_indices=[2, 3]) == {(2, 3)}
    assert graph_signature(atoms, atom_indices=[2, 3]) == "H,H|2-3"
    assert extractor.observe(atoms, step=0, time_fs=0.0, energy_phys_eV=-1.0) is True
    extractor.write_outputs()

    rows = list(csv.DictReader((tmp_path / "products.csv").open()))
    assert rows[0]["formula"] == "H2"
    assert rows[0]["fragments"] == "H2"
    assert rows[0]["parent_indices"] == "2,3"
    fragment_rows = list(csv.DictReader((tmp_path / "fragments.csv").open()))
    assert fragment_rows[0]["parent_indices"] == "2,3"


def test_enrich_products_with_validation_writes_validated_product_table(tmp_path):
    with (tmp_path / "products.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "product_id",
                "formula",
                "fragments",
                "first_step",
                "first_time_fs",
                "energy_phys_eV",
                "xyz_index",
                "signature",
                "parent_indices",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "product_id": "product_0000",
                "formula": "H2",
                "fragments": "H2",
                "first_step": "52",
                "first_time_fs": "2.6",
                "energy_phys_eV": "-6.6",
                "xyz_index": "1",
                "signature": "H,H|0-1",
                "parent_indices": "",
            }
        )
    with (tmp_path / "validation_queue.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["event_id", "step", "time_fs"])
        writer.writeheader()
        writer.writerow({"event_id": "event_0000", "step": "52", "time_fs": "2.6"})
    with (tmp_path / "validation_topology_check.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "event_id",
                "status",
                "topology_persistent",
                "relaxed_common_product_basin",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "event_id": "event_0000",
                "status": "relaxed_to_after_topology",
                "topology_persistent": "False",
                "relaxed_common_product_basin": "True",
            }
        )

    output_path = enrich_products_with_validation(tmp_path)

    rows = list(csv.DictReader(output_path.open()))
    assert rows[0]["validation_statuses"] == "relaxed_to_after_topology"
    assert rows[0]["validated_events"] == "event_0000"
    assert rows[0]["n_relaxed_common_product_basin_observations"] == "1"
    assert rows[0]["n_topology_persistent_observations"] == "0"
