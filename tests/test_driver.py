import json
import csv
import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from nanoreactor.biases import LogFermiSphereWall, RMSDReferenceListBias
from nanoreactor.driver import NanoReactorDriver
from nanoreactor.integrators import LangevinIntegrator
from nanoreactor.potentials import ASEPotentialAdapter
from nanoreactor.references import ReferenceCriteria, ReferenceManager


class HarmonicOriginCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, k=0.2):
        super().__init__()
        self.k = k

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        pos = atoms.get_positions()
        self.results["energy"] = 0.5 * self.k * float(np.sum(pos * pos))
        self.results["forces"] = -self.k * pos


def make_driver(atoms, tmp_path, pbc=False):
    atoms.calc = HarmonicOriginCalculator(k=0.05)
    rmsd = RMSDReferenceListBias(kpush_eV=0.2, alpha_A_inv2=1.5, max_refs=4, use_pbc=pbc)
    manager = ReferenceManager(
        bias=rmsd,
        criteria=ReferenceCriteria(
            dump_interval_fs=0.5,
            rmsd_min_A=0.02,
            max_wall_energy_eV=10.0,
            min_pair_distance_A=0.1,
            max_temperature_K=10000.0,
        ),
    )
    return NanoReactorDriver(
        atoms=atoms,
        potential=ASEPotentialAdapter(),
        biases=[LogFermiSphereWall(radius_A=5.0, temperature_K=300.0, beta_A_inv=4.0, center="origin"), rmsd],
        integrator=LangevinIntegrator(timestep_fs=0.5, temperature_K=100.0, friction_ps_inv=5.0, seed=7),
        reference_manager=manager,
        output_dir=tmp_path,
        trajectory_interval=1,
        log_interval=1,
    )


class ScriptedIntegrator:
    timestep_fs = 1.0
    temperature_K = 100.0
    friction_ps_inv = 0.0
    seed = 0

    def __init__(self, positions_by_step):
        self.positions_by_step = positions_by_step
        self.index = 0

    def step(self, atoms, forces_eV_A):
        atoms.set_positions(self.positions_by_step[self.index])
        self.index += 1
        return 100.0


class MetadataPotentialAdapter:
    def compute(self, atoms):
        return type(
            "PotentialResultLike",
            (),
            {
                "energy_eV": 0.0,
                "forces_eV_A": np.zeros((len(atoms), 3)),
                "metadata": {
                    "energy_disagreement_eV": 0.3,
                    "force_disagreement_eV_A": 0.4,
                },
            },
        )()


def test_driver_runs_nonperiodic_closed_loop_and_writes_outputs(tmp_path):
    atoms = Atoms("He3", positions=[[0.5, 0.0, 0.0], [1.3, 0.0, 0.0], [0.0, 0.8, 0.0]])
    driver = make_driver(atoms, tmp_path, pbc=False)

    summary = driver.run(steps=6)

    assert summary["steps"] == 6
    assert summary["n_refs"] >= 1
    assert (tmp_path / "traj.xyz").exists()
    assert (tmp_path / "refs.xyz").exists()
    assert (tmp_path / "bias.csv").exists()
    assert (tmp_path / "events.json").exists()
    assert (tmp_path / "validation_queue.csv").exists()
    assert (tmp_path / "validation_queue.json").exists()
    assert (tmp_path / "event_frames.xyz").exists()
    assert (tmp_path / "products.csv").exists()
    assert (tmp_path / "products.xyz").exists()
    assert (tmp_path / "reaction_graph.json").exists()
    assert (tmp_path / "safety.csv").exists()
    assert (tmp_path / "safety_summary.json").exists()
    assert (tmp_path / "run_summary.json").exists()
    manifest = json.loads((tmp_path / "run_manifest.json").read_text())
    assert manifest["driver"]["steps"] == 6
    assert manifest["potential"]["adapter"] == "ASEPotentialAdapter"
    assert manifest["calculator"]["class"] == "HarmonicOriginCalculator"
    assert "LogFermiSphereWall" in [item["class"] for item in manifest["biases"]]
    assert "RMSDReferenceListBias" in [item["class"] for item in manifest["biases"]]
    assert manifest["products"]["enabled"] is True
    assert manifest["safety_monitor"]["enabled"] is True
    assert np.isfinite(summary["final_total_energy_eV"])
    assert summary["n_products"] >= 1
    assert "safety" in summary
    saved_summary = json.loads((tmp_path / "run_summary.json").read_text())
    assert saved_summary["steps"] == summary["steps"]
    assert saved_summary["n_products"] == summary["n_products"]


def test_driver_runs_periodic_cluster_without_nan(tmp_path):
    atoms = Atoms(
        "He3",
        positions=[[0.2, 0.0, 0.0], [9.9, 0.0, 0.0], [0.2, 0.4, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    driver = make_driver(atoms, tmp_path, pbc=True)

    summary = driver.run(steps=4)

    assert summary["steps"] == 4
    assert summary["n_refs"] >= 1
    assert np.isfinite(summary["final_total_energy_eV"])


def test_driver_filters_transient_topology_from_products_and_validation_queue(tmp_path):
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.70, 0.0, 0.0]])
    atoms.calc = HarmonicOriginCalculator(k=0.0)
    rmsd = RMSDReferenceListBias(kpush_eV=0.0, alpha_A_inv2=1.0, max_refs=4)
    manager = ReferenceManager(
        bias=rmsd,
        criteria=ReferenceCriteria(
            dump_interval_fs=1.0,
            rmsd_min_A=0.0,
            max_wall_energy_eV=10.0,
            min_pair_distance_A=0.1,
            max_temperature_K=10000.0,
        ),
    )
    driver = NanoReactorDriver(
        atoms=atoms,
        potential=ASEPotentialAdapter(),
        biases=[],
        integrator=ScriptedIntegrator(
            [
                [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [0.70, 0.0, 0.0]],
            ]
        ),
        reference_manager=manager,
        output_dir=tmp_path,
        trajectory_interval=1,
        log_interval=1,
        topology_min_persistence_steps=2,
    )

    summary = driver.run(steps=2)

    assert summary["n_events"] == 0
    assert summary["n_products"] == 1
    product_rows = list(csv.DictReader((tmp_path / "products.csv").open()))
    assert [row["fragments"] for row in product_rows] == ["H2"]
    rows = (tmp_path / "validation_queue.csv").read_text().strip().splitlines()
    assert len(rows) == 1


def test_driver_uses_reactive_indices_for_product_extraction(tmp_path):
    atoms = Atoms("Cu2H2", positions=[[0.0, 0.0, 0.0], [2.4, 0.0, 0.0], [0.0, 0.0, 2.0], [0.7, 0.0, 2.0]])
    atoms.calc = HarmonicOriginCalculator(k=0.0)
    rmsd = RMSDReferenceListBias(kpush_eV=0.0, alpha_A_inv2=1.0, max_refs=4, atom_indices=[2, 3])
    manager = ReferenceManager(
        bias=rmsd,
        criteria=ReferenceCriteria(
            dump_interval_fs=1.0,
            rmsd_min_A=0.0,
            max_wall_energy_eV=10.0,
            min_pair_distance_A=0.1,
            max_temperature_K=10000.0,
        ),
    )
    driver = NanoReactorDriver(
        atoms=atoms,
        potential=ASEPotentialAdapter(),
        biases=[],
        integrator=ScriptedIntegrator([atoms.get_positions()]),
        reference_manager=manager,
        output_dir=tmp_path,
        trajectory_interval=1,
        log_interval=1,
        reactive_atom_indices=[2, 3],
    )

    summary = driver.run(steps=1)

    assert summary["n_products"] == 1
    row = next(csv.DictReader((tmp_path / "products.csv").open()))
    assert row["formula"] == "H2"
    assert row["parent_indices"] == "2,3"


def test_driver_logs_and_flags_potential_disagreement_metadata(tmp_path):
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.70, 0.0, 0.0]])
    atoms.calc = HarmonicOriginCalculator(k=0.0)
    rmsd = RMSDReferenceListBias(kpush_eV=0.0, alpha_A_inv2=1.0, max_refs=4)
    manager = ReferenceManager(
        bias=rmsd,
        criteria=ReferenceCriteria(
            dump_interval_fs=1.0,
            rmsd_min_A=0.0,
            max_wall_energy_eV=10.0,
            min_pair_distance_A=0.1,
            max_temperature_K=10000.0,
        ),
    )
    from nanoreactor.monitor import SafetyMonitor, SafetyThresholds

    driver = NanoReactorDriver(
        atoms=atoms,
        potential=MetadataPotentialAdapter(),
        biases=[],
        integrator=ScriptedIntegrator([atoms.get_positions()]),
        reference_manager=manager,
        output_dir=tmp_path,
        trajectory_interval=1,
        log_interval=1,
        safety_monitor=SafetyMonitor(
            output_dir=tmp_path,
            thresholds=SafetyThresholds(
                max_force_eV_A=10.0,
                max_energy_disagreement_eV=0.1,
                max_force_disagreement_eV_A=0.2,
            ),
        ),
    )

    summary = driver.run(steps=1)

    assert summary["safety"]["reason_counts"]["high_energy_disagreement"] == 1
    assert summary["safety"]["reason_counts"]["high_force_disagreement"] == 1
    safety_row = next(csv.DictReader((tmp_path / "safety.csv").open()))
    assert safety_row["energy_disagreement_eV"] == "0.3"
    bias_row = next(csv.DictReader((tmp_path / "bias.csv").open()))
    assert bias_row["energy_disagreement_eV"] == "0.3"


def test_driver_writes_md_log_with_gaussian_additions_and_bias_potential(tmp_path):
    atoms = Atoms("He2", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    atoms.calc = HarmonicOriginCalculator(k=0.0)
    rmsd = RMSDReferenceListBias(
        kpush_eV=0.5,
        alpha_A_inv2=1.0,
        max_refs=4,
        topology_aware=False,
        fragment_internal_rmsd=False,
    )
    manager = ReferenceManager(
        bias=rmsd,
        criteria=ReferenceCriteria(
            dump_interval_fs=1.0,
            rmsd_min_A=0.01,
            max_wall_energy_eV=10.0,
            min_pair_distance_A=0.1,
            max_temperature_K=10000.0,
        ),
    )
    driver = NanoReactorDriver(
        atoms=atoms,
        potential=ASEPotentialAdapter(),
        biases=[LogFermiSphereWall(radius_A=5.0, temperature_K=300.0), rmsd],
        integrator=ScriptedIntegrator(
            [
                [[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]],
            ]
        ),
        reference_manager=manager,
        output_dir=tmp_path,
        trajectory_interval=10,
        log_interval=10,
        md_log_debug=True,
    )

    driver.run(steps=2)

    log_text = (tmp_path / "md.log").read_text()
    assert "gaussian_added=true" in log_text
    assert "dt_since_last_gaussian_fs=1" in log_text
    assert "n_refs=2" in log_text
    assert "wall_energy_eV=" in log_text
    assert "rmsd_bias_energy_eV=" in log_text
    assert "bias_total_eV=" in log_text
    assert "rmsd_damping_factor=" in log_text
    assert "steps_since_last_gaussian=" in log_text
    assert "matched_topology_refs=" in log_text
    assert "fragment_count=" in log_text
