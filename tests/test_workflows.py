import csv
import json

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from nanoreactor.biases import RMSDReferenceListBias
from nanoreactor.driver import NanoReactorDriver
from nanoreactor.potentials import ASEPotentialAdapter
from nanoreactor.references import ReferenceCriteria, ReferenceManager
from nanoreactor.workflows import run_reactor_validation_workflow


class HarmonicOriginCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        pos = atoms.get_positions()
        self.results["energy"] = 0.0
        self.results["forces"] = np.zeros_like(pos)


class ScriptedIntegrator:
    timestep_fs = 1.0
    temperature_K = 100.0
    friction_ps_inv = 0.0
    seed = 0

    def __init__(self, positions_by_step, returned_temperature_K=100.0):
        self.positions_by_step = positions_by_step
        self.returned_temperature_K = returned_temperature_K
        self.index = 0

    def step(self, atoms, forces_eV_A):
        atoms.set_positions(self.positions_by_step[self.index])
        self.index += 1
        return self.returned_temperature_K


def test_run_reactor_validation_workflow_writes_sampling_and_validation_outputs(tmp_path):
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.70, 0.0, 0.0]])
    atoms.calc = HarmonicOriginCalculator()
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
                [[0.0, 0.0, 0.0], [0.70, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
            ]
        ),
        reference_manager=manager,
        output_dir=tmp_path,
        trajectory_interval=1,
        log_interval=1,
        topology_min_persistence_steps=1,
    )

    summary = run_reactor_validation_workflow(
        driver,
        steps=2,
        validation_calc_factory=HarmonicOriginCalculator,
        output_dir=tmp_path,
        validation_kwargs={
            "endpoint_max_steps": 0,
            "neb_n_images": 3,
            "neb_max_steps": 0,
            "ts_max_steps": 0,
            "irc_max_steps": 0,
        },
    )

    assert summary["status"] == "completed"
    assert summary["reactor"]["n_events"] == 1
    assert summary["validation"]["status"] == "completed"
    assert summary["validation"]["n_endpoint_events"] == 1
    assert (tmp_path / "run_summary.json").exists()
    assert (tmp_path / "validation_pipeline_summary.json").exists()
    validated_products = list(csv.DictReader((tmp_path / "products_validated.csv").open()))
    assert "validation_statuses" in validated_products[0]
    saved = json.loads((tmp_path / "reactor_validation_workflow_summary.json").read_text())
    assert saved["reactor"]["n_events"] == 1


def test_run_reactor_validation_workflow_marks_safety_flagged_sampling(tmp_path):
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.70, 0.0, 0.0]])
    atoms.calc = HarmonicOriginCalculator()
    rmsd = RMSDReferenceListBias(kpush_eV=0.0, alpha_A_inv2=1.0, max_refs=4)
    manager = ReferenceManager(
        bias=rmsd,
        criteria=ReferenceCriteria(
            dump_interval_fs=1.0,
            rmsd_min_A=0.0,
            max_wall_energy_eV=10.0,
            min_pair_distance_A=0.1,
            max_temperature_K=100000.0,
        ),
    )
    driver = NanoReactorDriver(
        atoms=atoms,
        potential=ASEPotentialAdapter(),
        biases=[],
        integrator=ScriptedIntegrator(
            [
                [[0.0, 0.0, 0.0], [0.70, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
            ],
            returned_temperature_K=20000.0,
        ),
        reference_manager=manager,
        output_dir=tmp_path,
        trajectory_interval=1,
        log_interval=1,
        topology_min_persistence_steps=1,
    )

    summary = run_reactor_validation_workflow(
        driver,
        steps=2,
        validation_calc_factory=HarmonicOriginCalculator,
        output_dir=tmp_path,
        validation_kwargs={
            "endpoint_max_steps": 0,
            "neb_n_images": 3,
            "neb_max_steps": 0,
            "ts_max_steps": 0,
            "irc_max_steps": 0,
        },
    )

    assert summary["status"] == "completed_with_safety_warnings"
    assert summary["quality_status"] == "reactor_safety_flagged"
    assert summary["reactor"]["safety"]["n_flagged_steps"] == 2
    assert summary["validation"]["status"] == "completed"
    saved = json.loads((tmp_path / "reactor_validation_workflow_summary.json").read_text())
    assert saved["quality_status"] == "reactor_safety_flagged"


def test_run_reactor_validation_workflow_reuses_reactive_indices_for_validation_topology(tmp_path):
    atoms = Atoms(
        "Cu2H2",
        positions=[
            [0.0, 0.0, 0.0],
            [2.4, 0.0, 0.0],
            [0.0, 0.0, 3.0],
            [0.74, 0.0, 3.0],
        ],
    )
    atoms.calc = HarmonicOriginCalculator()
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
        integrator=ScriptedIntegrator(
            [
                [
                    [0.0, 0.0, 0.0],
                    [2.4, 0.0, 0.0],
                    [0.0, 0.0, 3.0],
                    [0.74, 0.0, 3.0],
                ],
                [
                    [0.0, 0.0, 0.0],
                    [2.4, 0.0, 0.0],
                    [0.0, 0.0, 3.0],
                    [3.0, 0.0, 3.0],
                ],
            ]
        ),
        reference_manager=manager,
        output_dir=tmp_path,
        trajectory_interval=1,
        log_interval=1,
        topology_min_persistence_steps=1,
        reactive_atom_indices=[2, 3],
    )

    summary = run_reactor_validation_workflow(
        driver,
        steps=2,
        validation_calc_factory=HarmonicOriginCalculator,
        output_dir=tmp_path,
        validation_kwargs={
            "endpoint_max_steps": 0,
            "neb_n_images": 3,
            "neb_max_steps": 0,
            "ts_max_steps": 0,
            "irc_max_steps": 0,
        },
    )

    assert summary["validation"]["parameters"]["topology_atom_indices"] == [2, 3]


def test_run_reactor_validation_workflow_skipped_validation_has_topology_counts(tmp_path):
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.70, 0.0, 0.0]])
    atoms.calc = HarmonicOriginCalculator()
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
        integrator=ScriptedIntegrator([atoms.get_positions()]),
        reference_manager=manager,
        output_dir=tmp_path,
        trajectory_interval=1,
        log_interval=1,
        topology_min_persistence_steps=2,
    )

    summary = run_reactor_validation_workflow(
        driver,
        steps=1,
        validation_calc_factory=HarmonicOriginCalculator,
        output_dir=tmp_path,
    )

    assert summary["validation"]["status"] == "skipped_no_events"
    assert summary["validation"]["n_topology_persistent_events"] == 0
    assert summary["validation"]["n_relaxed_common_product_basin_events"] == 0
    assert summary["validation"]["n_relaxed_same_topology_events"] == 0
    assert summary["validation"]["n_relaxed_ts_bracketing_candidate_events"] == 0
    assert summary["validation"]["n_unrelaxed_topology_persistent_events"] == 0
