# ASE-NanoReactor

**CREST-like NanoReactor for reaction discovery using ASE calculator backends.**

A biased molecular dynamics engine that drives chemical systems away from already-visited configurations using a confining wall potential and RMSD-reference-list metadynamics (MTD), generating candidate reaction events, products, and transition states.

> ⚠️ **NanoReactor is a candidate generator, not a free-energy or kinetics tool.** All MD-trajectory products must be re-optimized without bias/wall and validated via endpoint relaxation, NEB, TS refinement, and IRC connectivity probing before being treated as reliable reaction mechanisms.

---

## Installation

```bash
# Requirements: Python ≥ 3.10, ASE, NumPy
pip install ase numpy

# Optional: MACE MLIP backend
pip install mace-torch cuequivariance-torch

# Install nano-reactor
git clone https://github.com/Phorbol/Reaction-Space-Sampling-Package.git
cd Reaction-Space-Sampling-Package
git checkout nanoreactor
pip install -e .
```

### MACE Backend Setup

```bash
# Download OMat-0-small universal model (~68 MB)
mkdir -p ~/.cache/mace
wget -O ~/.cache/mace/mace-omat-0-small.model \
  https://github.com/ACEsuit/mace-mp/releases/download/mace_omat_0/mace-omat-0-small.model

# Recommended environment variables
export MPLCONFIGDIR=/tmp/mplconfig
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
```

---

## Quick Start

### Small Molecule (e.g., water dimer)

```bash
python scripts/run_nanoreactor.py \
  examples/water_dimer.xyz \
  --output-dir runs/water-md \
  --backend mace \
  --mace-model /root/.cache/mace/mace-omat-0-small.model \
  --device cuda --dtype float32 \
  --steps 500 --timestep-fs 0.5 --temperature-K 300 \
  --wall-radius-A 6.0 --wall-center origin \
  --wall-temperature-K 300 \
  --rmsd-kpush-Eh-per-atom 0.02 \
  --rmsd-alpha-A-inv2 1.0 \
  --reference-dump-interval-fs 500.0 \
  --seed 42
```

### Periodic System (e.g., AlGaN bulk, MOF, surface slab)

```bash
python scripts/run_nanoreactor.py \
  input.cif \
  --output-dir runs/periodic-md \
  --backend mace \
  --mace-model /root/.cache/mace/mace-omat-0-small.model \
  --device cuda --dtype float32 --enable-cueq \
  --steps 20000 --timestep-fs 0.5 --temperature-K 300 \
  --wall-center com --wall-radius-A 35.0 --wall-temperature-K 300 \
  --use-pbc-for-rmsd \
  --rmsd-kpush-Eh-per-atom 0.005 \
  --rmsd-alpha-A-inv2 1.0 \
  --no-rmsd-topology-aware --no-rmsd-fragment-internal \
  --reference-dump-interval-fs 1000.0 --reference-rmsd-min-A 0.0 \
  --trajectory-interval 20 --log-interval 20 \
  --seed 42
```

### One-Command Workflow (Sampling → Validation)

```bash
python scripts/run_reactor_validation_workflow.py \
  examples/water_dimer.xyz \
  --output-dir runs/water-full \
  --backend mace --mace-model /root/.cache/mace/mace-omat-0-small.model \
  --device cuda --dtype float32 \
  --steps 200 --timestep-fs 0.1 --temperature-K 300 \
  --wall-radius-A 6.0 --wall-temperature-K 300 \
  --rmsd-kpush-eV 0.02 --rmsd-alpha-A-inv2 1.0 \
  --reference-dump-interval-fs 0.1 --reference-rmsd-min-A 0.00001 \
  --topology-min-persistence-fs 20 \
  --endpoint-max-steps 20 --neb-n-images 7 --neb-max-steps 0 \
  --ts-max-steps 200 --irc-max-steps 200 \
  --seed 2
```

### Multi-Replica Campaign

```bash
python scripts/run_campaign.py \
  examples/water_dimer.xyz \
  --output-dir runs/campaign \
  --replicas 4 \
  --backend mace --mace-model /root/.cache/mace/mace-omat-0-small.model \
  --device cuda --dtype float32 \
  --steps 200 --timestep-fs 0.1 --temperature-K 300 \
  --wall-radius-A 6.0 --wall-temperature-K 300 \
  --rmsd-kpush-eV 0.02 --rmsd-alpha-A-inv2 1.0 \
  --with-validation \
  --seed-start 10
```

---

## Full Parameter Reference

### MD Parameters

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| `steps` | `--steps` | 1000 | Number of MD steps |
| `timestep_fs` | `--timestep-fs` | 0.5 | Timestep in femtoseconds |
| `temperature_K` | `--temperature-K` | 800.0 | Langevin thermostat temperature (K) |
| `friction_ps_inv` | `--friction-ps-inv` | 10.0 | Langevin friction coefficient (ps⁻¹) |
| `seed` | `--seed` | 1 | Random seed for thermostat & reproducibility |

### Wall Confinement

The Log-Fermi spherical wall keeps atoms confined, analogous to CREST's confining potential.

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| `wall_radius_A` | `--wall-radius-A` | auto | Sphere radius (Å). Auto-computed from `density_g_cm3` if None |
| `density_g_cm3` | `--density-g-cm3` | 3.0 | Target density for auto wall radius |
| `wall_center` | `--wall-center` | `origin` | `origin` (fixed at 0,0,0) or `com` (center-of-mass tracking) |
| `wall_temperature_K` | `--wall-temperature-K` | 3000.0 | Wall steepness (K). Lower = softer wall |
| `wall_beta_A_inv` | `--wall-beta-A-inv` | 6.0 | Wall transition width parameter |

**Recommendations:**
- **Molecules/clusters**: `--wall-center origin` (place input at origin first)
- **Periodic systems**: `--wall-center com` (auto-unwraps cluster for PBC)
- **Bulk solids**: Use large radius (e.g., 35 Å) or low density to avoid constraining

### RMSD Reference-List Bias (Core Metadynamics)

The primary bias that drives the system away from visited configurations by depositing Gaussian hills in RMSD space.

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| `rmsd_kpush_eV` | `--rmsd-kpush-eV` | 1.0 | Gaussian hill height (eV) |
| `rmsd_kpush_Eh_per_atom` | `--rmsd-kpush-Eh-per-atom` | None | Per-atom height (Hartree). **Recommended**: converts to `value × N_atoms × 27.211 eV` |
| `rmsd_alpha_A_inv2` | `--rmsd-alpha-A-inv2` | 3.571 | Gaussian width (Å⁻²). 3.571 ≈ 1 Bohr⁻² |
| `rmsd_max_refs` | `--rmsd-max-refs` | 30 | Max reference structures (FIFO pruning) |
| `rmsd_damping_kappa` | `--rmsd-damping-kappa` | 0.03 | Smooth ramp for new Gaussians: `tanh(0.5 × κ × age_steps)` |
| `rmsd_mode` | `--rmsd-mode` | `fragment-topology` | RMSD matching mode |
| `rmsd_topology_aware` | `--no-rmsd-topology-aware` | True | Only match refs with same fragment partition |
| `rmsd_fragment_internal` | `--no-rmsd-fragment-internal` | True | Fragment-internal RMSD vs whole-system |

**⚠️ Critical Recommendations:**

| System Type | `rmsd_alpha_A_inv2` | `rmsd_topology_aware` | `rmsd_fragment_internal` | kpush per atom |
|-------------|---------------------|----------------------|-------------------------|----------------|
| **Small molecules** (≤20 atoms) | 1.0–3.57 | **ON** (default) | **ON** (default) | 0.02–0.04 Eh |
| **Bulk / periodic solids** | **1.0** | **OFF** | **OFF** | 0.001–0.01 Eh |
| **Surface / slab** | **1.0** | **OFF** | **OFF** | 0.005–0.02 Eh |

> **Why?** `alpha=3.571` kills bias beyond ~1.5 Å RMSD (`exp(-3.571×1.5²) ≈ 3×10⁻⁴`). Bulk systems easily exceed this with thermal motion + bias push, causing bias collapse. `alpha=1.0` survives to ~3 Å (`exp(-1.0×3²) ≈ 10⁻⁴`).
>
> Fragment-aware matching is designed for molecules that break into fragments. For bulk solids, thermal bond breaking creates spurious fragment partitions that reset bias history.

### Reference Management

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| `reference_dump_interval_fs` | `--reference-dump-interval-fs` | 500.0 | Min time between Gaussian additions (fs) |
| `reference_rmsd_min_A` | `--reference-rmsd-min-A` | 0.3 | Min RMSD novelty for new reference |
| `reference_force_topology_changes` | `--no-reference-force-topology-changes` | True | Force reference on topology events |

### Atom Selection (Critical for Periodic/Surface Systems)

| Parameter | CLI Flag | Description |
|-----------|----------|-------------|
| `reactive_atom_indices` | `--reactive-atom-indices` | Comma-separated 0-based indices for reactive region. Also sets defaults for wall, RMSD, topology, products |
| `wall_atom_indices` | `--wall-atom-indices` | Override wall atom subset |
| `rmsd_atom_indices` | `--rmsd-atom-indices` | Override RMSD bias atom subset |
| `frozen_atom_indices` | `--frozen-atom-indices` | Atoms held fixed during MD (e.g., deep substrate layers) |

**Example** (surface slab: 1 adsorbate + 99 substrate atoms):
```bash
--reactive-atom-indices 0     # only adsorbate participates in wall/bias/topology
--frozen-atom-indices $(seq -s, 50 99)   # freeze deep layers
```

### Periodic Boundary Conditions

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| `use_pbc_for_rmsd` | `--use-pbc-for-rmsd` | False | Enable minimum-image convention for RMSD bias unwrap |

PBC is determined by the input structure's `cell` and `pbc` in ASE. The `--use-pbc-for-rmsd` flag additionally enables MIC unwrap for RMSD calculations. The COM-centered wall automatically uses MIC unwrap when PBC is active.

### Safety Monitor

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| `monitor_max_force_eV_A` | `--monitor-max-force-eV-A` | 50.0 | Max allowed force component |
| `monitor_min_pair_distance_A` | `--monitor-min-pair-distance-A` | 0.35 | Min allowed atom pair distance |
| `monitor_max_temperature_K` | `--monitor-max-temperature-K` | 10000.0 | Max allowed temperature |
| `monitor_max_wall_energy_eV` | `--monitor-max-wall-energy-eV` | 20.0 | Max wall energy before flagging |
| `monitor_max_energy_disagreement_eV` | `--monitor-max-energy-disagreement-eV` | ∞ | Committee energy disagreement threshold |
| `monitor_max_force_disagreement_eV_A` | `--monitor-max-force-disagreement-eV-A` | ∞ | Committee force disagreement threshold |

### Topology & Event Detection

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| `topology_min_persistence_fs` | `--topology-min-persistence-fs` | 20.0 | Min persistence time for bond topology changes (fs) |

### Output Control

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| `trajectory_interval` | `--trajectory-interval` | 10 | Write trajectory every N steps |
| `log_interval` | `--log-interval` | 10 | Log every N steps |
| `md_log_debug` | `--md-log-debug` | False | Write md.log every step |

---

## Output Files

| File | Description |
|------|-------------|
| `run_manifest.json` | Full configuration record |
| `run_summary.json` | Summary statistics |
| `traj.xyz` | Full MD trajectory (ASE-extended XYZ) |
| `refs.xyz` | RMSD reference structures |
| `bias.csv` | Per-log-interval: energies, temperature, bias, pair distances |
| `md.log` | Per-step: key=value detailed log |
| `safety.csv` / `safety_summary.json` | Safety monitor output |
| `events.json` | Detected topology events |
| `products.csv` / `products.xyz` | Detected products with graph signatures |
| `fragments.csv` / `fragments.xyz` | Fragment decomposition |
| `reaction_graph.json` | Product connectivity graph |
| `validation_queue.csv` / `validation_queue.json` | Events queued for validation |
| `event_frames.xyz` | Before/after snapshots for each event |
| `final.xyz` | Final structure |

---

## Validation Pipeline

The validation pipeline runs **after** NanoReactor sampling to verify reaction candidates:

```
event_frames.xyz
  → Endpoint relaxation (de-biased)
  → Topology check (was the bond change persistent?)
  → NEB path construction + optimization
  → TS refinement (ASE Dimer)
  → IRC-style connectivity probe
  → TS candidate extraction + audit queue
```

**Single command:**
```bash
python scripts/run_validation_pipeline.py \
  runs/my-run/event_frames.xyz \
  --output-dir runs/my-run \
  --backend mace --mace-model /root/.cache/mace/mace-omat-0-small.model \
  --device cuda --dtype float32 \
  --endpoint-fmax 0.1 --endpoint-max-steps 50 \
  --neb-n-images 7 --neb-max-steps 50 \
  --ts-displacement-A 0.01 --ts-fmax 0.05 --ts-max-steps 200 \
  --irc-displacement-A 0.05 --irc-fmax 0.05 --irc-max-steps 200 \
  --topology-atom-indices 0,1,2
```

**Output classifications** (from `validation_topology_check.csv`):
- `topology_persistent`: before/after topology difference survived relaxation → **best TS/NEB candidates**
- `relaxed_to_after_topology`: both endpoints fell to product basin → stable product found
- `relaxed_to_before_topology`: event returned to reactant basin
- `relaxed_same_topology`: no persistent change → thermal noise

---

## MACE Feature PCA Analysis

Analyze trajectory structural diversity using MACE learned descriptors:

```python
from ase.io import read
from sklearn.decomposition import PCA
from nanoreactor.recipes import make_mace_calculator

calc = make_mace_calculator("mace-omat-0-small.model", device="cuda", default_dtype="float32", enable_cueq=True)

# Extract per-frame features
features = []
for atoms in read("traj.xyz", index=":"):
    desc = calc.get_descriptors(atoms, invariants_only=True, num_layers=-1)  # (n_atoms, 256)
    # Per-element mean pooling
    symbols = atoms.get_chemical_symbols()
    pooled = np.concatenate([desc[symbols==e].mean(0) for e in sorted(set(symbols))])
    features.append(pooled)

features = np.array(features)  # (n_frames, n_elements × 256)

# PCA
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
coords = PCA().fit_transform(StandardScaler().fit_transform(features))

# Plot PC1 vs PC2 colored by time
plt.scatter(coords[:,0], coords[:,1], c=range(len(features)), cmap="plasma")
```

See `pca_analysis.py` in the experimental runs for a complete implementation.

---

## Experimental Findings

### 1. RMSD Gaussian Width (`alpha`) Is Critical for Bulk Systems

| `alpha` (Å⁻²) | Effective range | Bulk suitability |
|---------------|-----------------|------------------|
| 3.571 (CREST default) | ~1.5 Å | ❌ Bias collapses in <100 fs |
| 1.0 (wide) | ~3.0 Å | ✅ Sustained bias throughout 10 ps |

**Data**: With `alpha=3.571`, RMSD bias drops from 52 eV → 0 eV in 40 fs for an 84-atom AlGaN system. With `alpha=1.0`, the bias remains active (>0.01 eV) for 74% of the trajectory vs 44%.

### 2. Fragment-Aware RMSD Harms Bulk/Periodic Systems

- Bulk solids at finite temperature experience frequent thermal bond breaking/formation
- Each fragment partition change resets the RMSD reference bucket
- Result: bias history effectively erased, system returns to explored regions
- **Recommendation**: Always use `--no-rmsd-topology-aware --no-rmsd-fragment-internal` for non-molecular systems

### 3. PBC Support Is Cluster-in-a-Box, Not True Bulk

- Atom positions are never folded back into the primary cell
- The confining wall (not PBC) keeps atoms together
- Minimum-image convention works for RMSD, topology, pair distances
- No Ewald summation, k-points, or barostat (handled by calculator)

### 4. MACE PCA Reveals Bias-Driven Exploration

| System | PC1 std | PC2 std | Exploration |
|--------|---------|---------|-------------|
| Unbiased MD (k=0) | 2.3 | 3.9 | Thermal equilibrium only |
| Mild bias (0.005 Eh/atom) | 10.8 | 14.4 | 4.7× more PC space |
| Strong bias (0.03 Eh/atom) | 6.9 | 10.2 | Distinct exploration axis |

---

## Python API

```python
from ase.io import read
from nanoreactor.recipes import NanoReactorConfig, build_nanoreactor, make_mace_calculator

# Setup
atoms = read("input.xyz")
atoms.calc = make_mace_calculator("mace-omat-0-small.model", device="cuda", default_dtype="float32")

config = NanoReactorConfig(
    output_dir="runs/my-run",
    steps=5000, timestep_fs=0.5, temperature_K=600,
    wall_radius_A=8.0, wall_center="origin", wall_temperature_K=3000,
    rmsd_kpush_Eh_per_atom=0.02, rmsd_alpha_A_inv2=1.0,
    rmsd_topology_aware=True,     # ON for molecules
    rmsd_fragment_internal=True,   # ON for molecules
    use_pbc_for_rmsd=False,
    reference_dump_interval_fs=500.0,
    trajectory_interval=20, log_interval=20,
    seed=42,
)

driver = build_nanoreactor(atoms, config)
summary = driver.run()  # returns dict with n_refs, n_events, n_products, safety stats
```

---

## Architecture

```
nanoreactor/
├── biases.py        # LogFermiSphereWall, RMSDReferenceListBias, SpectralCVReferenceListBias
├── campaign.py      # Multi-replica campaign runner
├── driver.py        # NanoReactorDriver — main MD loop
├── geometry.py      # Kabsch alignment, RMSD gradient, MIC unwrap, spectral CVs
├── integrators.py   # LangevinIntegrator (BAOAB-like thermostat)
├── monitor.py       # SafetyMonitor (OOD detection, force/temp/wall thresholds)
├── potentials.py    # ASEPotentialAdapter, CommitteePotentialAdapter
├── products.py      # ProductExtractor, graph signatures, fragment extraction
├── recipes.py       # NanoReactorConfig, build_nanoreactor(), make_mace_calculator()
├── references.py    # ReferenceManager, ReferenceCriteria
├── reporting.py     # Reporter (manifest, trajectories, bias.csv, md.log)
├── state.py         # ReactorState, PotentialResult, BiasResult dataclasses
├── topology.py      # Bond edge detection, EventDetector, connected components
├── validation.py    # Endpoint relaxation, NEB, TS, IRC pipeline
└── workflows.py     # run_reactor_validation_workflow()
scripts/             # CLI entry points
examples/            # Input structures (XYZ, CIF)
tests/               # pytest test suite
```

---

## References

- CREST (Conformer–Rotamer Ensemble Sampling Tool): [Grimme et al.](https://xtb-docs.readthedocs.io/)
- MACE (Multi Atomic Cluster Expansion): [Batatia et al.](https://github.com/ACEsuit/mace)
- NanoReactor: [Wang et al., *Nat. Chem.* 2014](https://doi.org/10.1038/nchem.2095)

---

## License

MIT
