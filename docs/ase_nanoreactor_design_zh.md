# 可接入任意 ASE Calculator 的 NanoReactor 设计

日期：2026-05-20

## 目标

实现一个 CREST/xTB nanoreactor 风格的反应发现引擎，但不绑定 xTB。第一版目标是让任意 `ase.calculators.calculator.Calculator` 都能作为物理势能后端接入，包括 TBLite/xTB、MACE、CHGNet、SevenNet、DFT socket、ORCA/CP2K ASE wrapper、LAMMPSlib 等。

这个 NanoReactor 不是自由能或速率模拟工具，而是 candidate generator：在受限空间中用 wall 和 RMSD-reference-list metadynamics 推动体系离开已访问构型，产生候选拓扑变化、产物和反应事件，再交给去 bias 优化、DFT/NEB/TS/IRC 管线验证。

## 外部依据

- CREST nanoreactor workaround 是三步：`crest --reactor --genpot --genmtd` 生成 `rcontrol`，`xtb --md --input rcontrol` 跑 MTD，`crest --reactor --fragopt` 从 `xtb.trj` 抽取、优化、排序 fragments/products。
- xTB `$metadyn` 的核心参数包括 `save`、`kpush`、`alp`、`atoms`，其中 RMSD 可限定 atom subset。
- CREST 文献中的 RMSD-MTD 是对动态 reference structure list 的 Cartesian RMSD Gaussian 求和，reference list 在模拟中追加 snapshots，而不是单一初始结构 RMSD 标量的普通 metadynamics。
- xTB wall 的 logfermi center 固定在原点；如果平台实现选择 COM-centered wall，能量和力必须包含 COM 依赖并保持一致。
- ASE PLUMED calculator 适合标准增强采样和 demo，但不应作为 CREST-like 动态 reference-list RMSD-MTD 的核心。

## 非目标

第一版不做这些：

- 不做严格自由能重构。
- 不声称 nanoreactor 轨迹给出真实动力学速率。
- 不做 permutation-invariant RMSD。
- 不做 batched Torch 多 replica。
- 不做完整 DFT/NEB/IRC 自动验证。
- 不依赖 PLUMED 实现动态 reference-list RMSD-MTD。

## 总体架构

```text
ASE Atoms + base calculator
        |
        v
ASEPotentialAdapter
        |
        v
NanoReactorDriver
  |-- Integrator
  |-- BiasTerm[]
  |     |-- LogFermiSphereWall
  |     |-- PolynomialSphereWall
  |     `-- RMSDReferenceListBias
  |-- ReferenceManager
  |-- TopologyAnalyzer
  |-- EventDetector
  `-- Reporter
        |
        v
traj.xyz / bias.csv / refs.xyz / events.json / run_manifest.json
```

核心原则：基础 calculator 只负责无 bias 的 `E_phys, F_phys`；NanoReactor driver 负责 wall、RMSD bias、reference 更新、事件检测、日志和轨迹。不要把 MTD 时间推进放进 ASE calculator 的 `calculate()`。

## 模块设计

### `ASEPotentialAdapter`

职责：

- 接收 `ase.Atoms`。
- 调用基础 calculator 一次，读取无 bias 的 energy/forces。
- 返回结构化结果。

接口草案：

```python
class ASEPotentialAdapter:
    def compute(self, atoms: Atoms) -> PotentialResult:
        ...
```

`PotentialResult` 至少包含：

```text
energy_eV
forces_eV_A
metadata
```

如果 calculator 支持额外量，可以可选记录：

```text
charges
stress
uncertainty
dipole
```

第一版 MD 只依赖 energy/forces。

### `BiasTerm`

所有 bias 统一接口：

```python
class BiasTerm:
    def energy_forces(self, atoms: Atoms, state: ReactorState) -> BiasResult:
        ...
```

`BiasResult` 包含：

```text
name
energy_eV
forces_eV_A
components
```

其中 `components` 用于日志，例如：

```text
wall_energy_eV
rmsd_bias_energy_eV
n_refs
min_rmsd_A
latest_ref_factor_eV
```

### `LogFermiSphereWall`

默认实现接近 xTB 的 logfermi wall：

```text
V = sum_A kB * T_wall * softplus(beta * (|r_A - O| - R))
```

第一版建议支持两种 center mode：

```text
origin
com
```

`origin` 对齐 xTB 行为，要求输入结构预处理到原点。`com` 对用户更友好，但必须用一致的 COM-centered energy/force 实现，不能 energy 减 COM、force 用绝对坐标。

实现约束：

- 用 `softplus` 和 `sigmoid` 避免 overflow。
- 默认单位：坐标 Å，能量 eV，force eV/Å，`beta` 为 Å^-1。
- PBC 下的 COM-centered wall 必须先对 wall atom subset 做 MIC unwrap，再计算 COM、半径和力；否则跨周期边界的局部反应团簇会被 wrapped 坐标错误地拉成半个盒子大小。
- 输出每步 wall energy，用于过滤坏帧。

### `RMSDReferenceListBias`

数学形式：

```text
V_mtd(R) = sum_i k_i * exp(-alpha_i * RMSD(R, R_i)^2)
```

第一版：

- 固定 atom mapping。
- 支持 atom subset。
- Kabsch optimal alignment。
- 可选 MIC unwrap，但默认非 PBC cluster 模式。
- FIFO reference cap。
- JAX 或 Torch autograd 计算 bias force；ASE MVP 可先用 JAX CPU。

不要在 bias 类里决定什么时候加 reference。bias 只保存 refs 并计算能量/力；新增、过滤、剪枝由 `ReferenceManager` 管。

### `ReferenceManager`

职责：

- 初始化时加入初始结构 reference。
- 每隔 `dump_interval_fs` 检查当前结构。
- 决定是否追加 reference。
- 剪枝 reference list。

第一版添加条件：

```text
min_rmsd_to_existing_refs >= rmsd_min_A
wall_energy_eV <= max_wall_energy_eV
min_pair_distance_A >= min_pair_distance_A
temperature_K <= max_temperature_K
```

可选强制添加：

```text
topology_changed == true
```

第一版剪枝：

```text
max_refs + FIFO
```

第二版再做 topology-aware FIFO 或 farthest-point coverage。

### `NanoReactorDriver`

driver 是唯一推进模拟时间和 MTD 状态的地方。

每步顺序：

```text
1. adapter.compute(atoms) -> E_phys, F_phys
2. sum bias.energy_forces(atoms, state) -> E_bias, F_bias
3. E_total = E_phys + E_bias
4. F_total = F_phys + F_bias
5. integrator.step(atoms, velocities, F_total)
6. update kinetic temperature
7. reference_manager.maybe_update(...)
8. topology/event detector maybe_update(...)
9. reporter.write(...)
```

重要约束：

- 日志不能触发新的 calculator evaluation。
- `get_potential_energy()` 不能隐式推进 MTD 时间。
- reference dump 以 driver step/time 为准。
- 每步的 `E_phys`、`E_bias`、`E_wall`、`E_total` 要分别记录。

### `Integrator`

第一版只实现 Langevin 或 BAOAB Langevin。

推荐默认：

```yaml
integrator:
  type: langevin
  timestep_fs: 0.5
  temperature_K: 800
  friction_ps_inv: 10
```

后续可加：

```text
VelocityVerlet
BAOAB
temperature schedule
replica launcher
```

### `TopologyAnalyzer` 和 `EventDetector`

第一版用 covalent radius neighbor graph：

```text
bond if distance < scale_ij * (r_cov_i + r_cov_j)
```

默认：

```yaml
bond_detection:
  scale_default: 1.25
  scale_hydrogen: 1.15
  scale_metal: 1.45
  persistence_steps: 5
```

事件定义：

```text
formed_edges = E_t - E_prev_stable
broken_edges = E_prev_stable - E_t
```

输出 `events.json`，包括：

```json
{
  "step": 1200,
  "time_fs": 600.0,
  "formed": [["C3", "O7"]],
  "broken": [["O7", "H12"]],
  "frame": "frames/frame_0001200.xyz",
  "energy_phys_eV": -123.4,
  "wall_energy_eV": 0.2,
  "rmsd_bias_energy_eV": 1.1
}
```

第一版只检测全体系 bond graph；表面/吸附物分区放到第二版。

### `Reporter`

必须输出可复现实验记录：

```text
run_manifest.json
traj.xyz
refs.xyz
bias.csv
events.json
final.xyz
```

`run_manifest.json` 记录：

```text
input structure hash
calculator type and parameters
wall parameters
rmsd bias parameters
integrator parameters
random seed
software versions where available
```

## 参数建议

MVP 默认值偏保守：

```yaml
wall:
  type: logfermi_sphere
  center: origin
  radius_A: auto_density
  density_g_cm3: 3.0
  temperature_K: 3000
  beta_A_inv: 6.0

rmsd_mtd:
  kpush_eV: 1.0
  alpha_A_inv2: 3.571
  dump_interval_fs: 500
  rmsd_min_A: 0.3
  max_refs: 30
  atom_indices: all

md:
  timestep_fs: 0.5
  temperature_K: 800
  friction_ps_inv: 10
  total_time_ps: 5
```

CREST nanoreactor 示例里的 `kpush=0.96 Eh` 约为 26.1 eV，`alpha=1 Bohr^-2` 约为 3.571 Å^-2。这个强度可以作为 violent preset，但不应作为任意 ASE/MLIP 默认值。

## MVP 验证标准

第一轮验证不追求发现新反应，只验证算法和工程行为。

### 单元测试

- Kabsch RMSD 对平移/旋转不变。
- RMSD 对结构扰动单调增加。
- RMSD bias force 与有限差分梯度一致。
- logfermi wall force 与有限差分梯度一致。
- ReferenceManager 按 `rmsd_min_A` 和 `max_refs` 正确添加/剪枝。
- Reporter 输出完整 manifest 和日志。

### 集成测试

体系：

```text
Ar2 or Ne cluster + EMT toy
water dimer + TBLite/GFN2-xTB if available
small organic pair + MACE or TBLite if available
```

检查：

```text
trajectory not NaN
energies finite
n_refs increases then capped
wall energy recorded
bias energy recorded
events.json valid
rerun with same seed reproducible within tolerance
```

### 对 CREST/xTB baseline 的比较

第一版只比较行为，不要求数值等同：

```text
same initial system
similar density/radius
same order-of-magnitude kpush/alpha presets
number of saved refs
topology event count
product/frame count
crash rate
```

## 风险和处理

### ASE calculator evaluation 被重复触发

处理：不要把 stateful bias 写进 calculator `calculate()`。driver 每步显式计算并缓存结果，日志只读缓存。

### RMSD alignment 梯度不稳定

处理：MVP 用小体系和有限差分测试；必要时对近简并 SVD 加 epsilon 或切换 quaternion/Kearsley 实现。

### fixed atom mapping 对多分子交换不鲁棒

处理：第一版记录限制。第二版做 fragment-wise RMSD 或同元素 Hungarian matching。

### MLIP OOD 结构导致假反应

处理：第一版只作为 candidate generator；记录 max force、min distance、异常配位。后续接 committee uncertainty 和 DFT audit。

### wall 制造非物理高压产物

处理：所有产物必须去 bias/wall 后重新优化。nanoreactor 输出只能标为 candidate。

## 推荐实现顺序

1. 创建包结构和配置 schema。
2. 实现 `ASEPotentialAdapter`、`BiasResult`、`ReactorState`。
3. 实现 stable `LogFermiSphereWall`。
4. 实现 Kabsch RMSD 和 `RMSDReferenceListBias`。
5. 实现 `ReferenceManager`。
6. 实现 `NanoReactorDriver` + Langevin。
7. 实现 `Reporter`。
8. 实现 topology/event detector。
9. 增加单元测试和一个 toy integration test。
10. 再接 TBLite/MACE 示例。

## 需要用户确认的设计选择

进入实现前建议确认三点：

1. MVP 首个 backend 是否以 TBLite/xTB 为主，还是直接以 MACE ASE calculator 为主。
2. wall 默认 center 使用 `origin` 还是 `com`。
3. 第一版是否需要 product fragment optimization，还是只到 `events.json + representative frames`。
