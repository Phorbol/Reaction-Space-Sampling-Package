# NanoReactor MACE 生产证据记录

日期：2026-05-20

本文件记录当前实现用 `/root/.cache/mace/mace-omat-0-small.model`、`cuda`、`float32`、`mace_les` 环境跑出的关键证据。结论不是“所有参数都可信”，而是明确区分三类结果：

1. workflow 是否能从采样走到 validation artifacts；
2. 采样阶段是否被 safety monitor 标记；
3. topology event 在去 bias endpoint relaxation 后是否仍保持拓扑差异。

## 当前实现 smoke 证据

以下 smoke 在加入每步 Langevin 随机热浴噪声后重新运行，代表当前代码路径，而不是早期只有阻尼的旧积分器行为。

### 小分子 MACE/cuda/fp32 smoke

目录：

```text
runs/water-mace-current-langevin-comtemp-smoke/
```

manifest 关键项：

```text
model_path = /root/.cache/mace/mace-omat-0-small.model
device = cuda
dtype = float32
enable_cueq = false
integrator = LangevinIntegrator
temperature_K = 300
friction_ps_inv = 10
```

结果：

```text
steps = 2
status = completed
n_events = 0
n_products = 1
n_refs = 3
n_flagged_steps = 0
max_temperature_K = 236.4972123981004
max_force_eV_A = 1.516433004258428
min_pair_distance_A = 0.9463609345437218
max_wall_energy_eV = 8.92874130356521e-11
```

### 周期体系 MACE/cuda/fp32 smoke

目录：

```text
runs/cu-mace-current-langevin-dof-smoke/
```

manifest 关键项：

```text
model_path = /root/.cache/mace/mace-omat-0-small.model
device = cuda
dtype = float32
enable_cueq = false
pbc = [true, true, true]
use_pbc_for_rmsd = true
reactive_atom_indices = [1]
frozen_atom_indices = [0]
```

结果：

```text
steps = 2
status = completed
n_events = 0
n_products = 1
n_refs = 1
n_flagged_steps = 0
max_temperature_K = 27.95701307873483
max_force_eV_A = 0.0001124239576864778
min_pair_distance_A = 3.4639426539911002
max_wall_energy_eV = 6.378243632843989e-09
```

### 周期体系 COM-wall MACE/cuda/fp32 smoke

目录：

```text
runs/cu-mace-current-pbc-comwall-smoke/
```

manifest 关键项：

```text
model_path = /root/.cache/mace/mace-omat-0-small.model
device = cuda
dtype = float32
enable_cueq = false
pbc = [true, true, true]
wall_center = com
use_pbc_for_rmsd = true
```

结果：

```text
steps = 4
status = completed
quality_status = ok
n_events = 0
n_products = 1
n_refs = 4
n_flagged_steps = 0
max_temperature_K = 54.04930426975373
max_force_eV_A = 0.00173796006911799
min_pair_distance_A = 3.4620984369058028
max_wall_energy_eV = 2.5670607707799373e-05
```

解释：这个 run 覆盖了 PBC、MACE `cuda/fp32`、COM-centered logfermi wall、PBC RMSD reference-list 和一键 workflow 的 no-event validation skip 路径。当前 COM wall 会先对参与 wall 的 atom subset 做 MIC unwrap，再计算 COM 和半径，避免跨周期边界的局部团簇产生虚假 wall energy。

### PBC cross-boundary COM-wall 压力测试

目录：

```text
runs/h2-pbc-mace-current-comwall-smoke/
```

该 run 用两个跨周期边界的 H 原子验证 COM wall 的 MIC unwrap。`bias.csv` 中 `wall_energy_eV` 从 `0.00448977484994063` 到 `0.054267338895278225`，说明 wall 没有把 wrapped 坐标误判成半个盒子的半径。这个 run 同时触发了 `topology_persistent` 事件，但由于 `max_temperature_K = 382094.21154852444`、`n_flagged_steps = 4`，只能作为数值压力测试和非 production-safe 反例，不作为可信机理证据。

## 当前实现 one-command workflow 证据

下面的 run 使用当前积分器、当前温度定义和当前 validation handoff 逻辑，从 NanoReactor 采样直接走到 endpoint relaxation、NEB、TS refinement attempt、IRC-style connectivity probe、TS candidate 和 audit queue。

目录：

```text
runs/water-mace-current-workflow-event-scan-a/
```

采样参数摘要：

```text
system = examples/water_dimer.xyz
steps = 60
timestep_fs = 0.1
temperature_K = 3000
friction_ps_inv = 10
wall_radius_A = 3.1
wall_temperature_K = 1500
rmsd_kpush_eV = 2.0
rmsd_alpha_A_inv2 = 1.3
topology_min_persistence_fs = 0.2
```

采样结果：

```text
status = completed
quality_status = ok
n_events = 1
n_products = 2
n_refs = 30
n_flagged_steps = 0
max_temperature_K = 7857.109823814833
max_force_eV_A = 6.802240582014988
min_pair_distance_A = 0.8734939085034276
max_wall_energy_eV = 0.02125324950420712
```

validation 结果：

```text
endpoint_max_steps = 10
neb_max_steps = 2
ts_max_steps = 5
irc_max_steps = 10
n_endpoint_events = 1
n_neb_events = 1
n_ts_refined_events = 1
n_irc_probe_events = 1
n_ts_candidates = 1
n_ts_audit_records = 1
n_topology_persistent_events = 0
n_relaxed_common_product_basin_events = 0
n_relaxed_same_topology_events = 0
```

解释：这个 run 证明当前代码路径下 MACE/fp32/cuda one-command workflow 可以在 safety-clean 条件下产生 topology event 并完整生成 validation artifacts。重新分类后的 `validation_topology_check.csv` 显示该事件为 `relaxed_to_before_topology`，即采样中发生的断键事件在去 bias endpoint relaxation 后回到原始 before basin；它不是稳定新产物通道。

## 当前实现稳定产物 basin 证据

目录：

```text
runs/h2-mace-current-workflow-form-bond-cool-b/
```

采样参数摘要：

```text
system = examples/h2_pair_far.xyz
steps = 200
timestep_fs = 0.05
temperature_K = 300
friction_ps_inv = 50
wall_radius_A = 2.5
wall_temperature_K = 300
rmsd_kpush_eV = 0.02
rmsd_alpha_A_inv2 = 1.0
topology_min_persistence_fs = 0.2
```

采样结果：

```text
status = completed
quality_status = ok
n_events = 2
n_products = 2
n_refs = 30
n_flagged_steps = 0
max_temperature_K = 9639.482618105503
max_force_eV_A = 13.467397411269612
min_pair_distance_A = 0.5562882956931146
max_wall_energy_eV = 4.288216985099757e-07
```

validation 结果：

```text
endpoint_max_steps = 50
neb_max_steps = 2
ts_max_steps = 5
irc_max_steps = 10
n_endpoint_events = 2
n_neb_events = 2
n_ts_refined_events = 2
n_irc_probe_events = 2
n_ts_candidates = 2
n_ts_audit_records = 2
n_topology_persistent_events = 0
n_relaxed_common_product_basin_events = 1
n_relaxed_same_topology_events = 0
n_relaxed_ts_bracketing_candidate_events = 0
n_unrelaxed_topology_persistent_events = 0
```

解释：这个 run 证明当前代码路径下 NanoReactor 可以从非键 H,H 初态发现稳定 H2 产物 basin。`event_0000` 是 `relaxed_to_after_topology`，原始事件形成 H-H 键，两个 relaxed endpoints 都落到 H2 拓扑；`event_0001` 是 `relaxed_to_before_topology`，断键事件去 bias 后回到 H2 basin。它是 product discovery 的正例，但不是两端都保持不同拓扑的 TS-bracketing 事件，所以 `n_topology_persistent_events` 仍为 0。

当前 `products_validated.csv` 中的 H2 product 行已经直接回写该验证结论：

```text
product_0001
validation_statuses = relaxed_to_after_topology
validated_events = event_0000
n_relaxed_common_product_basin_observations = 1
```

### 当前实现 H2 persistent targeted scan

目录：

```text
runs/h2-mace-current-persistent-targeted-scan-aggregate/
runs/h2-mace-current-persistent-targeted-scan-strong-aggregate/
```

这两轮扫描从接近平衡 H2 出发，使用 PBC、COM wall、MACE OMat small `cuda/fp32`、`endpoint_max_steps=20/50` 的非零 endpoint relaxation，目标是寻找 safety-clean 的断键后 `topology_persistent` 事件。

温和扫描聚合结果：

```text
n_runs = 3
n_validation_events = 8
n_flagged_steps = 0
n_topology_persistent_events = 0
n_relaxed_common_product_basin_events = 3
n_relaxed_ts_bracketing_candidate_events = 0
max_force_eV_A <= 2.524444215733099
max_temperature_K <= 719.148981481794
```

强 push 扫描聚合结果：

```text
n_runs = 3
n_validation_events = 10
n_flagged_steps = 0
n_topology_persistent_events = 0
n_relaxed_common_product_basin_events = 5
n_relaxed_ts_bracketing_candidate_events = 0
max_force_eV_A <= 1.6848409690794675
max_temperature_K <= 1514.5088152551807
```

解释：这 6 个 run 都是 safety-clean，并且都完整走到 validation artifacts；但断键/成键事件在 endpoint relaxation 后均回到 H2 basin 或稳定产物 basin，没有形成两个 relaxed endpoints 保持不同拓扑的 TS-bracketing candidate。这个结果支持当前判断：H2 toy system 是 product discovery 正例，但不是合适的 MACE OMat small TS-bracketing 正例。

### 当前实现 H3 exchange targeted scan

目录：

```text
runs/h3-mace-current-exchange-basin-endpoint-scan-aggregate/
```

这轮扫描使用 H3 bond-exchange toy system，目标是测试多个固定-index H-H 成键拓扑之间的切换是否能形成 TS-bracketing candidate。该 run 使用 PBC、COM wall、MACE OMat small `cuda/fp32`，并启用了 topology basin representative endpoint handoff；`validation_queue.csv` 中 `before_endpoint_source=stable_topology_representative`。

聚合结果：

```text
n_runs = 3
n_unique_products = 3
n_validation_events = 20
n_flagged_steps = 0
n_topology_persistent_events = 0
n_relaxed_common_product_basin_events = 11
n_relaxed_ts_bracketing_candidate_events = 0
max_force_eV_A <= 4.425717281263897
max_temperature_K <= 3027.4111517845304
```

解释：H3 能在 safety-clean 条件下产生更多 topology events 和 product-basin transitions，但 endpoint relaxation 后仍未形成两个不同 relaxed topology endpoints。`exchange-b/validation_queue.csv` 确认 before endpoint 已来自 `stable_topology_representative`，所以这不是简单的“切换前一帧太靠近 TS”问题，而更可能是 MACE OMat small 对这个 H-only toy system 的 relaxed basin 拓扑不适合作为 TS-bracketing 正例。

### 当前实现金属/PBC product-discovery 与严格 TS-bracketing 正例

目录：

```text
runs/cu2-mace-current-form-tempered-scan-aggregate/
runs/cu2-mace-current-form-tempered-scan/tempered-b/
runs/cu2-mace-current-form-tempered-margin-rep-b/
runs/cu2-mace-current-form-tempered-margin-rep-aggregate/
```

这轮扫描从 PBC 下的远距 unbonded Cu2 出发，用 COM-centered logfermi wall 做温和 confinement，测试 NanoReactor 是否能在金属/PBC toy system 上发现成键产物。`tempered-b` 是当前金属/PBC product-discovery 正例；`cu2-mace-current-form-tempered-margin-rep-b` 在 topology-stability-margin representative handoff 后，给出了当前第一个 safety-clean 的严格 TS-bracketing proof-of-capability。

`tempered-b` 结果：

```text
status = completed
quality_status = ok
n_events = 1
n_products = 2
n_flagged_steps = 0
max_temperature_K = 2161.3824655463272
max_force_eV_A = 3.073841514640142
max_wall_energy_eV = 5.688609499999643
min_pair_distance_A = 3.6650054890707535
n_relaxed_common_product_basin_events = 1
n_relaxed_ts_bracketing_candidate_events = 0
```

`products_validated.csv` 中的 Cu2 product 行：

```text
product_0001
formula = Cu2
fragments = Cu2
first_step = 7112
first_time_fs = 142.24
validation_statuses = relaxed_to_after_topology
n_relaxed_common_product_basin_observations = 1
```

解释：这个 run 证明当前 NanoReactor 不只在 H-only 小分子上有效，也能在 PBC + MACE OMat small `cuda/fp32` + 金属元素体系中通过 confinement 发现稳定成键 product basin，并完整写出 product、event、validation 和 campaign 聚合 artifacts。它本身仍不是 TS-bracketing 正例；严格 TS-bracketing 计数为 0。

`cu2-mace-current-form-tempered-margin-rep-b` 结果：

```text
status = completed
quality_status = ok
steps = 8000
n_events = 1
n_products = 2
n_refs = 14
n_flagged_steps = 0
max_temperature_K = 2161.3824655463272
max_force_eV_A = 3.073841514640142
max_wall_energy_eV = 5.688609499999643
min_pair_distance_A = 3.6650054890707535
n_endpoint_events = 1
n_neb_events = 1
n_ts_refined_events = 1
n_irc_probe_events = 1
n_ts_candidates = 1
n_ts_audit_records = 1
n_topology_persistent_events = 1
n_relaxed_ts_bracketing_candidate_events = 1
n_unrelaxed_topology_persistent_events = 0
```

`validation_queue.csv` 记录：

```text
event_id = event_0000
formed = [[0, 1]]
step = 7112
time_fs = 142.24
before_endpoint_source = stable_topology_representative
persistence_steps = 25
```

原始 event frames 与 relaxed endpoints 的 Cu-Cu MIC 距离：

```text
event before = 4.999963850384239 A, edges = []
event after  = 3.8240498674431467 A, edges = [(0, 1)]
relaxed before = 4.999963850384239 A, edges = []
relaxed after  = 2.2002980250313104 A, edges = [(0, 1)]
```

endpoint relaxation 结果：

```text
relaxed_before_fmax_eV_A = 0.02227923646569252
relaxed_after_fmax_eV_A = 0.06476747989654541
target_fmax_eV_A = 0.1
relaxed_before_energy_eV = -1.2063242197036743
relaxed_after_energy_eV = -3.0538201332092285
delta_relaxed_after_minus_before_eV = -1.8474959135055542
```

`validation_topology_check.csv` 记录：

```text
event_0000
status = topology_persistent
topology_persistent = True
formed_after_relaxation = [[0, 1]]
n_bonds_before_relaxation = 0
n_bonds_after_relaxation = 1
```

`products_validated.csv` 中的 Cu2 product 行：

```text
product_0001
formula = Cu2
fragments = Cu2
first_step = 7112
first_time_fs = 142.24
validation_statuses = topology_persistent
n_topology_persistent_observations = 1
```

解释：这个 run 是当前最严格的闭环正例。它同时满足 PBC、MACE OMat small `cuda/fp32`、COM wall、RMSD reference-list MTD、safety-clean、非零 endpoint relaxation、两端 relaxed fmax 达标，以及 relaxed before/after topology 仍保持无键/成键差异。因此它可以作为当前实现“能生成 TS-bracketing handoff candidate”的 proof-of-capability。它仍然是 Cu2 toy system，不等价于真实复杂反应机理的最终证据；后续真实体系仍应做更高等级 NEB/TS/IRC 复核。

## 当前最佳安全事件案例

注意：下面的 event-scan 案例用于保留早期 workflow/validation artifacts 和安全过滤逻辑的历史对照；它是在早期积分器行为下生成的。当前实现的主要闭环证据应以上一节 `water-mace-current-workflow-event-scan-a` 为准。

目录：

```text
runs/water-mace-workflow-event-scan-mid-b/
runs/water-mace-workflow-event-scan-mid-b-validation-opt2/
```

采样参数摘要：

```text
system = examples/water_dimer.xyz
steps = 60
timestep_fs = 0.1
temperature_K = 3000
friction_ps_inv = 10
wall_radius_A = 3.1
wall_temperature_K = 1500
rmsd_kpush_eV = 2.0
rmsd_alpha_A_inv2 = 1.3
topology_min_persistence_fs = 0.2
```

采样结果：

```text
status = completed
quality_status = ok
n_events = 2
n_products = 3
n_flagged_steps = 0
max_temperature_K = 6447.316854573223
max_force_eV_A = 8.381183505589105
min_pair_distance_A = 0.8527127897187576
```

带非零优化步的 validation rerun：

```text
endpoint_max_steps = 10
neb_max_steps = 2
ts_max_steps = 5
irc_max_steps = 10
n_endpoint_events = 2
n_neb_events = 2
n_ts_refined_events = 2
n_irc_probe_events = 2
n_ts_candidates = 2
n_ts_audit_records = 2
n_topology_persistent_events = 0
n_relaxed_same_topology_events = 2
```

解释：这个 run 证明 MACE/fp32/cuda workflow 可以在 safety-clean 条件下产生 topology events 并完整走完 validation pipeline。但 `validation_topology_check.csv` 显示两个事件在去 bias endpoint relaxation 后都变成 `relaxed_same_topology`，所以它们应解释为可逆热扰动/构型事件，不是稳定新产物通道。

## 参数扫描摘要

### 当前实现扫描

| run | system | status | n_events | n_products | n_flagged_steps | max T / K | max F / eV/A | min pair / A | validation outcome |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `water-mace-current-workflow-event-scan-a` | water dimer | `completed` | 1 | 2 | 0 | 7857.11 | 6.80 | 0.873 | 0 persistent, 0 product-basin, 1 relaxed-to-before |
| `h2-mace-current-workflow-form-bond-cool-b` | H + H | `completed` | 2 | 2 | 0 | 9639.48 | 13.47 | 0.556 | 0 persistent, 1 product-basin H2, 1 relaxed-to-before |
| `h2-mace-current-workflow-form-bond-mild-a` | H + H | `completed_with_safety_warnings` | 3 | 2 | 16 | 10389.43 | 16.01 | 0.526 | not production-safe; 0 persistent |
| `h2o2-mace-current-workflow-rearrange-cool-a` | H2O2 | `completed` | 0 | 1 | 0 | 1743.00 | 5.05 | 0.897 | no events |
| `h2o2-mace-current-workflow-rearrange-reactive-b` | H2O2 | `completed` | 0 | 1 | 0 | 6494.75 | 8.26 | 0.874 | no events |
| `ch4h-mace-current-workflow-abstraction-cool-a` | CH4 + H | `completed` | 0 | 1 | 0 | 2450.19 | 7.74 | 0.985 | no events |
| `ch4h-mace-current-workflow-abstraction-reactive-b` | CH4 + H | `completed` | 0 | 1 | 0 | 2423.87 | 8.99 | 0.932 | no events |

聚合目录：

```text
runs/current-mace-workflow-scan-aggregate/
```

当前实现扫描聚合结果：

```text
n_runs = 6
n_unique_products = 6
n_validation_events = 3
n_flagged_steps = 0
n_topology_persistent_events = 0
n_relaxed_common_product_basin_events = 1
n_relaxed_same_topology_events = 0
```

重新聚合后的 `campaign_products.csv` 已包含 validation 回写字段。当前 H2 产物行：

```text
campaign_product_0003
formula = H2
validated_events = h2-mace-current-workflow-form-bond-cool-b:event_0000
validation_statuses = relaxed_to_after_topology
n_topology_persistent_observations = 0
n_relaxed_common_product_basin_observations = 1
```

### 当前实现 campaign-with-validation 正例

目录：

```text
runs/h2-mace-current-campaign-with-validation-product-basin/
```

该 run 使用 `scripts/run_campaign.py --with-validation`、`replicas=2`、MACE OMat small `cuda/fp32`，用于验证 campaign CLI 可以直接执行多 replica sampling-to-validation，并聚合 product-basin 分类字段。

结果：

```text
n_replicas = 2
n_runs = 2
n_unique_products = 2
n_validation_events = 4
n_flagged_steps = 0
n_topology_persistent_events = 0
n_relaxed_common_product_basin_events = 2
n_relaxed_same_topology_events = 0
replica_000.validation.status = completed
replica_001.validation.status = completed
```

### 历史扫描

| run | system | status | n_events | n_products | n_flagged_steps | max T / K | max F / eV/A | min pair / A | relaxed topology |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `water-mace-workflow-event-scan-mild-a` | water dimer | `completed` | 0 | 1 | 0 | 3880.49 | 5.51 | 0.884 | no events |
| `water-mace-workflow-event-scan-mid-a` | water dimer | `completed_with_safety_warnings` | 4 | 5 | 22 | 101156.27 | 89.36 | 0.329 | not production-safe |
| `water-mace-workflow-event-scan-mid-b` | water dimer | `completed` | 2 | 3 | 0 | 6447.32 | 8.38 | 0.853 | 0 persistent, 2 same-topology after validation |
| `h2-mace-workflow-form-bond-a` | H + H | `completed_with_safety_warnings` | 4 | 2 | 22 | 15105.25 | 22.11 | 0.477 | 0 persistent, 4 same-topology |
| `h2o2-mace-workflow-persistent-scan-a` | H2O2 | `completed` | 0 | 1 | 0 | 5565.57 | 5.18 | 0.919 | no events |
| `h2o2-mace-workflow-persistent-scan-b` | H2O2 | `completed_with_safety_warnings` | 0 | 1 | 3 | 12124.95 | 10.72 | 0.837 | no events |
| `ch4h-mace-workflow-persistent-scan-a` | CH4 + H | `completed_with_safety_warnings` | 5 | 6 | 64 | 67247.72 | 12.00 | 0.705 | 0 persistent, 5 same-topology |

补充校正：`bond_edges()` 的 H 参与键默认 cutoff 已从 `1.15` 调整到 `1.25`，使平衡 H2 的 0.74 A 键长可被正确识别。用新 cutoff 对 `runs/h2-mace-workflow-form-bond-a/validation_endpoints.xyz` 做只读 recheck 后，4 个 relaxed endpoint 事件仍全部是 `relaxed_same_topology`，且 before/after 均含 1 条 H-H 键；该校正不改变上表的生产判断，但避免把 relaxed H2 误判为无键结构。

## Production 判断

当前实现已经具备：

- 任意 ASE calculator 接入；
- MACE OMat small `cuda/fp32` 实测；
- 小分子和周期体系 smoke；
- RMSD reference-list bias；
- logfermi wall；
- reactive/frozen atom selection；
- safety/OOD logging；
- product/event extraction；
- one-command sampling-to-validation workflow；
- endpoint relaxation、relaxed topology check、NEB、TS refinement attempt、IRC-style connectivity probe、TS candidate audit artifacts；
- validation topology check 可继承反应区 atom subset，周期/表面体系不会默认用全体系基底拓扑判定 reaction persistence。
- 在 PBC + MACE OMat small `cuda/fp32` + Cu2 toy system 上找到 safety-clean 且 `n_relaxed_ts_bracketing_candidate_events = 1` 的严格 TS-bracketing handoff candidate。

当前仍需谨慎的边界：

- Cu2 是 proof-of-capability toy system，不能替代真实复杂反应体系的 DFT/TS/IRC 机理验证；
- H2/H3 仍是 product-basin 正例或负例扫描，不适合作为 MACE OMat small 严格 TS-bracketing 正例；
- `validation_ts_refined.csv` 和 `validation_irc_probe.csv` 是 ASE/MLIP 级别的生产筛选 artifact，不应直接当作已发表级 saddle point/IRC 结论。

因此，现阶段生产建议是：

1. 用 `quality_status=ok` 过滤掉 safety-flagged 采样；
2. 用 `validation_topology_check.csv` 区分 `topology_persistent`、`relaxed_to_after_topology`、`relaxed_to_before_topology` 和 `relaxed_same_topology`；
3. 把 `relaxed_to_after_topology` / `relaxed_to_common_new_topology` 作为 product discovery 正例收进产物库，但不要直接当作 TS-bracketing 路径；
4. 只把 `n_relaxed_ts_bracketing_candidate_events > 0`，且 barrier/TS/IRC probe 合理的事件送入更高等级 DFT/TS/IRC；`endpoint_max_steps=0` 的 `topology_persistent` 只能算 smoke 结果；
5. 对 water dimer 这类弱束缚体系，当前 safety-clean 事件多为回到 before basin 的可逆扰动，不应当解释为稳定反应。
