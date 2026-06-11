# NanoReactor 生产使用说明

日期：2026-05-20

实测证据和参数扫描记录见 [production_evidence_zh.md](production_evidence_zh.md)。

## 当前能力

当前实现是一个可接入任意 ASE calculator 的 CREST-like NanoReactor 原型。它已经支持：

- 小分子/团簇体系。
- 周期性体系，RMSD reference-list bias 可启用 PBC/MIC unwrap。
- 周期/表面体系可用 reactive atom selection，把基底和反应区分开。
- 周期/表面体系可冻结指定原子；frozen atoms 不参与 MD 位移/速度演化。
- 任意 ASE calculator 后端。
- MACE OMat-0-small：`/root/.cache/mace/mace-omat-0-small.model`。
- `mace_les` 环境下 CUDA + `float32` + `enable_cueq=false`。
- logfermi spherical wall。
- RMSD reference-list MTD。
- reference add/prune/filter。
- topology event detection。
- 带持久化过滤的 topology event detection。
- 只从初始结构和已确认 topology event 提取 bond-graph product。
- reaction graph 输出。
- DFT/NEB/TS/IRC validation handoff queue。
- validation event before/after endpoint relaxation。
- 去 bias/wall product relaxation。
- safety/OOD monitor：最大力、最短距离、温度、wall energy、非有限数值。
- 可选 committee/disagreement OOD monitor：energy/force disagreement 可进入 safety 和 active-learning candidate。

## 运行环境

优先使用：

```bash
/root/miniforge3/envs/mace_les/bin/python
```

沙盒内 `torch.cuda.is_available()` 可能为 False；真实运行需要在可见 GPU 的 runtime 下执行。已验证真实 runtime 可用 `cuda`、`float32` 和 cached OMat-0-small 模型。

建议设置：

```bash
export MPLCONFIGDIR=/tmp/mplconfig
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
```

## 小分子 MACE NanoReactor

从采样到验证可以直接用完整 workflow 命令：

```bash
env MPLCONFIGDIR=/tmp/mplconfig TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
/root/miniforge3/envs/mace_les/bin/python scripts/run_reactor_validation_workflow.py \
  examples/water_dimer.xyz \
  --output-dir runs/water-mace-workflow \
  --backend mace \
  --mace-model /root/.cache/mace/mace-omat-0-small.model \
  --device cuda \
  --dtype float32 \
  --steps 20 \
  --timestep-fs 0.1 \
  --temperature-K 300 \
  --wall-radius-A 6.0 \
  --wall-temperature-K 300 \
  --rmsd-kpush-eV 0.02 \
  --rmsd-alpha-A-inv2 1.0 \
  --reference-dump-interval-fs 0.1 \
  --reference-rmsd-min-A 0.00001 \
  --topology-min-persistence-fs 20 \
  --trajectory-interval 1 \
  --log-interval 1 \
  --endpoint-max-steps 20 \
  --neb-n-images 7 \
  --neb-max-steps 0 \
  --ts-max-steps 200 \
  --irc-max-steps 200 \
  --seed 2
```

该命令会先写出普通 NanoReactor artifacts；如果 `event_frames.xyz` 中有 topology events，会继续写出 validation pipeline artifacts，并最终生成：

```text
reactor_validation_workflow_summary.json
validation_pipeline_summary.json
```

如果没有检测到持久化 topology event，`validation_pipeline_summary.json` 会标记 `skipped_no_events`，采样 artifacts 仍然完整可查。如果采样阶段触发 safety monitor，例如温度、最大力、最短距离或 wall energy 超阈值，`reactor_validation_workflow_summary.json` 会把顶层 `status` 标成 `completed_with_safety_warnings`，并把 `quality_status` 标成 `reactor_safety_flagged`。这种 run 可以用于压力测试和触发候选事件，但不能直接作为物理可信反应机理。

也可以只运行采样阶段：

```bash
env MPLCONFIGDIR=/tmp/mplconfig TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
/root/miniforge3/envs/mace_les/bin/python scripts/run_nanoreactor.py \
  examples/water_dimer.xyz \
  --output-dir runs/water-mace-cuda-5step \
  --backend mace \
  --mace-model /root/.cache/mace/mace-omat-0-small.model \
  --device cuda \
  --dtype float32 \
  --steps 5 \
  --timestep-fs 0.1 \
  --temperature-K 300 \
  --wall-radius-A 6.0 \
  --wall-temperature-K 300 \
  --rmsd-kpush-eV 0.02 \
  --rmsd-alpha-A-inv2 1.0 \
  --reference-dump-interval-fs 0.1 \
  --reference-rmsd-min-A 0.00001 \
  --topology-min-persistence-fs 20 \
  --trajectory-interval 1 \
  --log-interval 1 \
  --seed 2
```

已验证输出目录：

```text
runs/water-mace-cuda-5step/
```

关键 artifacts：

```text
run_manifest.json
run_summary.json
bias.csv
safety.csv
safety_summary.json
traj.xyz
refs.xyz
events.json
products.csv
products.xyz
fragments.csv
fragments.xyz
reaction_graph.json
validation_queue.csv
validation_queue.json
event_frames.xyz
final.xyz
```

## 周期体系 MACE NanoReactor

```bash
env MPLCONFIGDIR=/tmp/mplconfig TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
/root/miniforge3/envs/mace_les/bin/python scripts/run_nanoreactor.py \
  examples/cu_periodic.xyz \
  --output-dir runs/cu-mace-frozen-selection-smoke \
  --backend mace \
  --mace-model /root/.cache/mace/mace-omat-0-small.model \
  --device cuda \
  --dtype float32 \
  --steps 2 \
  --timestep-fs 0.1 \
  --temperature-K 100 \
  --wall-radius-A 6.0 \
  --wall-temperature-K 300 \
  --rmsd-kpush-eV 0.01 \
  --rmsd-alpha-A-inv2 1.0 \
  --use-pbc-for-rmsd \
  --reactive-atom-indices 1 \
  --frozen-atom-indices 0 \
  --reference-dump-interval-fs 0.1 \
  --reference-rmsd-min-A 0.00001 \
  --topology-min-persistence-fs 20 \
  --trajectory-interval 1 \
  --log-interval 1 \
  --seed 45
```

已验证输出目录：

```text
runs/cu-mace-frozen-selection-smoke/
```

该 run 的 manifest 记录：

```text
model_path = /root/.cache/mace/mace-omat-0-small.model
device = cuda
dtype = float32
enable_cueq = false
use_pbc = true
reactive_atom_indices = [1]
frozen_atom_indices = [0]
```

## 产物去 bias 优化

NanoReactor trajectory 只生成 candidate。候选 product 必须去掉 wall 和 RMSD bias 后重新优化。

```bash
env MPLCONFIGDIR=/tmp/mplconfig TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
/root/miniforge3/envs/mace_les/bin/python scripts/relax_products.py \
  runs/water-mace-cuda-5step/products.xyz \
  --output-dir runs/water-mace-cuda-5step \
  --fragments-xyz runs/water-mace-cuda-5step/fragments.xyz \
  --backend mace \
  --mace-model /root/.cache/mace/mace-omat-0-small.model \
  --device cuda \
  --dtype float32 \
  --fmax 0.1 \
  --max-steps 1
```

输出：

```text
products_relaxed.csv
products_relaxed.xyz
fragments_relaxed.csv
fragments_relaxed.xyz
```

## 参数解释

`rmsd-kpush-eV` 是单个 RMSD Gaussian 的总高度，单位 eV。对 CREST-like nanoreactor 更推荐用 `--rmsd-kpush-Eh-per-atom` 表达每个 RMSD 参与原子的 Gaussian 强度，代码会自动换算：

```text
kpush_eV = rmsd_kpush_Eh_per_atom * N_RMSD * 27.211386
```

这里 `N_RMSD` 是实际参与 RMSD CV 的原子数：优先使用 `--rmsd-atom-indices`，否则使用 `--reactive-atom-indices`，再否则使用全体系原子数。例如 C6H6 全 12 个原子参与 RMSD 时，`--rmsd-kpush-Eh-per-atom 0.02` 会得到 `0.02 * 12 Eh = 6.5307 eV`，而不是除以 12。若同时给出 `--rmsd-kpush-eV` 和 `--rmsd-kpush-Eh-per-atom`，后者覆盖前者。

生产中不要直接把 CREST 示例的 `0.96 Eh` 作为任意体系默认值搬过来；对 MLIP 和小体系建议优先以 `0.02-0.04 Eh per RMSD atom` 做低温参数扫描，并用 safety monitor 过滤失败轨迹。

`rmsd-alpha-A-inv2` 控制 RMSD Gaussian 宽度。`1 Bohr^-2` 约为 `3.571 A^-2`。小体系短 smoke 可用更宽的 `1.0 A^-2`，正式 reactive run 再扫描。

`rmsd-damping-kappa` 控制每个新加入 RMSD Gaussian 的平滑打开，默认 `0.03`。代码对每个 hill 使用：

```text
f(k) = 2 / (1 + exp(-kappa * k)) - 1 = tanh(0.5 * kappa * k)
```

这里 `k` 是该 Gaussian 加入后经过的 MD step 数；新加入时 `k=0`，该 hill 的实际贡献为 0，随后逐步接近完整 `kpush`。这只 damping 新 hill，不会把已有历史 hills 一起归零。`md.log` 会写出 `steps_since_last_gaussian`、`rmsd_damping_factor`、`rmsd_bias_energy_eV` 和 `undamped_rmsd_bias_energy_eV`，可直接用来检查加 bias 后的平滑过程。如果需要关闭 damping，可设 `--rmsd-damping-kappa 0`。

RMSD bias 默认启用 fragment-partition-aware reference matching 和 fragment-internal RMSD。每个 reference 会保存当时的 connected components；当前结构只和相同 fragment partition 的 references 比较。单个 connected molecule 内的成键重排仍会共享同一个 RMSD history，不会清零；只有真正裂解成新的 fragments 或 fragments 重新合并时才切换 reference bucket。若当前结构有多个 connected components，每个 fragment 独立做 Kabsch alignment 并按片段原子数加权合成 RMSD；fragment 之间的相对 COM 平移和整体相对转动不进入 CV。`bias.csv`/`md.log` 会记录 `matched_topology_refs`、`total_refs` 和 `fragment_count`。

如需复现旧的 whole-system RMSD 行为，可显式关闭：

```bash
--no-rmsd-topology-aware --no-rmsd-fragment-internal
```

`wall-temperature-K` 控制 logfermi wall 强度。默认 `wall-center=origin` 接近 xTB/CREST 行为，输入结构应先放在原点附近。也可以显式设置 `--wall-center com`，此时 wall 会以参与 wall 的原子子集的 COM 为中心；在 PBC 体系中，COM wall 会先用 MIC unwrap 该子集，避免跨周期边界的反应团簇被 wrapped 坐标误判成远离 wall center。

`temperature-K` 和 `friction-ps-inv` 控制 MD 的 Langevin 热浴。积分器每步会按 `exp(-friction * dt)` 阻尼动量，并加入满足 fluctuation-dissipation 的随机动量噪声；这意味着有限温、有限摩擦的零力体系不会被单纯阻尼冷却到 0 K。无 frozen atoms 时，报告温度会扣除整体 COM 平动；有 frozen atoms 时，则只按 mobile atoms 的动能自由度计算。`seed` 会固定随机热浴序列，便于复现实验。

`--use-pbc-for-rmsd` 只控制 RMSD reference-list bias 的 PBC/MIC unwrap。calculator 本身的 PBC 由 ASE `Atoms.pbc/cell` 决定。

`topology-min-persistence-fs` 控制成键/断键事件必须连续保持多久才会进入 `events.json`、`products.csv` 和 validation queue。默认 `20 fs` 用于过滤高温碰撞和热振动导致的一帧假事件；做极短 smoke test 时可以显式调小。

`reference-dump-interval-fs` 和 `reference-rmsd-min-A` 控制 RMSD-MTD reference list 的追加频率和最小新颖度。默认 topology event 会强制追加 reference，即使还没到 dump interval 或 RMSD 变化较小；这有助于把已观察到的反应拓扑附近也加入排斥历史。如果只希望 reference list 严格按时间/RMSD 条件更新，可以在采样、campaign 或一键 workflow 脚本里加 `--no-reference-force-topology-changes`。

`--reactive-atom-indices` 是周期/表面体系的关键参数。它用 0-based atom index 指定反应区；默认会同时作用于 wall、RMSD reference-list、topology event detection 和 product extraction。这样 slab/bulk 基底不会被当作反应产物写进 `products.csv`。如果需要更细控制，可以用 `--wall-atom-indices` 和 `--rmsd-atom-indices` 分别覆盖 wall 与 RMSD bias 的 atom subset。

`--frozen-atom-indices` 用 0-based atom index 指定 MD 中固定不动的原子。初始化和积分时这些原子的 momenta 会保持为 0，positions 不会随 Langevin step 更新；temperature 和 safety monitor 只按 mobile atoms 的动能自由度计算，不会把 frozen substrate 的自由度算进温度分母。对 slab/bulk 或表面反应，常见用法是把深层基底原子放进 frozen list，同时只把 adsorbate、表面活性位或局部反应区放进 `--reactive-atom-indices`。注意 frozen atoms 仍保留在 ASE calculator 的全体系势能和力计算里；它们只是不会被 NanoReactor 积分器移动，也不会因为 reactive selection 被自动写入产物。

MLIP 生产运行建议打开 OOD/active-learning 监控。单模型 MACE run 会在 `safety.csv` 里写出 `energy_disagreement_eV=0` 和 `force_disagreement_eV_A=0`；如果 Python API 使用 `CommitteePotentialAdapter` 包装多个 ASE calculator，driver 会把 committee 的 energy/force disagreement 写入 `bias.csv` 和 `safety.csv`，并可通过阈值触发 `active_learning_candidates.xyz`：

```bash
--monitor-max-energy-disagreement-eV 0.5 \
--monitor-max-force-disagreement-eV-A 1.0
```

这些阈值不是普适物理常数，应按模型族、体系和温度扫描校准。被 disagreement 标记的结构应进入 DFT single point / active learning 队列，而不是直接作为可信反应结论。

## 当前物理边界

NanoReactor 结果是 candidate generator，不是反应动力学或自由能结论。生产结论必须经过：

1. 去 bias/wall relaxation。
2. graph/product dedup。
3. 高等级 single point 或 DFT relaxation。
4. 对关键事件做 NEB/TS/IRC。

当前实现已经覆盖 1、2、关键事件 before/after endpoint relaxation、NEB path 构建/可选优化、TS candidate 提取、TS single-point audit、基于 ASE dimer 的 TS refinement attempt，以及基于 NEB tangent 的 IRC-style connectivity probe。这里的 dimer refinement 和 connectivity probe 是 MLIP/ASE 级别的生产筛选；正式机理结论仍建议用高等级 TS refinement 和质量加权 IRC 复核。

## 关键事件验证交接

每次通过持久化过滤的 topology event 会写入一个 validation queue，方便后续接 DFT single point、endpoint relaxation、NEB、TS refinement 和 IRC：

```text
validation_queue.csv   # 事件表，默认 status=pending
validation_queue.json  # 同一批事件的结构化记录
event_frames.xyz       # 每个 event 的 before/after frame
```

`validation_queue.csv` 包含 `event_id`、formed/broken bonds、before/after frame index、事件步数、时间和能量字段。事件还记录 `pending_since_step` 和 `persistence_steps`，用于追溯它不是单帧抖动。`event_frames.xyz` 中连续两帧对应同一个 event 的 before/after 结构；这些结构仍来自带 bias/wall 的 NanoReactor 轨迹，只能作为验证工作流入口，不能直接作为最终反应路径结论。

`before_endpoint_source` 记录 before endpoint 的来源。当前 driver 会优先使用该 topology graph 已访问过的低能稳定代表帧作为 before endpoint，字段值为 `stable_topology_representative`；如果没有历史代表帧，才退回到 `previous_frame`。这比直接用拓扑切换前一帧更适合 TS/NEB handoff，因为切换前一帧常常已经在过渡区域附近，去 bias relaxation 后容易和 after endpoint 落到同一个 basin。

生产中优先使用一键 validation pipeline，从 `event_frames.xyz` 直接生成 endpoint relaxation、NEB、TS refinement attempt、IRC-style connectivity probe、TS candidate 和 audit queue：

```bash
env MPLCONFIGDIR=/tmp/mplconfig TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
/root/miniforge3/envs/mace_les/bin/python scripts/run_validation_pipeline.py \
  runs/water-emt-persistence-2step/event_frames.xyz \
  --output-dir runs/water-emt-persistence-2step \
  --backend mace \
  --mace-model /root/.cache/mace/mace-omat-0-small.model \
  --device cuda \
  --dtype float32 \
  --endpoint-fmax 0.1 \
  --endpoint-max-steps 20 \
  --neb-n-images 7 \
  --neb-max-steps 0 \
  --ts-displacement-A 0.01 \
  --ts-fmax 0.05 \
  --ts-max-steps 200 \
  --irc-displacement-A 0.05 \
  --irc-endpoint-match-tolerance-A 0.5 \
  --irc-fmax 0.05 \
  --irc-max-steps 200 \
  --audit-max-candidate-fmax-eV-A 5.0 \
  --topology-atom-indices 2,3
```

输出：

```text
validation_endpoints.csv
validation_endpoints.json
validation_endpoints.xyz
validation_topology_check.csv
validation_topology_check.json
validation_neb_summary.csv
validation_neb_summary.json
validation_neb_paths.xyz
validation_ts_refined.csv
validation_ts_refined.json
validation_ts_refined.xyz
validation_irc_probe.csv
validation_irc_probe.json
validation_irc_probe.xyz
validation_ts_candidates.csv
validation_ts_candidates.json
validation_ts_candidates.xyz
validation_ts_refinement_queue.csv
validation_ts_refinement_queue.json
validation_ts_refinement_queue.xyz
validation_pipeline_summary.json
products_validated.csv          # 一键 workflow 额外生成，给 product 表回写 validation 分类
```

`validation_pipeline_summary.json` 记录每个阶段的 event/candidate 数量、关键参数和预期 artifact 名单。需要调试某个阶段时，也可以按下面的单步脚本分段运行。

`validation_topology_check.csv` 会在 endpoint relaxation 后重新构建 before/after bond graph。`topology_persistent` 表示去 bias relaxation 后 before/after 拓扑差异仍存在，可作为后续 TS/NEB 的优先事件；`relaxed_to_after_topology` 表示两个 relaxed endpoints 都落到原始 after 拓扑，通常说明 NanoReactor 找到了稳定产物 basin，但原始 before endpoint 在去 bias 后也会下坡到产物；`relaxed_to_before_topology` 表示事件回到反应物/原始 before basin；`relaxed_to_common_new_topology` 表示两端落到同一个新的第三方拓扑；`relaxed_same_topology` 表示没有可归因的持久拓扑变化，通常应降级为热扰动/可逆候选。对 slab、表面和周期体系，validation topology check 应使用和采样阶段一致的反应区；一键 `run_reactor_validation_workflow.py` 会默认把 `--reactive-atom-indices` 传给 validation 的 `topology_atom_indices`。如果单独运行 `run_validation_pipeline.py`，需要显式设置 `--topology-atom-indices`，否则会比较全体系 bond graph，可能把非反应区/基底的 relaxation 变化误判为持久反应拓扑变化。

`products_validated.csv` 保留 `products.csv` 的 product 行，同时追加：

```text
validated_events
validation_statuses
n_topology_persistent_observations
n_relaxed_common_product_basin_observations
```

它通过 product 首次出现的 `first_step/first_time_fs` 与 validation queue 的 `step/time_fs` 对齐，再把 `validation_topology_check.csv` 的 relaxed-topology classification 写回 product 层。单个 run 看 `products_validated.csv`，多 replica campaign 看 `campaign_products.csv`。

也可以先只对 event endpoint 做去 bias/wall relaxation：

```bash
env MPLCONFIGDIR=/tmp/mplconfig TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
/root/miniforge3/envs/mace_les/bin/python scripts/relax_validation_events.py \
  runs/water-emt-persistence-2step/event_frames.xyz \
  --output-dir runs/water-emt-persistence-2step \
  --backend mace \
  --mace-model /root/.cache/mace/mace-omat-0-small.model \
  --device cuda \
  --dtype float32 \
  --fmax 0.1 \
  --max-steps 20
```

`validation_endpoints.csv` 按 event 汇总 relaxed before/after energy、endpoint fmax 和 `delta_relaxed_after_minus_before_eV`。`validation_endpoints.xyz` 中每个 event 仍是连续两帧：`before_relaxed`、`after_relaxed`，可作为 NEB/string/TS workflow 的输入端点。

可以继续生成 NEB/string 初始路径，或者用 ASE NEB 做轻量优化：

```bash
env MPLCONFIGDIR=/tmp/mplconfig TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
/root/miniforge3/envs/mace_les/bin/python scripts/run_validation_neb.py \
  runs/water-emt-persistence-2step/validation_endpoints.xyz \
  --output-dir runs/water-emt-persistence-2step \
  --backend mace \
  --mace-model /root/.cache/mace/mace-omat-0-small.model \
  --device cuda \
  --dtype float32 \
  --n-images 7 \
  --max-steps 0
```

`--max-steps 0` 只生成插值路径并打 MACE 能量/力；设为正数时会用 ASE `NEB + FIRE` 优化中间图像，`--climb` 可打开 climbing-image NEB。MACE CLI 会复用同一个 calculator，并在 NEB 中启用 shared-calculator 兼容路径，避免每张 image 重复加载模型。输出：

```text
validation_neb_summary.csv
validation_neb_summary.json
validation_neb_paths.xyz
```

`validation_neb_summary.csv` 包含每个 event 的 `barrier_forward_eV`、`barrier_reverse_eV`、最大路径能量和最大 endpoint/image fmax。这里仍是 MLIP/ASE 级别的候选路径；正式机理结论还需要 TS refinement 和 IRC。

可以直接用 NEB 最高能图像和路径切线作为初猜，调用 ASE dimer 做 TS refinement attempt：

```bash
env MPLCONFIGDIR=/tmp/mplconfig TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
/root/miniforge3/envs/mace_les/bin/python scripts/refine_ts_from_neb.py \
  runs/water-emt-persistence-2step/validation_neb_paths.xyz \
  --output-dir runs/water-emt-persistence-2step \
  --backend mace \
  --mace-model /root/.cache/mace/mace-omat-0-small.model \
  --device cuda \
  --dtype float32 \
  --displacement-A 0.01 \
  --fmax 0.05 \
  --max-steps 200
```

输出：

```text
validation_ts_refined.csv
validation_ts_refined.json
validation_ts_refined.xyz
```

`validation_ts_refined.csv` 会记录 `source_neb_image_index`、refined energy/fmax、dimer curvature 和 `status`。`ts_refined` 表示 real-force fmax 已达到阈值且 dimer curvature 为负；`ts_refinement_incomplete` 表示候选仍需更多 NEB/TS 优化或更高等级方法复核。

可以从 NEB 最高能候选沿路径切线正反小位移，并在无 NanoReactor bias/wall 的势能面上做下降优化，得到一个 IRC-style connectivity probe：

```bash
env MPLCONFIGDIR=/tmp/mplconfig TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
/root/miniforge3/envs/mace_les/bin/python scripts/probe_irc_connectivity.py \
  runs/water-emt-persistence-2step/validation_neb_paths.xyz \
  --output-dir runs/water-emt-persistence-2step \
  --backend mace \
  --mace-model /root/.cache/mace/mace-omat-0-small.model \
  --device cuda \
  --dtype float32 \
  --displacement-A 0.05 \
  --endpoint-match-tolerance-A 0.5 \
  --fmax 0.05 \
  --max-steps 200
```

输出：

```text
validation_irc_probe.csv
validation_irc_probe.json
validation_irc_probe.xyz
```

`validation_irc_probe.csv` 会记录每个 event 的 `connectivity`。`minus_initial_plus_final` 表示负向分支接近 NEB 初端、正向分支接近 NEB 末端；`minus_final_plus_initial` 表示方向相反；`same_basin` 表示两侧落入同一端点盆地；`unresolved` 表示在给定阈值内没有解析出端点连接。这一步是生产筛选和 TS/IRC handoff，不应替代正式 TS 优化和质量加权 IRC。

从 NEB path 中提取每个 event 的最高能图像作为 TS refinement 候选：

```bash
/root/miniforge3/envs/mace_les/bin/python scripts/extract_ts_candidates.py \
  runs/water-emt-persistence-2step/validation_neb_paths.xyz \
  --output-dir runs/water-emt-persistence-2step
```

输出：

```text
validation_ts_candidates.csv
validation_ts_candidates.json
validation_ts_candidates.xyz
```

这些结构只是 TS refinement 的初始猜测，不是已经收敛的 saddle point。`validation_ts_candidates.csv` 会记录来源 event、NEB image index、候选能量、候选 fmax 和粗略 forward/reverse barrier，便于后续接 DFT/MLIP TS 优化与 IRC。

可以进一步对 TS candidates 做 single-point audit 并生成 TS refinement queue：

```bash
env MPLCONFIGDIR=/tmp/mplconfig TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
/root/miniforge3/envs/mace_les/bin/python scripts/audit_ts_candidates.py \
  runs/water-emt-persistence-2step/validation_ts_candidates.xyz \
  --output-dir runs/water-emt-persistence-2step \
  --backend mace \
  --mace-model /root/.cache/mace/mace-omat-0-small.model \
  --device cuda \
  --dtype float32 \
  --max-candidate-fmax-eV-A 5.0
```

输出：

```text
validation_ts_refinement_queue.csv
validation_ts_refinement_queue.json
validation_ts_refinement_queue.xyz
```

`validation_ts_refinement_queue.csv` 会重新计算 TS candidate 的 unbiased energy/fmax，按 barrier 和 fmax 排序，并标记 `queued_for_ts_refinement` 或 `needs_neb_refinement`。这一步仍不等价于 TS optimization；它的作用是把可进入 TS refinement/IRC 的候选和需要先改进 NEB path 的候选分开。

## 多 replica campaign

生产探索建议使用多条短轨迹，而不是只跑一条长轨迹。可以用 campaign runner 自动创建 `replica_*/` 子目录，并聚合产品；加 `--with-validation` 时，每个 replica 会继续执行 endpoint relaxation、NEB、TS refinement attempt、IRC-style connectivity probe 和 TS candidate audit，再聚合 validation 分类计数：

```bash
env MPLCONFIGDIR=/tmp/mplconfig TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
/root/miniforge3/envs/mace_les/bin/python scripts/run_campaign.py \
  examples/water_dimer.xyz \
  --output-dir runs/water-mace-campaign \
  --replicas 4 \
  --backend mace \
  --mace-model /root/.cache/mace/mace-omat-0-small.model \
  --device cuda \
  --dtype float32 \
  --steps 20 \
  --timestep-fs 0.1 \
  --temperature-K 300 \
  --wall-radius-A 6.0 \
  --wall-temperature-K 300 \
  --rmsd-kpush-eV 0.02 \
  --rmsd-alpha-A-inv2 1.0 \
  --reference-dump-interval-fs 0.1 \
  --reference-rmsd-min-A 0.00001 \
  --topology-min-persistence-fs 20 \
  --trajectory-interval 5 \
  --log-interval 1 \
  --with-validation \
  --endpoint-max-steps 10 \
  --neb-n-images 3 \
  --neb-max-steps 2 \
  --ts-max-steps 5 \
  --irc-max-steps 10 \
  --seed-start 10
```

campaign 输出：

```text
campaign_summary.json
campaign_products.csv
campaign_validation_queue.csv
campaign_validation_queue.json
replica_000/
replica_001/
...
```

`campaign_summary.json` 会汇总 replica 数、unique products、validation queue events、safety-flagged steps，并在 `--with-validation` 或已存在 per-run validation summaries 时聚合：

```text
n_topology_persistent_events
n_relaxed_common_product_basin_events
n_relaxed_same_topology_events
n_relaxed_ts_bracketing_candidate_events
n_unrelaxed_topology_persistent_events
```

`n_topology_persistent_events` 只表示 endpoint pair 的 relaxed-topology check 仍有 before/after 拓扑差异。生产筛选 TS-bracketing 时优先看更严格的 `n_relaxed_ts_bracketing_candidate_events`：它要求 topology persistent，且 endpoint relaxation 实际运行过、两端 relaxed force 都达到 `endpoint_fmax` 阈值。`n_unrelaxed_topology_persistent_events` 用于标记 smoke/快速验证中 `endpoint_max_steps=0` 产生的 persistent 事件，这类事件不能直接当成 TS-bracketing 证据。

`campaign_products.csv` 还会把 per-run `validation_queue.csv` 和 `validation_topology_check.csv` 回写到 unique product 层。新增字段包括：

```text
validated_events
validation_statuses
n_topology_persistent_observations
n_relaxed_common_product_basin_observations
```

这里的关联规则是：同一个 run 中 product 的 `first_step/first_time_fs` 与 validation event 的 `step/time_fs` 对齐后，把该 event 的 relaxed-topology classification 聚合到对应 product。这样可以直接从 `campaign_products.csv` 区分“被验证为稳定产物 basin 的 product”和“只在高温/bias 轨迹中短暂出现的拓扑状态”。

不加 `--with-validation` 时，`run_campaign.py` 只执行采样和 queue 聚合；这种模式适合先做大规模轻量筛选，再对选中的 `replica_*/event_frames.xyz` 单独运行 validation pipeline。
