# Reaction-Space-Sampling-Package

## 概述
- 用 MACE 原子描述符与图论构建反应模式空间，进行降维聚类（L2/DBSCAN/HDBSCAN）去重与代表选择，并批量驱动 CCQN 过渡态搜索，衔接振动频率分析与 IRC（近似或真实）。
- 数据流：结构 → 描述符 → 键与组合 → 模式向量化 → 聚类 → 代表模式 → TS 搜索 → 频率 → IRC。

## 核心模块
- 生成与约束：[reaction_space/generators.py](reaction_space/generators.py)
  - ReactionCombinationGenerator：候选键与组合生成（支持 cutoff、combination_max、刚性组）
  - Constraints：刚性组（rigid_groups）
- 向量化：[reaction_space/vectorizers.py](reaction_space/vectorizers.py)
  - ModeVectorizer：sum/mean 聚合（组合中每条键累加两原子描述符）
- 聚类与等价类：
  - [reaction_space/clustering/l2.py](reaction_space/clustering/l2.py)：AtomClustererL2、ComboEquivalenceClassifier（L2 等价类代表）
  - [reaction_space/clustering/dbscan.py](reaction_space/clustering/dbscan.py)：DBSCANClassifier（簇质心代表）
  - [reaction_space/clustering/hdbscan.py](reaction_space/clustering/hdbscan.py)：HDBSCANClassifier（PCA + HDBSCAN）
- 可视化：[reaction_space/visualization.py](reaction_space/visualization.py)
  - ReactionSpaceVisualizer：反应空间/DBSCAN/HDBSCAN 的统一绘图接口
- 描述符与配置：
  - [reaction_space/descriptors.py](reaction_space/descriptors.py)：DescriptorProvider（device、cache、预计算）
  - [reaction_space/config.py](reaction_space/config.py)：ReactionSpaceConfig（cutoff、combination_max、min_cluster_size、min_samples、pca_components、l2_threshold）
- TS 与工作流：
  - [reaction_space/ts_runner.py](reaction_space/ts_runner.py)：ReactiveTSBatchRunner、TSConfig（批量 CCQN）
  - [reaction_space/vib.py](reaction_space/vib.py)：VibrationsAnalyzer（虚频模态）
  - [reaction_space/irc.py](reaction_space/irc.py)：IRCRunner（fake/true，支持 true_irc_provider 回调）
  - [reaction_space/workflow.py](reaction_space/workflow.py)：ReactionTSWorkflow（识别→TS→freq→IRC 编排）、WorkflowResult

## CLI 工具
- scripts/run_pipeline.py：识别与可视化最小管线
- scripts/run_ts_batch.py：批量 TS，支持 freq/IRC 与可选绘图
- scripts/run_workflow.py：完整工作流（识别→TS→freq→IRC），支持 L2 去重、JSON 保存/加载

## 依赖
- 必需：ase、numpy、scikit-learn、matplotlib
- 可选：mace-torch（描述符）、hdbscan（HDBSCAN 聚类）、sella（true IRC）

## 参数说明（主要 CLI）
- 通用
  - --work_dir：工作目录
  - --structure：结构文件（如 .cif/.xyz）
  - --mace_model：MACE 模型路径
  - --device：cpu/cuda
  - --cache_npy：描述符缓存 .npy 路径
- 识别阶段（run_pipeline/run_workflow/run_ts_batch）
  - --cutoff：键识别距离阈值
  - --combination_max：组合阶数上限（r=1..combination_max）
  - --min_cluster_size：HDBSCAN 最小簇大小
  - --min_samples：HDBSCAN 保守程度
  - --pca_components：PCA 降维维度
  - --l2_threshold：L2 等价类阈值（用于原子聚类）
  - --use_l2_dedup（仅 run_workflow）：在 HDBSCAN 前先做 L2 等价类代表抽取
  - --save_json（仅 run_workflow）：把识别阶段数据保存为 JSON（全集、候选、代表、labels、config）
  - --modes_json（仅 run_workflow）：从保存的 JSON 直接加载候选/代表模式（可跳过识别）
- TS 与后处理（run_ts_batch/run_workflow）
  - --max_modes：最多处理代表模式数
  - --ts_steps、--ts_fmax、--traj_prefix：CCQN 参数
  - --freq：是否做频率分析（1/0）
  - --fix_symbols：频率分析时固定元素（如 "Si,O"）
  - --mol_indices：分子原子索引（支持逗号与区间，如 \"1,2,5-8\"）
  - --surface_indices：表面原子索引（支持逗号与区间）
  - --irc-type：fake/true
  - --plot_profile：绘制下降轨迹能量曲线（依赖 shared.plot_descent_profile）
  - --plot_irc：绘制真实 IRC 能量曲线（依赖 shared.plot_irc）

## 端到端示例一：识别→TS→频率→假 IRC（含 L2 去重与 JSON 保存）
```bash
python scripts/run_workflow.py \
  --work_dir "." \
  --structure "examples/IS.cif" \
  --mace_model "/path/to/mace.model" \
  --device "cuda" \
  --cache_npy "descriptors.npy" \
  --cutoff 5.0 \
  --combination_max 2 \
  --min_cluster_size 2 \
  --min_samples 1 \
  --pca_components 25 \
  --l2_threshold 0.3 \
  --use_l2_dedup 1 \
  --save_json "reaction_modes.json" \
  --max_modes 20 \
  --freq 1 \
  --irc-type fake \
  --fix_symbols "Si,O" \
  --ts_steps 500 \
  --ts_fmax 0.05 \
  --traj_prefix "ccqn" \
  --plot_profile 1 \
  --plot_irc 0
```

## 端到端示例二：从 JSON 重跑 TS/freq/IRC（跳过识别）
```bash
python scripts/run_workflow.py \
  --work_dir "." \
  --structure "examples/IS.cif" \
  --mace_model "/path/to/mace.model" \
  --device "cuda" \
  --cache_npy "descriptors.npy" \
  --modes_json "reaction_modes.json" \
  --max_modes 20 \
  --freq 1 \
  --irc-type true \
  --ts_steps 500 \
  --ts_fmax 0.05 \
  --traj_prefix "ccqn" \
  --plot_irc 1
```

## Python API 简例
```python
from ase.io import read
from reaction_space import (
  ReactionSpacePipeline, ReactionSpaceConfig, Constraints,
  DescriptorProvider, ReactionTSWorkflow, TSConfig
)

atoms = read("examples/IS.cif")
provider = DescriptorProvider(model_path="/path/to/mace.model", device="cuda", cache_path="desc.npy")
cfg = ReactionSpaceConfig(cutoff=5.0, combination_max=2, min_cluster_size=2, min_samples=1, pca_components=25, l2_threshold=0.3)
ts_cfg = TSConfig(fmax=0.05, steps=500, trajectory_prefix="ccqn")
wf = ReactionTSWorkflow(atoms, provider, cfg, ts_cfg)
molecule_indices = [a.index for a in atoms if a.symbol in ["C", "H"]]
surface_indices = [a.index for a in atoms if a.symbol == "Pt" and a.position[-1] > 5]
res = wf.run(molecule_indices, active_surface_indices=surface_indices, max_modes=20, irc_type="fake")
for r in res:
    print(r)
```

## 测试
- 运行：`pytest -q`
- 覆盖：生成/等价类/聚类、描述符与配置、TS 批量（假优化器）、工作流（fake IRC 与自定义 vib 回调）

## 备注
- 若可用 `shared` 模块（TSDescentOptimizer、get_vib_mode、get_clean_irc_path、plot_descent_profile、plot_irc），工作流/CLI 会优先使用其能力；否则降级到内置实现或跳过相关步骤。
