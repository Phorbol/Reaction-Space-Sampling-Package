# 说明文档结构
## 概述
- 说明包的目标：用 MACE 描述符与图论构建反应模式空间，进行降维聚类去重，并批量驱动 CCQN 的过渡态搜索与后续振动/IRC分析
- 简述核心数据流：结构→描述符→组合→向量化→聚类→代表→TS→freq→IRC

## 核心模块与职责
- reaction_space/generators.py：ReactionCombinationGenerator、Constraints（生成候选键与组合，支持刚性组与距离）
- reaction_space/vectorizers.py：ModeVectorizer（sum/mean 聚合）
- reaction_space/clustering/{l2,dbscan,hdbscan}.py：等价类、DBSCAN、HDBSCAN 聚类与代表选择
- reaction_space/visualization.py：统一绘图接口（反应空间/DBSCAN/HDBSCAN）
- reaction_space/descriptors.py：DescriptorProvider（设备选择与缓存）
- reaction_space/config.py：ReactionSpaceConfig（cutoff、combination_max、min_cluster_size、min_samples、pca_components、l2_threshold）
- reaction_space/ts_runner.py：ReactiveTSBatchRunner、TSConfig（批量 CCQN）
- reaction_space/vib.py：VibrationsAnalyzer（虚频模态获取）
- reaction_space/irc.py：IRCRunner（fake/true IRC，支持 true_irc_provider 回调）
- reaction_space/workflow.py：ReactionTSWorkflow、WorkflowResult（识别→TS→freq→IRC 的一体化编排）

## CLI 工具与参数
- scripts/run_pipeline.py：识别与可视化最小管线
- scripts/run_ts_batch.py：批量 TS（已支持 --freq、--irc-type、固定元素与绘图）
- scripts/run_workflow.py：完整流程；新增 --use_l2_dedup 与 --save_json（保存识别阶段数据）
- 列出每个脚本参数说明与默认值

## 使用示例
- 识别→HDBSCAN→绘图
- 识别→L2 去重→HDBSCAN→TS→freq→fake IRC（含固定元素约束）
- 识别阶段 JSON 保存与重用的示例（若需要，后续新增从 JSON 读取的开关）

## 依赖与环境
- 必要：ase、numpy、scikit-learn、matplotlib
- 可选：mace-torch（描述符）、hdbscan（聚类）、sella（true IRC）
- 计算设备与 dtype 提示，缓存策略

## 测试与验证
- 列出现有 tests 与其覆盖点；给出运行命令与通过标准

## 扩展计划（可选）
- 新增 CLI 开关：从 JSON 加载候选/代表模式以跳过识别
- 扩展 ModeVectorizer 加权策略；更多聚类算法；并行批量 TS 执行

---
确认后我将：
1. 在 README.md 中加入上述结构的使用说明与 API/CLI 参数表
2. 补充两个端到端示例代码块与图示（反应空间与聚类结果）
3. 可选：新增 --modes_json 读取开关（如你需要）以配合已实现的保存功能