【项目阅读注释 / Mine_Mixed_II】

1. 项目定位
这个目录实现的是一个面向 PolyBench workload 的微架构设计空间探索（DSE）流程。
整体链路是：
gem5 仿真 -> McPAT 功耗估计 -> 指标提取 -> 数据集构造 -> 代理模型训练 -> 候选点推荐 -> 再次仿真 -> Pareto/PHV 统计。

项目目标是同时优化两个目标：
- CPI（越小越好）
- Power(W)（越小越好）

其中 Pareto front 和 PHV（Hypervolume）用于衡量当前探索质量。


2. 推荐入口
最常用入口是：
- tool_run_all.sh
- tool_run_all_by_workload.py

tool_run_all.sh 会执行单个 workload 的完整闭环流程。
tool_run_all_by_workload.py 会顺序调用 tool_run_all.sh，批量跑多个 workload。

tool_run_all.sh 的参数格式：
  bash tool_run_all.sh <负载名称> <并行进程数> <初始样本数> <迭代轮数> <每轮样本数>

示例：
  bash tool_run_all.sh atax 64 200 5 15

当前代码里支持的 workload 来自 _00_gem5_adapter.py 中的 BENCHMARK_MAP：
- atax
- bicg
- mvt
- gesummv
- correlation


3. 完整流程说明
下面是 tool_run_all.sh 中组织的主流程：

第 1 阶段：初始化
- _01_initialize.py
  生成初始设计点，并行调用 gem5 跑仿真。
  设计空间是离散组合空间，核心参数一共 26 维。

- _02_calc_power.py
  基于 gem5 输出调用 Gem5ToMcPAT 和 McPAT，生成 mcpat-out.xml。

- _03_extract_metrics.py
  提取每个 run 的配置、CPI、IPC、Power、Area。
  会输出：
  - config_summary.csv
  - metrics_summary.csv

- _04_create_dataset.py
  将配置映射为离散索引向量，再和指标拼接成训练集文本。
  最终生成：
  - vector.csv
  - <workload>.txt

- _05_train_surrogate.py
  用已有样本训练多任务 GP 代理模型。
  当前主要学习两个目标：CPI 和 Power。

- _08_calc_pareto.py
  计算当前阶段的 Pareto front、PHV，并记录历史。

第 2 阶段：迭代优化
- _07_run_recommended.py
  根据当前轮数切换推荐策略，再调用 gem5 跑新增样本。
  当前逻辑是：
  - 前 5 轮：纯 EHVI，且 EHVI 在全设计空间中选点
  - 第 6 轮开始：维持 EHVI + LLM 混合推荐，但 EHVI 改为在剪枝后的设计空间中选点

- _06_acquisition_function.py
  实现基于 EHVI 的候选点评分与筛选。
  代码里还做了按 cpu-clock 分层采样，避免推荐点过于集中。

- _09_llm_advisor.py
  当迭代轮数大于 5 时，开始引入 LLM 推荐一部分新配置，与 EHVI 混合。

- _08_calc_pareto.py
  每一轮结束后再次统计 PHV、Pareto 点数量，以及新旧样本的支配关系。


4. 各文件作用速查
- _00_gem5_adapter.py
  gem5 适配层。负责 workload 路径映射、命令拼接、单个样本运行、config.txt 保存。

- _01_initialize.py
  定义设计空间；支持生成全空间和剪枝空间；承担初始采样逻辑。

- _02_calc_power.py
  对每个 run 调用 Gem5McPATParser.py 和 mcpat，补全功耗结果。

- _03_extract_metrics.py
  从 run_* 目录中抽取 config/stats/mcpat 信息，并汇总成 CSV。

- _04_create_dataset.py
  把配置转成训练用向量，并与 CPI/IPC/Power/Area 合并。

- _05_train_surrogate.py
  训练多任务 GP 代理模型，模型文件保存在 surrogate_model/ 下。

- tool_train_surrogate_dkl.py
  另一个训练脚本，命名看起来像 DKL 版本，可视为实验性替代实现。

- _06_acquisition_function.py
  读取历史数据与模型，计算 EHVI，选出下一批候选点。

- _07_run_recommended.py
  将推荐结果转换为 gem5 可接受的参数格式，并并行发起新仿真。

- _08_calc_pareto.py
  记录 Pareto front、PHV、pareto_history.csv 和 evolution_context.json。

- _09_llm_advisor.py
  负责组织历史上下文并调用大模型生成推荐配置。

- tool_plot_pareto_phv.py
  画最终 Pareto 散点图和 PHV 随迭代变化曲线。

- tool_plot_pareto_phv_compare.py
  用于比较不同实验结果（需结合具体运行方式查看）。

- tool_pareto_utils.py
  提供 dominates、paretoFront、calPHV 等基础函数。

- config_parser.py
  gem5 配置参数解析器，定义每个微架构参数允许的取值范围。

- tool_calc_hypervolume.py
  独立计算 metrics_summary.csv 的 Pareto front 和超体积。

- get_pareto_clock.py
  从文件名看是辅助分析脚本，可能用于观察 Pareto 点的 clock 分布。


5. 设计空间与模型说明
设计空间主要由 _01_initialize.py 定义，包含：
- cpu-clock
- pipelineWidth
- branch predictor
- ROB / IQ / LQ / SQ
- FU 数量
- L1/L2 cache 参数

_01_initialize.py 中同时定义了两类设计空间：
- 全设计空间（get_design_space_config / generate_full_design_space_df）
- 剪枝后的设计空间（get_pruned_design_space_config / generate_pruned_design_space_df）

需要特别说明的是：
- 剪枝方案的生成来源不是在 Mine_Mixed_II 目录内完成的
- 相关离线剪枝逻辑在 /home/zhoushijun/pre-prune
- Mine_Mixed_II 这里主要是消费该剪枝结果，在后期混合推荐阶段让 EHVI 改为使用剪枝后的候选池

当前剪枝规则是：
- cpu-clock: 只保留 1GHz、1.5GHz、2GHz
- l1d_size: 只保留 64kB、128kB

训练集输入是 26 维离散编码特征。
训练目标在当前主流程里使用：
- CPI
- Power

Area 虽然被提取并写入数据集，但目前主训练脚本没有把它作为优化目标。

在目前有限的实验中，我们观察到 CPI 的最大值接近 5.5，Power 的最大值接近 3.5。因此，出于谨慎考虑，在设定 PHV 参考点时，CPI 维度不应低于 6.0，Power 维度不应低于 4.0。当前统计脚本中使用的固定参考点为 (8.0, 4.0)。


6. 目录与输出
gem5 仿真输出目录：
  /home/zhoushijun/sim/gem5/m5out/poly_sim/<workload>/<experiment_tag>/

整理后的实验结果目录：
  /home/zhoushijun/framework_PolyBench/result/BoomExplorer/<workload>/<experiment_tag>/

常见输出文件：
- config_summary.csv
- metrics_summary.csv
- vector.csv
- <workload>.txt
- pareto_history.csv
- evolution_context.json
- run_all_时间戳.log

模型输出目录：
  surrogate_model/<workload>/<experiment_tag>/


7. 需要注意的依赖和硬编码
这个项目不是“开箱即用”脚本集合，里面有较多硬编码绝对路径，运行前要确认本机环境一致。

重点路径包括：
- gem5 二进制路径
- gem5 se.py 路径
- PolyBench 根目录
- Gem5ToMcPAT 工具路径
- McPAT 可执行文件路径
- 结果输出根目录

这些路径主要出现在：
- _00_gem5_adapter.py
- _02_calc_power.py
- tool_run_all.sh
- _08_calc_pareto.py

如果目录结构变了，需要同步修改这些文件。


8. LLM 相关说明
_09_llm_advisor.py 使用 OpenAI Python SDK 的兼容接口：
- API_KEY 读取环境变量 LLM_API_KEY
- API_BASE 读取环境变量 LLM_API_BASE
- MODEL_NAME 读取环境变量 LLM_MODEL

代码里还写了默认 key/base/model。
其中默认 API key 直接硬编码在源码里，这在安全性上不推荐，后续最好改成只从环境变量读取。

当前逻辑是：
- 前 5 轮：纯 EHVI，并在全设计空间中做候选筛选
- 第 6 轮开始：LLM + EHVI 混合推荐，其中 EHVI 只在剪枝后的设计空间中进行


9. 项目当前实现特征
- 这是一个离散设计空间搜索项目，不是连续参数优化。
- 指标抽取与训练链路已经串起来，适合做闭环实验。
- tool_run_all.sh 已经承担了最完整的自动化入口。
- Pareto 和 PHV 的统计链路比较完整，便于观察每轮改进。
- LLM 模块是“增强项”，不是初始化必需项。


10. 快速理解一句话总结
可以把这个项目理解为：
“针对 PolyBench workload，在 gem5 上跑 CPU 微架构组合，用 McPAT 算功耗，再用 GP 代理模型和 EHVI/LLM 混合策略持续推荐更优配置，并用 Pareto front 与 PHV 跟踪优化效果。”
