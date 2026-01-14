1.power的计算方式在_03_extract_metrics.py里修改：# power = runtime # 有的是power = runtime + gate_leak + sub_leak
2.参考点硬编码为(CPI=8.0, Power=4.0)。

整个流程实际上分为“寻优（Search）”和“评估（Evaluation）”两个独立的部分：
寻优部分 (_06.py)：负责决定“下一个点测哪里”。
它使用动态参考点（通常基于当前最差样本）是为了保证数学上的稳定性。
如果不改它：代理模型（EHVI）会根据当前已知的样本范围，尝试去寻找能扩大当前超体积的点。只要它在寻找“更小CPI、更小Power”的点，它就是在做正确的优化。

评估部分 (_08.py)：负责“汇报当前的成绩”。
这里硬编码 (8.0, 4.0)，只是为了画出的 PHV 曲线具有统一的标尺，方便观察收敛趋势。

3.设计空间不建议设得太大，否则EHVI计算起来会很耗时。
4.'_06.py'脚本中不建议直接用 train_x 代替 X_raw_history。它们信息本质上是相同的（都是配置参数），但数据格式和用途完全不同。
5.每一次运行，记得保存日志。run_all.sh脚本里已经集成了保存日志的功能，目录在/home/zhoushijun/framework_PolyBench/result/BoomExplorer/logs
6.修改或增加负载，位置在_00_gem5_adapter.py 的 BENCHMARK_PATH。注意，atax和bicg在./linear-algebra/kernels下面，gesummv在./linear-algebra/blas下面，correalation在./datamining下面
7.初始化方法包括：随机采样、正交设计采样法、拉丁超立方采样。正交设计采样法并不是总能有效，符合正交设计的样本数是有效的。比如在本例子定义的设计空间中符合正交设计的样本数为30。
8._05_train_surrogate.py改网络结构，具体方案包括：1.简化 DKL 网络结构 2.在优化器中加入 权重衰减 (Weight Decay) 3.移除 DKL，使用标准高斯过程
9._00_gem5_adapter.py改仿真的最大指令数量，在args位置
10.为了复现实验和统一变量，需要让初始点相同，具体的方法是给随机方法或LHS方法加上种子，正交设计法本身可以保证初始点相同。
目前出现的问题：迭代搜索阶段，新的设计点总是被初始设计点支配，导致超体积一直没有增长。四个负载上都是如此。现在做新的尝试：更改设计空间，更换初始化方法从LHS改为Random。