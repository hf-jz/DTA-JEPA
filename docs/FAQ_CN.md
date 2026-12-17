# DTA-JEPA 中文大白话解读 & FAQ

> 一句话：**这是一个诚实地报告"没赢"的项目**。三个方法打平：Frozen 42.5%、AdaJEPA 复现 42.9%、
> DTA-JEPA 45.2%，统计上分不开。值钱的东西是它在过程中量出来的五条诊断（D1–D5），以及一套
> 笔记本 CPU 上几分钟就能跑完、所有数字都能从原始日志重算的 benchmark。

---

## 1. 一句话讲清它在解什么问题？

潜空间世界模型做规划时，是在脑内"滚"一个预测器（predictor）：预测下一步的潜表示，往前规划。
训练完之后这个预测器通常是**冻结**的，到了测试环境（形状没见过的物体、没见过的动力学、
糊掉的画面、没走过的地图）它就会预测错，规划也就跑偏了。

AdaJEPA 的做法是：**每做一个 MPC 重规划，就对预测器做一步自监督梯度更新**，能补回大部分损失。
DTA-JEPA 说："每步固定 1 步更新"这个**适应单位**不对——不管模型当前对错都用同一种力度。
它提出了三条分离：

| 分离 | 机制 |
| --- | --- |
| 慢 vs 快 | 慢模块 S-module（看历史→产出动力学上下文，在线**永不更新**）+ 快模块 R-module（同一个 block 递归精化下一步潜表示 K ≤ 4 次，每一层都有深监督） |
| 对 vs 错 | 一个**惊喜值（surprise）**——模型自己预测高斯下的马氏残差——来分配梯度步数、学习率、递归深度、规划保守度、记忆优先级和回滚 |
| 这一回合 vs 到目前为止 | 跨回合的情景记忆（高惊喜转移优先级队列）+ 技能库（快参数快照，按环境指纹索引）+ 回合边界 EWC 慢巩固，外面套一圈锚点球 + 验证门控回滚安全层 |

在线可塑的部分只有 **0.5947M 参数**（总共 1.2906M），是挂在 R-module 和编码器头上的 rank-4 LoRA；
编码器主干和 S-module 是**不可动的锚**。

## 2. 结论是"没赢"？那这个项目还有什么用？

三句话：

1. **负结果本身是有信息量的**：在同样的规划器、预算、checkpoint、回合集下，三种方法分不开
   （42.5 / 42.9 / 45.2 %，逐条件离散度 21–23 个百分点）。这直接告诉后来者在 64×64、1.3M 参数、
   这个预算的下界里，"把适应做复杂"不带来可测的规划收益。
2. **五条诊断把设计空间约束住了**（见下面第 4 节）——这些数字不依赖方法是否赢，它们本身就是结论。
3. **可复用的工具**：整个 benchmark 是自洽的 numpy 物理 + 软光栅，无模拟器、无数据下载、无外部
   依赖，笔记本 CPU 几分钟到十几分钟；每一次运行都落了 jsonl，所有汇总表可以从原始日志重算并校验。

## 3. 三张核心表

**主对比**（480 回合/方法，GD 规划器，horizon 8，≤6 次重规划，10 步 GD）：

| 方法 | 总 | Dynamics | Layout | Shape | Visual |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 42.50 | 35.42 | 70.00 | 32.14 | 33.33 |
| AdaJEPA（重实现） | 42.92 | 39.58 | 67.50 | 37.50 | 25.00 |
| DTA-JEPA | 45.21 | 40.62 | 70.00 | 32.74 | 40.62 |

**消融**（120 回合/变体）：去掉安全层的版本**反倒是最好**的（37.50%；其余 31.67–34.17%）。
六分的差距在这个样本量下是噪声，论文自己写了"inconclusive"。

**STLS-JEPA**（从 D1–D4 推导出来的四个修补）：每一步的梯度数 2.32→1.11、递归深度 2.86→1.06、
锚点投影 13.5→0.0/回合 —— 机制层面的预期**全部兑现**，但成功率 38.10% vs 39.88%（shape），
**一点没传过去**。

## 4. 五条诊断（D1–D5）是什么？

| # | 发现 | 数字 |
| --- | --- | --- |
| D1 | 递归精化到深度 3 有效，深度 4 变差 | 一步潜误差 42.49 → 28.80 → 24.56 → 25.80（深度 1→3 降 42.2%） |
| D2 | 方差头能**排序**但**尺度压缩** | Spearman 0.549（分布内）/ 0.642（未见形状）；相对 ECE 0.821 / 0.793 → 用绝对阈值分配必饱和，只有比值分配站得住 |
| D3 | 594.7k 快参数下，**锚点球而不是学习率**在决定实际步长 | η√n_f = 0.77 ≈ 半径 0.8；shape 上 13.5 次/回合的锚点投影；去掉安全层的消融最好 |
| D4 | 视觉偏移 benchmark 对潜距离规划器**是个空操作** | 平均潜误差 25.798（干净）vs 25.794（模糊），−0.016%；8 个视觉条件塌成同一组数 |
| D5 | **下一步预测更准 ≠ 规划成功率更高** | 直化权重扫描：预测误差 −71.9%，未偏移成功率在每个 λ 都是 62.5%（15/24，p=1.000）；质量偏移 37.5→33.3→37.5→16.7（p=0.193） |

> D5 推翻了项目原先一条因果主张，作者在最后一个 commit（`c13e686`）里**主动撤回了**它。

## 5. 常见问题

**Q：主表 DTA-JEPA 45.2% 比 AdaJEPA 42.9% 高 2.3 分，这不是赢了吗？**
A：不是。12 回合/条件，单条件的二项分辨率就有 8.3 个点；逐条件离散度 21–23 分。这个差距在
统计上分不开，论文正文也是这么写的（Fisher p = 0.193 那条检验）。

**Q：唯一一个"设计预测对了"的例外是什么？**
A：动力学偏移阻尼 ×5 那个条件：DTA-JEPA 41.7%，AdaJEPA 33.3%，Frozen 16.7%。但只有**一个条件、
每方法 6 个回合**，只能算方向性的信号，不能下结论。

**Q：为什么说"跨回合机制实现了但没测"？**
A：技能库和 EWC 慢巩固的代码都在（`dtajepa/adapt.py`），但评测里每个回合都从同一个共享起点开始，
`dtajepa/evaluate.py` 里根本没有调用 `end_episode()` 的地方，`adapt_stats.param_mem_size` 一直是 0。
所以"跨回合"的那些主张是**实现了但没被行使**。

**Q：为什么"双时间尺度（dual-timescale）"这个词只兑现了一半？**
A：慢/快的分离是预测器**内部计算**的分工（S-module 产上下文、R-module 递归精化）；而通常理解的
"跨回合慢学习"（EWC 巩固/技能库）在报告的主对比里一次都没触发（见上一问）。

**Q：README 里写的 horizon 15 / 10 次重规划 / 40 步 GD 是实际跑的吗？**
A：不是。那是 AdaJEPA 参考协议的预算；`results/raw.jsonl` 里实际记录的是 horizon 8 / chunk 5 /
≤6 次重规划 / 10 步 GD / 12 回合 / 种子 {0,1}。新 README 和 `configs/protocols.json` 已经按
实际跑的值对齐。

**Q：数据可靠吗？会不会是手抄的数？**
A：`benchmarks/build_leaderboard.py` 从 `results/*.jsonl` 重算所有 JSON，`--check` 模式会对比
不一致并返回非零。`docs/TECHNICAL_REPORT.md` 第 10 节有"每个结论 → 哪个文件"的对照表。

**Q：怎么最快复现？**
```bash
pip install -r requirements.txt
python -m dtajepa.data
python -m dtajepa.train --data push_four_shapes_train --name push4 --epochs 6
python -m dtajepa.train --data maze_diverse_train     --name maze25 --epochs 8
python -m dtajepa.evaluate --suite all --methods frozen adajepa dtajepa \
       --n_ep 12 --max_replans 6 --opt_steps 10 --horizon 8 --seeds 0 1
python -m dtajepa.report
python benchmarks/build_leaderboard.py --check
```
GPU/MuJoCo 都不需要；笔记本 CPU 或 Apple MPS 就行。

**Q：Roll-JEPA（96.70%）和 open_solved_jepa（51.7%）跟这里的 45.2% 能比吗？**
A：**不能**。它们的 benchmark 是 LIBERO（robosuite/MuJoCo），输入 224×224 RGB，模型 15M–7B 参数，
协议也不同。它们的数据只是作为外部参照放在 `benchmarks/published_baselines.json` 里，
连表都不能放同一张。

**Q：这个项目向别的仓库借了什么？**
A：从 Roll-JEPA（github.com/teee000/Roll-JEPA）代码里借鉴的实际做法：按块并行评测、
超时跳块并逐块落盘 summary（`eval_parallel_roll_jepa.py`）、配置与代码同库存放、矢量架构图
（`assets/Roll-JEPA-Framework.pdf`）。`dtajepa/evaluate.py` 的 `--shard i/n` 与跳过已完成条件
是 DTA-JEPA 自己加的；`configs/protocols.json` 由本仓库 `results/*.jsonl` 生成
（`scripts/archive_protocols.py`），不是照搬。向 open_solved_jepa（github.com/vanwayplus/open_solved_jepa）借了：README badges、
`benchmarks/` 机读榜单、`TECHNICAL_REPORT.md` + 这份中文 FAQ、"硬结构局限"一节。

**Q：许可证？**
A：MIT（见 `LICENSE`）。代码与结果：Hefei Jiuzhai Big Data Technology Co., Ltd.

## 6. 一页纸数字速查

- 主对比 480 回合/方法：**42.50 / 42.92 / 45.21 %**
- 消融 120 回合/变体：31.67–37.50 %（去安全层最好）
- meta 初始化：32.14 vs 32.74 %（无增益）
- STLS：shape 38.10 vs 39.88 %；steps/update 2.32→1.11；depth 2.86→1.06
- 参数：总 1.290595 M；快 0.594688 M
- 成本：已落盘的结果合计约 2.6 机器小时 CPU（4 组 all_runs.csv：main 1.89h / ablation 0.57h /
  meta 0.14h / parity 0.02h）
- 证据强度：单条件 ±5 分；消融 1 个种子；跨回合机制未触发
