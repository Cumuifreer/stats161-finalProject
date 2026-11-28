# Goal 7 · Neural Scaling Research

Goal 2 关注能带来实战收益、可在 Mac 推理的本地模型。Goal 7 用受控实验测量模型容量、数据量和训练计算之间的关系。课程仍使用同一公开玩家观测、合法动作和 Showdown 规则。冻结冠军及现有候选继续运行。

## 研究依据

- Hilton、Tang 与 Schulman 在单智能体强化学习中研究绩效、模型大小和训练计算的关系。本项目分别记录终局表现和教师动作拟合，也要区分真实对局数量和相关的重复位置。[论文](https://arxiv.org/abs/2301.13442)
- Hoffmann 等人的等计算量对照表明，语言模型的计算预算可在训练数据量和参数量之间分配。本项目借用控制问题的实验方法，使用同一留出集比较两个数据量和每轮时间曲线。VGC 的数据相关性、观察边界和对抗目标需要实测。[论文](https://arxiv.org/abs/2203.15556)
- Ruoss 等人给国际象棋模型提供 Stockfish 的合法行动和价值监督，并分别测试行为克隆、局面价值和动作价值。VGC 的同时行动和公开视角要求单独验证对手分布、长期终局价值及完整比赛。[论文](https://papers.nips.cc/paper_files/paper/2024/file/78f0db30c39c850de728c769f42fc903-Paper-Conference.pdf)
- 数据受限研究让重复次数和不同数据量显式进入训练效率对照。本项目在相同更新步数上直接比较重复小卡池和完整卡池。新动作价值监督参考强化学习中的搜索与价值结合，在两种公开续局策略下检查同一动作相对基线的影响。[数据重复研究](https://arxiv.org/abs/2305.16264) [不完全信息博弈的强化学习搜索](https://arxiv.org/abs/2007.13544)
- Tuyls 等人在 Atari 与 NetHack 对照了模仿损失、真实回报和计算量。这里的队伍组合、对手适应与同时行动需要重新验证这种相关性。Ataraxos 在不完全信息游戏中分别学习策略、价值和信念，再在推理时把它们交给搜索。Student of Games 使用按信息状态定义的反事实价值。可以据此把教师单选招监督扩展为同一可见局面的候选相对价值，同时继续使用真实整赛作验收。 [模仿学习规模研究](https://openreview.net/forum?id=qGVchjFj3a) [Ataraxos](https://pmc.ncbi.nlm.nih.gov/articles/PMC13626944/) [Student of Games](https://pmc.ncbi.nlm.nih.gov/articles/PMC10651118/)
- Yang 等人验证了不同宽度 Transformer 的超参数迁移。Kosson 等人随后发现学习率预热和权重衰减会影响迁移结论。本轮先在固定优化配方下测宽度的实际效果，保留验证和整赛数据作为优化对照。 [宽度与超参数迁移](https://arxiv.org/abs/2203.03466) [预热和权重衰减实验](https://arxiv.org/abs/2510.19093)
- MuZero 同时监督从历史轨迹得到的奖励、策略与价值。Rafiee 等人的实验说明，辅助任务所对应的后续策略会影响结果。这里以两类外部执行策略的普通合法请求构造后续 HP 和击倒观测，控制骨干权重、认知视角、抽样与更新次数，分别测动作价值预测、模拟候选和真实整赛。 [MuZero](https://arxiv.org/abs/1911.08265) [辅助任务和目标策略](https://arxiv.org/abs/2204.00565) [VGC-Bench 跨阵容评估](https://arxiv.org/abs/2506.10326)
- Procgen 的泛化实验把训练关卡数量与训练步数分别控制。近期智能体 RL 预印本也把环境、任务、轨迹数量拆为独立轴。本项目按卡池、对手谱系和同局面的独立续局分别登记样本。下一批可以在等预算下比较新局面与补抽同一局面。 [Procgen](https://proceedings.mlr.press/v119/cobbe20a.html) [智能体 RL 数据扩展预印本](https://arxiv.org/abs/2610.23946)

## 首批固定实验

复用已有的三份开发训练重放，共 23,808 场完整前缀对局、363,125 个位置。按卡池切分 326,818 个训练位置与 36,307 个内部留出位置。部分位置有成对合法动作续局。各组使用相同的四步公开历史、相同字段与目标、相同 512 批量和每批 32 个有成对标签的位置。新规模对照固定学习率 0.00041。已保存的 4.99M 和 11.78M 参考版分别用 0.00028、0.00018，第一批资格赛把它们作为实测参照。主对照另在相同学习率重训 11.78M，与 30M、50M、100M 比较。所有权重以原生 PyTorch 格式保存到研究工作树，选定版本保存源码与分片来源指纹。

| 试验 | 宽度 × 层数 | 卡池数据量 | 当前状态 |
| --- | ---: | ---: | --- |
| 历史容量参考 | 256 × 6，352 × 8 | 100% | 约 499 万、1,178 万参数已有存档，轮次与数据分片可核对 |
| 30M | 512 × 10 | 100% | 完成，实际 29,924,355 参数及 3,395 次更新 |
| 50M | 640 × 11 | 100% | 完成，实际 50,684,163 参数及 3,395 次更新 |
| 100M | 800 × 14 | 100% | 完成，实际 98,200,003 参数及 3,395 次更新 |
| 数据量对照 | 352 × 8，512 × 10 | 25% | 完成，两组使用同一批 81,530 个训练位置，验证保持完全相同 |

内部曲线记录局面和动作价值 NLL、Brier、教师行动命中率、每轮累计优化步数及实际训练时间。历史数据的留出值用来选择各模型轮次。另注册新的换座开发卡池测定整赛胜率，共享固定的 Draft/Preview 基线。候选锁定后另抽独立强对手盲测。扩大模型前检查收益在留出局面、至少两个不同策略和 batch-one 推理上的一致性。

Windows 先测 FP32/BF16 权重占用、绝对延迟以及同一权重的动作一致性。M4 Pro 使用相同位置与权重重跑 CPU/MPS profile，等待实机数据再判定部署方案。

## 30M 首批读取

| 模型 | 最佳轮的局面／动作价值 NLL | 留出成对续局选招差 | 总训练段时间 | CUDA 峰值分配 |
| --- | ---: | ---: | ---: | ---: |
| 4,988,419 | 0.5073／0.5000 | −2.89 pp | 58.37 s，6 轮 | 5.04 GiB |
| 11,778,627 | 0.5117／0.5045 | −3.10 pp | 143.52 s，5 轮 | 5.57 GiB |
| 29,924,355 | 0.5013／0.4984 | −2.48 pp | 94.67 s，5 轮 | 6.48 GiB |

三个检查点均选择第 1 轮，含 121 个有分支标签的留出位置。30M 的第 5 轮局面 NLL 升至 0.5629，同时训练损失继续下降。历史参考版在其他 CPU 负载下运行，表中绝对时间是各次实测；容量之间的运行时间比值需要同批重跑。 [30M 训练曲线](checkpoints/policy-lab/scaling-v1/n30-full/training.json) [11.8M 参考](checkpoints/policy-lab/value-large-v1/training.json)

50M 的 5 轮训练共用时 182.71 秒，峰值 7.46 GiB。第 1 轮的局面／动作 NLL 为 0.5085／0.4973，留出成对续局选招差 −0.83 pp。30M 的局面价值更准，50M 的动作价值与续局指标略好。仍需在相同完整赛上复核。 [50M 训练曲线](checkpoints/policy-lab/scaling-v1/n50-full/training.json)

98.20M 的相同 5 轮和 3,395 次更新用时 310.79 秒，峰值 9.17 GiB。第 1 轮局面／动作 NLL 为 0.5167／0.5109，留出成对续局选招差 −3.31 pp。以当前共同学习率和这套数据，扩大到近一亿参数继续改善价值估计的证据不足。此结果约束本批训练配方，容量与优化设置仍可能存在交互。 [98.20M 训练曲线](checkpoints/policy-lab/scaling-v1/n100-full/training.json) [可恢复权重及优化器清单](../../archive/scaling-law-v1/runs/n100-full/archive-manifest.json)

64 个另外登记的开发池上完成 1,024 场完整换座资格赛。模型只控制 Battle，Draft 和 Preview 使用同一套课程策略。

| Battle 决策 | Forecast-replies | Tactical |
| --- | ---: | ---: |
| Joint | 59/128 | 84/128 |
| 4.99M | 54/128 | 68/128 |
| 11.78M | 51/128 | 67/128 |
| 29.92M | 56/128（43.75%，95% 区间 36.72%–50.78%） | 76/128（59.38%，52.34%–66.41%） |

相对 11.78M，30M 的配对差为 +3.91 pp（−3.91 至 +11.72）及 +7.03 pp（−2.34 至 +16.41）。相对 Joint，仍落后 2.34 和 6.25 个百分点。新模型的完整战斗决策 P95 为 23.11–24.00 ms。单线程 Windows CPU 上，225 个相同位置的批量 1 前向与排序 P95 为 FP32 14.13 ms、BF16 7.29 ms，BF16 参数占约 57.08 MiB，两种精度首选一致。当前结果支持继续测容量与资料量交互，仍无替换冠军的证据。 [完整对局](benchmark_results/policy-lab/scaling-pretrain-30-dev64/matches.json) [配对增益](benchmark_results/policy-lab/scaling-pretrain-30-dev64/n30-paired-gains.json) [BF16 实测](benchmark_results/policy-lab/scaling-n30-cpu-bf16.json)

在已做过诊断的 160 个较强对手公开决策点，固定既有改选门槛，30M 和 50M 的配对终局差分别为 −5.79 pp（−8.45 至 −3.46）与 −5.01 pp（−9.24 至 −0.80）。50M 的动作差 RMSE 低于 30M，改选后仍落后当时的冻结搜索。该数据复用于机制诊断，主资格赛使用完全不同的卡池。 [较强对手决策诊断](benchmark_results/policy-lab/scaling-strong-decision-diagnostic/audit.json)

已登记同学习率的完整主对照，固定新训练的 11.78M、29.92M、50.68M、98.20M 与两组 25% 数据模型，另带 Joint 和一个历史网络参照。96 个全新开发池，两个对手，各组双座，计划共 3,072 场。 [主对照登记](checkpoints/policy-lab/scaling-v1/study-registration.json)

## 同学习率的容量与数据量

| 参数量 | 训练位置 | 更新次数 | RTX 4090 训练段 | 最佳轮的局面／动作 NLL |
| --- | ---: | ---: | ---: | ---: |
| 11.78M | 81,530 | 850 | 20.94 s | 0.5879／0.5458 |
| 11.78M | 326,818 | 3,395 | 71.73 s | 0.4970／0.4897 |
| 29.92M | 81,530 | 850 | 27.04 s | 0.5828／0.5550 |
| 29.92M | 326,818 | 3,395 | 94.67 s | 0.5013／0.4984 |
| 50.68M | 326,818 | 3,395 | 182.71 s | 0.5085／0.4973 |
| 98.20M | 326,818 | 3,395 | 310.79 s | 0.5167／0.5109 |

这 6 次新训练的训练段合计 707.88 秒，均保留第 1 轮。两个容量的四倍数据对照，动作 NLL 降幅接近 0.056，大于同数据容量之间的变化。按近似等计算量比较，30M 的 25% 数据第 4 轮（680 次更新，21.78 秒）动作 NLL 为 0.8322，100% 数据第 1 轮（679 次更新，21.24 秒）为 0.4984。11.78M 的相同对照为 0.7813 与 0.4897。反复训练较少的卡池在本配方下出现明显过拟合。 [25% 版共同选样锁](checkpoints/policy-lab/scaling-v1/n30-quarter/subset.json) [同学习率 11.78M 曲线](checkpoints/policy-lab/scaling-v1/n12-full/training.json)

## 3,072 场主对照

96 个新开发池换座完成，含 8 个评测组及两个对手。所有组使用各自锁定权重，Draft 和 Preview 采用同一策略，Battle 全程使用真实 Showdown。总墙钟 121.23 秒，无非法行动、时钟事件或和局。 [整赛及源码权重锁](benchmark_results/policy-lab/scaling-capacity-data-dev96/matches.json)

| 策略 | Forecast-replies | Tactical | 两个对手合计 | Battle 决策 P95 |
| --- | ---: | ---: | ---: | ---: |
| Joint | 82/192 | 119/192 | 201/384 | 1.05 ms |
| 历史 4.99M | 84/192 | 108/192 | 192/384 | 7.16 ms |
| 11.78M，100% 数据 | 82/192 | 99/192 | 181/384 | 11.33 ms |
| 29.92M，100% 数据 | 85/192 | 112/192 | 197/384 | 21.92 ms |
| 50.68M，100% 数据 | 94/192 | 113/192 | 207/384 | 34.06 ms |
| 98.20M，100% 数据 | 82/192 | 113/192 | 195/384 | 62.04 ms |
| 11.78M，25% 数据 | 74/192 | 99/192 | 173/384 | 11.39 ms |
| 29.92M，25% 数据 | 85/192 | 110/192 | 195/384 | 22.06 ms |

50.68M 对 Forecast-replies 48.96%（95% 卡池配对区间 43.75%–54.17%），对 Tactical 58.85%（53.13%–64.58%）。按同池综合，与同学习率 11.78M 相差 +6.77 pp（+1.30 至 +12.76），与 Joint 相差 +1.56 pp（−3.13 至 +6.25）。从 50.68M 扩至 98.20M，合计少胜 12 场。四倍数据改善 11.78M 的合计 +2.08 pp（−3.13 至 +7.03），改善 29.92M 的 +0.52 pp（−4.17 至 +5.21）。价值误差和完整赛胜率呈现不同走势。 [相对匹配 11.78M](benchmark_results/policy-lab/scaling-capacity-data-dev96/paired-vs-matched-12.json) [数据及容量配对](benchmark_results/policy-lab/scaling-capacity-data-dev96/paired-capacity-and-data.json) [三组 Scaling Curves](benchmark_results/policy-lab/scaling-curves-v1/scaling-curve.png)

50M 是这轮更值得继续检验的容量区间。首批数据只有 1,115 个同局面多动作终局标签，完整比赛的主要经验仍由旧行为策略产生。每个模型配置使用一次训练种子，主对照的区间来自卡池配对。已另登记 1,024 个新训练池，计划生成 2,048 场完整前缀与开局、中盘和残局的配对终局续局。用 Joint、Forecast-replies 和独立 RotomAI AWR 进入局面，续局采用两种固定策略。采集结束后已排队用相同新标签分别训练 30M、50M 的终局动作价值。 [新增训练池](benchmark_results/policy-lab/scaling-multistyle-panel-train1024/pools.json)

终局监督的整赛对照使用训练时同样的合法动作特征编码，30M 和 50M 各比较原版及续训版。对手为 Forecast-replies 和独立 ABRA，双侧共享相同课程阶段策略。用相同权重重复运行的校准中，32 项配对的席位、胜负和模型参与次数完全一致。真实迁移验证已排队使用另外 64 个新池和 1,280 场整赛。 [整赛脚手架校准](benchmark_results/policy-lab/scaling-transfer-engine-smoke4-r2/matches.json)

## 新终局价值监督

9950X 的数据采集用时 457.68 秒。1,024 个新训练卡池产出 2,048 场完整前缀，覆盖 2,048 个开局、2,047 个中盘及 1,335 个残局位置。两个真实 Showdown 续局策略共生成 130,320 条终局标签。按池分割后完成 4,616 个训练位置与 814 个开发留出位置。 [采集完成与分布](benchmark_results/policy-lab/scaling-multistyle-panel-train1024/completed.json) [持久数据清单](../../archive/scaling-law-v1/new-action-value-panel/archive-manifest.json)

两个模型在同一目标下各完成 296 次全参数更新。30M 用时 8.46 秒，留出相对动作值 RMSE 从 0.4110 降至 0.2402。50M 用时 9.47 秒，RMSE 从 0.3136 降至 0.2360。两个模型均保留第 1 轮，整赛由 64 个新池的迁移对照检验，卡池与旧训练、新训练和第一轮规模评测无交集。 [30M 曲线](checkpoints/policy-lab/scaling-v1/n30-terminal/training.json) [50M 曲线](checkpoints/policy-lab/scaling-v1/n50-terminal/training.json) [独立性检查](benchmark_results/policy-lab/scaling-terminal-transfer-dev64/pool-independence.json)

1,280 场完整换座开发赛结束，用时 62.54 秒，零非法动作或时钟事件。结果为标准 Draft＋Preview 加模型在 Battle 选合法动作。

| 模型 | Forecast-replies 原版 → 续训 | ABRA 原版 → 续训 | 两对手合计配对差（95% 卡池区间） |
| --- | ---: | ---: | ---: |
| 30M | 58/128 → 54/128 | 62/128 → 50/128 | −6.25 pp（−12.11 至 −0.78） |
| 50M | 54/128 → 45/128 | 71/128 → 54/128 | −10.16 pp（−17.19 至 −3.13） |

真实整赛中，两个续训模型采用最高动作值落子时偏离 Joint 的比例分别从 49.2% 到 73.4%、50.8% 到 74.3%。离线留出中，应用既有置信门槛的相对动作误差改善且改选次数减少。两种选择方式的差异与训练后整赛退步同时出现。停止这两份直接选招权重的资格评估；已启动 8 个新池采集冻结搜索对历史 70% 版、Ace Trainer、Pivot-cycle 和 Quicksilver 的两侧完整轨迹。下一步用实际搜索场景做动作监督和筛选验证。 [逐场结果](benchmark_results/policy-lab/scaling-terminal-transfer-dev64/matches.json) [池级配对区间](benchmark_results/policy-lab/scaling-terminal-transfer-dev64/paired-terminal-aggregation.json) [新强对手轨迹登记](benchmark_results/policy-lab/scaling-strong-trajectory-dev8/registration.json)

## 检验续局策略影响

在既有 60 场公开开发轨迹中复现全部胜者，抽取 157 个开中残局并运行 5,040 条配对终局续局，9950X 用时 133.70 秒。每个原始局面均在双方提交同回合动作前分支。起始落子包括实录冻结动作、Joint 和两个 50M 提名。每个选项重用相同的六个独立随机种子。两个实验组的对手均使用 Forecast-replies。我方一组续局用 Joint，另一组在最开始两个有选择的后续决策尝试公开搜索，再交还 Joint。搜索读取从当前分支单独重建的公开事件和己方 PP，成功完成 3,614 次搜索。 [独立来源锁和原始报告](benchmark_results/policy-lab/search-continuation-dev10/audit.json)

| 提名策略 | Joint 续局相对冻结落子 | 公开搜索续局相对冻结落子 |
| --- | ---: | ---: |
| 50M 原版直接提名 | −2.65 pp（−5.98 至 +0.25） | −2.07 pp（−5.94 至 +1.92） |
| 50M 续训直接提名 | −3.30 pp（−6.14 至 −0.73） | −2.69 pp（−6.71 至 +1.53） |
| 50M 续训，沿用 0.08 置信门槛 | −0.86 pp（−4.43 至 +2.85） | +0.15 pp（−3.44 至 +4.02） |

对冻结落子只增加一个提名，在每三个种子的两组之间交换复核和计分。公开搜索续局下，两个 50M 模型的单槽提名相对同宽 Joint 提名为 +0.42／+0.44 pp，两个区间均跨零。50M 的改善仍缺乏可迁移证据。保持冻结策略作为基准，参考离线策略改进对行为分布和不确定性的处理，使用同一预定门槛复核另一批强对手开发轨迹。 [交叉复核](benchmark_results/policy-lab/search-continuation-dev10/one-slot-cross-check.json) [IQL](https://arxiv.org/abs/2110.06169) [基线回退研究](https://arxiv.org/abs/1712.06924)

后续 64 场完整换座开发赛使用八个新池，分别迎战历史 70% 版、公开 Quicksilver、Ace 本地代码和 Pivot-cycle。原赛事用时 715.83 秒，逐局回放复核了所有胜者。在 177 个局面运行 5,688 条配对续局用时 93.23 秒。5,299 个公开搜索后续决策中成功搜索 3,873 次，1,176 次仅有一个选择或在处理替换，另有 250 次未完成公开推演。下表区间按卡池配对抽样。 [新整赛与轨迹](benchmark_results/policy-lab/scaling-strong-trajectory-dev8/matches.json) [新续局结果及来源锁](benchmark_results/policy-lab/search-continuation-independent-dev8/audit.json)

| 提名策略 | Joint 续局相对冻结落子 | 公开搜索续局相对冻结落子 | 公开搜索单槽筛选相对同宽 Joint |
| --- | ---: | ---: | ---: |
| Joint 直接提名 | −6.17 pp（−10.22 至 −2.26） | −2.67 pp（−5.61 至 +0.05） | 对照组 |
| 50M 原版直接提名 | −5.99 pp（−9.69 至 −1.92） | −3.07 pp（−6.24 至 −0.17） | +0.63 pp（−1.14 至 +2.22） |
| 50M 续训直接提名 | −6.84 pp（−10.14 至 −3.22） | −5.32 pp（−8.23 至 −2.45） | +1.67 pp（−0.89 至 +4.10） |
| 50M 续训，沿用 0.08 置信门槛 | −1.93 pp（−4.45 至 +0.61） | −1.02 pp（−2.67 至 +0.54） | −1.18 pp（−3.54 至 +0.62） |

同宽筛选先用三个模拟种子比较冻结动作与一个提名，随后用另一组独立的三个种子计分，再交换两组。公开搜索下，Joint 候选筛选本身相对冻结动作也有 +2.55 pp（+0.68 至 +5.11）的续局信号。模型的额外贡献区间仍跨零。续局终局标签在离线模拟中使用比赛分支的实际状态，公开搜索部分按可见信息重建假设。结果可筛查学习方向，整赛胜率仍需单独验证。两批复核无需新训练或 API。 [独立开发池交叉复核](benchmark_results/policy-lab/search-continuation-independent-dev8/one-slot-cross-check.json)

## 从实录联合回复学习全合法菜单

首批新语料在 1,600 个开发卡池上完成 3,200 场从 Draft 开始的换座比赛。五个示范策略各 640 场，包括 Joint、Forecast-replies、ABRA DODUO、RotomAI AWR 和 VGC-Bench BC。两个本地策略属于同一谱系。收集 17,147 项双槽联合决策及其 1,607,923 个合法选项，支持学习此前 32 项短名单之外的动作。编码只读取当时的行为方视角。9950X 的采集墙钟为 24.03 秒。 [语料登记与逐局记录](benchmark_results/policy-lab/joint-reply-corpus-train1600/completed.json)

模型训练使用前四种策略的 9,201 条决策和 875 个卡池，另有 209 池选择轮次和 196 池按同谱系留出。VGC-Bench 的 320 池整族留出。RTX 4090 上每组 24 轮共 2,304 次更新，验证集均选择第 3 轮。 [实验源码与检查点](../../archive/policy-lab-20261127/joint-reply-v1-v16.zip)

| 本地模型 | 训练墙钟 | 同谱系 Top-8 | 未见 VGC-Bench Top-8 | 公开搜索普通替换覆盖 |
| --- | ---: | ---: | ---: | ---: |
| 战术排序 | — | 68.80% | 30.85% | 原搜索 243/302 |
| 1.15M 联合模仿 | 5.98 s | 77.69% | 31.93% | 243/302 |
| 1.15M 低排序动作加权 | 6.16 s | 77.22% | 32.35% | 243/302 |
| 11.66M 低排序动作加权 | 7.74 s | 76.94% | 32.66% | 244/302 |

后列使用早先完成的八个独立强对手开发池，在真实公开假设上使用原菜单宽度。11.66M 的普通提名提高 0.33 pp（95% 卡池区间 0.00 至 +0.99）；强制用新动作替换一个原槽位令前筛覆盖下降 4.91 pp（−6.99 至 −2.93）。每个模型实测 520 次推理，含编码、前向和候选比较的均值为 2.34–3.81 ms。训练标签显示熟悉策略可以学到，但移植到搜索遇到策略分布、公开假设和固定宽度约束，三组暂未进入整赛资格。 [大模型同宽复核](benchmark_results/policy-lab/joint-reply-tail-large-held-dev8/coverage.json)

第二批使用 20,000 个全新开发池，并预先留出同一独立策略谱系。训练共享公开状态编码，两路输出分别学习正常全菜单分布、以及实录动作落在短列表之外时的条件分布。短名单宽度在训练内变动，评测仍保留实际宽度和已有回复概率。容量和四分之一数据量进行等更新步数的比较。 [新语料登记](benchmark_results/policy-lab/joint-reply-corpus-train20000/pools.json)

第二批共 40,000 场完整比赛、212,453 项联合决策和 19,894,515 个合法选项。9950X 采集用时 214.12 秒。4090 的三个训练各使用 9,000 次更新，按同谱系验证池选择检查点。固定同谱系测试为 24,763 项，整族留出的 VGC-Bench 为 45,279 项。 [完整语料计数](benchmark_results/policy-lab/joint-reply-corpus-train20000/completed.json)

| 参数／数据 | 训练决策 | 训练墙钟 | CUDA 峰值 | 同谱系 Top-8 | 未见 VGC-Bench Top-8 | 真实公开等宽条件替换 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 战术／原搜索 | — | — | — | 68.95% | 31.67% | 243/302 |
| 1.15M／全量 | 117,381 | 36.18 s | 6.62 GiB | 86.92% | 35.34% | 239/302 |
| 11.66M／全量 | 117,381 | 44.05 s | 6.79 GiB | 86.54% | 35.26% | 240/302 |
| 11.66M／四分之一 | 29,225 | 54.41 s | 6.79 GiB | 81.13% | 32.65% | 242/302 |

11.66M 的全量训练较四分之一提高同谱系 Top-8 5.41 pp，VGC-Bench Top-8 提高 2.61 pp，但其 VGC-Bench 概率 NLL 由 4.890 升至 5.404。相同全量数据下，11.66M 的两个 Top-8 点估计均略低于 1.15M。真实公开搜索中，三个条件替换的覆盖均未超过 243/302 的原菜单，且 1.15M 全量的降幅 1.34 pp（95% 卡池区间 −2.73 至 −0.31）。从编码到实际等宽提名的 Windows P95 为 5.07／6.83／6.39 ms。更多数据使联合动作预测更准，目前没有发现靠容量提升即可转化成整赛胜率的路线。 [小模型复核](benchmark_results/policy-lab/joint-reply-conditional-small-held-dev8/coverage.json) [大模型全量复核](benchmark_results/policy-lab/joint-reply-conditional-large-held-dev8/coverage.json) [大模型四分之一复核](benchmark_results/policy-lab/joint-reply-conditional-large-quarter-held-dev8/coverage.json)

等权卡池复抽对照中，11.66M 全量相对四分之一的 Top-8 增益分别为同谱系 +5.49 pp（95% 区间 +5.00 至 +6.00）和 VGC-Bench +2.49 pp（+2.12 至 +2.84）。全量的 11.66M 相对 1.15M 分别为 −0.32 pp（−0.66 至 +0.02）和 −0.12 pp（−0.37 至 +0.14）。四分之一组更频繁经过整轮验证，训练墙钟含验证时间。 [卡池配对统计](benchmark_results/policy-lab/joint-reply-corpus-train20000/held-scaling-paired.json)

三模型随后在另八个新开发池上的 48 场冻结冠军对局复核。232 项可映射回复中，原搜索复核覆盖 179 项，三组条件提名分别覆盖 174、175、174 项。11.66M 全量版使用两组独立模拟种子复核风险后，256 项提名有 36 项通过首组、29 项在第二组仍提高至少 0.10 风险评分。同一批局面的解析式反击从 75 个提名中确认 26 个，并将实录覆盖提高到 183/232，池级增益 +1.74 pp（+0.42 至 +3.53）。这些量衡量回复和稳定性，冻结整赛没有启用任何新模型。研究权重全部保留，优先用真实完整比赛放大检验解析式结果。 [新池下的 11.66M 与解析式对照](benchmark_results/policy-lab/joint-reply-conditional-large-new-strength8/coverage.json) [完整比赛及双边轨迹](benchmark_results/policy-lab/joint-reply-strength-trajectories-dev8/matches.json)

## 同时行动的终局风险模型

先在 112 场已有开发对局完整重放 Battle。分析用公开搜索产生反击，按第一批公共推演选定受威胁的己方动作与原回复中最有威胁的一项。第二批独立公共推演和终局续局计分都沿用已选的两个回复。真实轨迹的对手菜单仅用于核对这两个回复能否执行。每场同时行动两侧均处于待提交状态时才打开相同的回放分支。 [48 场来源](benchmark_results/policy-lab/terminal-reply-risk-dev8/audit.json) [64 场来源](benchmark_results/policy-lab/terminal-reply-risk-transfer-dev8/audit.json)

| 数据 | 可比较局面 | 配对终局续局 | 一步与终局风险相关 | 按第一批评分选中后的终局风险差 |
| --- | ---: | ---: | ---: | ---: |
| 48 场，含 Pivot-pressure | 33 | 1,056 | 0.455 | +3.55 pp（95% 卡池区间 −1.56 至 +8.86） |
| 64 场，含 Ace 与 Pivot-cycle | 63 | 2,016 | 0.373 | −3.33 pp（−7.80 至 +1.17） |

随后使用 512 个新池完整执行 1,024 场换座比赛，覆盖 Joint、Forecast-replies、RotomAI AWR 和 VGC-Bench BC 四种示范风格。采集 857 个局面，每个局面比较两项己方动作和四项对手回复，在两种后续策略配对下各做四次共同随机数续局。累计 **54,848 条终局**，9950X 墙钟 333.95 秒。每对合法行动只在终局标签生成时一起提交，预测结构允许从两侧的假设玩家视角重建特征。 [终局表与版本锁](benchmark_results/policy-lab/terminal-risk-corpus-train512/completed.json)

分别冻结已有 1.15M 和 11.66M 联合动作骨干，使用 454 个训练局面拟合 129,922 参数的终局头。另有 86 个验证局面选择轮次、89 个同谱系留出局面和 228 个全族留出的 VGC-Bench 局面。4090 拟合与读分分别为 0.56、0.40 秒，训练 180、130 次更新。指标是所提名回复令我方终局概率下降的程度，正值表示比解析式对手提名更能发现风险。 [1.15M 骨干实验](checkpoints/policy-lab/terminal-risk-small-v1/training.json) [11.66M 骨干实验](checkpoints/policy-lab/terminal-risk-large-v1/training.json)

| 骨干 | 同谱系留出，较解析式 | VGC-Bench 整族留出，较解析式 |
| --- | ---: | ---: |
| 1.15M | −0.60 pp（−3.86 至 +2.93） | −4.11 pp（−6.43 至 −1.86） |
| 11.66M | −6.98 pp（−11.17 至 −2.99） | −5.80 pp（−8.62 至 −3.13） |

一步评分的方向在真实回放两批间未能稳健迁移。直接训练终局概率头在持出对手上也未超越同宽解析式提名。该结论限于固定骨干和当前规模的直接监督试验。完整比赛配置没有采用这一学习头。

## Windows 同批推理

| 模型 | FP32 参数占用 | FP32 P95 | BF16 P95 | BF16 首选变化 |
| --- | ---: | ---: | ---: | ---: |
| 历史 11.78M | 44.93 MiB | 8.91 ms | 5.44 ms | 0/225 |
| 29.92M | 114.15 MiB | 17.96 ms | 11.02 ms | 0/225 |
| 50.68M | 193.34 MiB | 26.90 ms | 10.88 ms | 1/225 |
| 98.20M | 374.60 MiB | 52.66 ms | 19.84 ms | 5/225 |

上述测试使用相同 225 个可见局面、单 CPU 线程和相同动作排序，不含特征编码以及 Showdown 搜索。98.20M 的 BF16 权重占用 187.30 MiB，精度切换中出现改选的最大 FP32 分差为 0.00337。资料可用同一命令在 M4 Pro 上分别测 CPU 与 MPS。 [FP32 同批记录](benchmark_results/policy-lab/scaling-all-sizes-cpu-fp32.json) [BF16 同批记录](benchmark_results/policy-lab/scaling-all-sizes-cpu-bf16.json)

## Reg I 向量化自我对弈 · 1.11M 到 98.06M

在 Windows 安装固定的 Pikapro 0.2.0 到研究专用目录。144 个全新池的机制核验在现有 Showdown 和 Rust 中重放相同的行动。2,431 次行动前的己方 HP、PP、强制换人和所比较的公开事件一致，最终胜者 144/144 一致。公开流与 Rust 旁观者日志的 HP 表示不同，比较公开事件时省去 HP 字段，精确己方 HP 则在各自请求中比较。样本未穷尽 Reg I 机制。 [版本来源](https://pypi.org/project/pikapro/0.2.0/) [机制对照](benchmark_results/policy-lab/pikapro-parity-dev144/report.json)

五档预览和战斗联合策略／价值网络从随机初始化，用同一规模的 PPO 自我对弈、每档 240 次采样更新。先用三类合法 Draft 策略产生 4,096 个训练卡池和 256 个分离卡池。训练时采用终局奖励、双方各自可见的观察与无太晶化的合法联合动作掩码。五档累计 **374,342** 场终局、**8,770,130** 个行动决策，训练墙钟合计 **343.31 秒**。60 回合截断单独计数。CUDA 张量分配峰值随容量从约 0.22 GiB 升到 1.92 GiB，API 花费 USD 0。 [分割和赛队登记](benchmark_results/policy-lab/pikapro-course-data-train4096-held256/registration.json) [训练实现](pokemon_agent/research_policy/pikapro_selfplay.py)

| 参数 | 自我对弈终局 | 训练墙钟 | Native 留出对 Random，0／120／240 步 | Showdown 完整比赛对 Joint，95% 卡池配对区间 | Windows 单线程 Battle P95 |
| --- | ---: | ---: | ---: | --- | ---: |
| 1.11M | 72,163 | 34.11 秒 | 262／447／477，共 512 局 | 20/128（15.63%，9.38%–21.88%） | 0.93 ms |
| 12.15M | 75,169 | 44.88 秒 | 246／450／439，共 512 局 | 25/128（19.53%，13.28%–26.56%） | 2.73 ms |
| 29.82M | 76,315 | 54.90 秒 | 217／459／469，共 512 局 | 15/128（11.72%，7.03%–17.19%） | 5.13 ms |
| 51.52M | 75,970 | 85.12 秒 | 200／464／454，共 512 局 | 17/128（13.28%，7.81%–18.75%） | 7.40 ms |
| 98.06M | 74,725 | 124.30 秒 | 244／456／453，共 512 局 | 19/128（14.84%，9.38%–21.09%） | 12.05 ms |

每条曲线独立生成训练行动，五组总行动量介于 175.04 万至 175.67 万。每档只有一个训练种子。Native 留出对照固定 Draft 后在 Rust 中进行 Preview 和 Battle。640 场 Showdown 开发赛另选 64 个新池，完整执行 Draft、Preview 和 Battle。双方共用 Joint 选秀，候选模型用公开战斗日志和自己的请求接管 Preview 与 Battle。共 640 次阵容及 5,244 次战斗决策投影到合法菜单，零回退、非法提交或时钟事件，整赛墙钟 50.50 秒。12.15M 比 1.11M 多赢 5 场，配对差 +3.91 pp（−3.13 至 +11.72）。其余三档相对小模型的区间也均包含零。固定训练轮数的从零镜像自我对弈未见单调容量收益，且对 Joint 的胜率尚低。Windows 延迟包含玩家通道重建与合法动作投影，Mac 延迟仍需实机测量。 [整赛锁与逐局数据](benchmark_results/policy-lab/pikapro-policy-scale-dev64/report.json) [Showdown 接入](pokemon_agent/research_policy/pikapro_matches.py)

### 公开阵容特征消融

在合成对照中只把 Incineroar 的 Parting Shot 换成 Taunt。原始 1,688 维浮点向量在 Preview 和首回合完全相同，首回合合法掩码也相同。该编码没有招式标识，可能让具有不同效果的同属性招式在输入里重合。课程卡固定了种族、招式和配置，因此加上整个 Draft 的双方六人卡牌标识可向模型提供已公开的队伍信息。确认 61 个不同卡池的 760 次 Preview 请求都与可见阵容一致。 [编码说明](https://github.com/spedr/pikapro-engine/blob/0bfff72d3b6a15ce56a226655b8fce45a15d3016/docs/python/encoders.md) [实测重合和阵容核验](benchmark_results/policy-lab/pikapro-representation-v1.json)

两组共享同一个 12,407,386 参数架构、初始化种子、240 次更新、训练卡池和预算。一组加入公开卡牌标识，一组把额外输入屏蔽为零。两组合计 146,917 场自我对弈终局、3,510,520 次行动、68.37 秒训练墙钟。512 场新卡池完整对照用时 26.26 秒，零回退及计时事件。 [试验和逐局结果](benchmark_results/policy-lab/pikapro-roster-feature-dev128/report.json)

| 公开阵容标识 | 对 Joint 完整胜率，95% 配对区间 | Windows Battle P95 |
| --- | --- | ---: |
| 屏蔽 | 33/256（12.89%，8.98%–16.80%） | 2.53 ms |
| 可见 | 31/256（12.11%，8.59%–16.02%） | 2.58 ms |

配对差 −0.78 pp（95% 卡池区间 −6.25 至 +4.69）。单加全队卡牌标识没有实测收益。动态绑定当前宝可梦、招式与行动，连同强策略教师和历史对手群，是下一组可单独检验的训练变量。 [配对增量](benchmark_results/policy-lab/pikapro-roster-feature-dev128/roster-ablation.json)

## 合法招式监督与学习器落子分布

在 2,048 个训练池与 192 个留出池跑 3,920 场新比赛，教练覆盖 Joint、Forecast 和 Forecast-replies。同策略对局每池只收一次，异策略对局交换席位。另逐行动重放并验明 172 场历史开发比赛，冻结冠军与对手的标签按各自可见请求采集。合计 80,636 次决策，80,589 次通过动作投影检查。训练 73,968 条，留出 6,621 条。收集用时 37.66 秒。采集器首版在提交之后读取合法掩码，Pikapro 当时已结束请求，训练数据校验拒收该批。修正后在另一批卡池采集并加入回归测试。 [训练登记](benchmark_results/policy-lab/pikapro-imitation-clean2048-held192/registration.json) [数据核验](benchmark_results/policy-lab/pikapro-imitation-clean2048-held192/completed.json)

两组都从等容量的 PPO 父权重开始，优化合法动作交叉熵和终局价值损失。12,409,546 参数的架构保持一致。可见组读取当前四个位置的成员标识与两个己方行动槽的招式名。屏蔽组输入同形状的零。900 次更新后，两组在留出决策上分别为 24.80% 与 28.29% Top-1。用两个分别独立登记的 128 池组做 1,536 场完整换座对照。 [Joint 完整对照](benchmark_results/policy-lab/pikapro-imitation-joint-dev128/report.json) [Forecast-replies 完整对照](benchmark_results/policy-lab/pikapro-imitation-forecast-replies-dev128/report.json)

| 对手 | PPO 父版 | 屏蔽动作标识 | 可见动作标识 | 可见较屏蔽，95% 配对区间 |
| --- | ---: | ---: | ---: | --- |
| Joint | 36/256 | 24/256 | 36/256（14.06%） | +4.69 pp（0.00 至 +9.38） |
| Forecast-replies | 26/256 | 24/256 | 33/256（12.89%） | +3.52 pp（−0.78 至 +8.20） |

对模拟分布偏移另做一次对照。把前一阶段按内部留出 NLL 选定的 450 步动作标识模型放进 Showdown 实际落子，在 1,024 个另选训练池和 128 个独立留出池上交换席位对战。保留同一局面中 Forecast-replies 推荐的合法动作与实战终局，共 2,304 场，24,288 次决策，41.25 秒，模型推荐与教练不同的有 18,062 次。续训两组分别以 0% 与 35% 概率采样新训练标注，每组 600 步。该设计借用了 DAgger 在学习器访问状态上增加标注的思路。 [DAgger 论文](https://proceedings.mlr.press/v15/ross11a.html) [续训数据](benchmark_results/policy-lab/pikapro-onpolicy-train1024-held128/completed.json)

| 对手 | 450 步起点 | 旧数据续训 | 混合学习器轨迹 | 混合较旧数据续训，95% 配对区间 |
| --- | ---: | ---: | ---: | --- |
| Joint | 37/256 | 43/256（16.80%） | 26/256（10.16%） | −6.64 pp（−11.33 至 −1.56） |
| Forecast-replies | 35/256 | 40/256（15.63%） | 37/256（14.45%） | −1.17 pp（−6.25 至 +3.91） |

第二批同样另用两个 128 池组做 1,536 场完整对照。混合组在学习器分布的留出 NLL 从旧数据续训的 2.521 降到 2.367，但对 Joint 的胜率下降。四个续训检查点合计 3,000 次梯度更新，GPU 拟合墙钟合计 10.20 秒。在四组整赛中没有非法提交、回退、时钟代选或判负，单线程 Battle P95 约 2.53–3.18 ms。API 花费 USD 0。 [配对效应](benchmark_results/policy-lab/pikapro-supervised-paired-v1.json) [Joint 续训对照](benchmark_results/policy-lab/pikapro-onpolicy-joint-dev128/report.json) [Forecast-replies 续训对照](benchmark_results/policy-lab/pikapro-onpolicy-forecast-replies-dev128/report.json)

### 可移植单步推理测试

同一批 512 个留出决策测得 Windows P95 如下。这里计入传输、模型和合法掩码，通道解析与 Showdown 独立报告。CPU 使用单线程。本批还有 Showdown 开发进程在运行。FP32 与低精度各用同一权重，动作变化相对同批 CPU FP32。 [CPU FP32](benchmark_results/policy-lab/pikapro-portable-profile-cpu-float32-v1.json) [CPU BF16](benchmark_results/policy-lab/pikapro-portable-profile-cpu-bfloat16-v1.json) [CUDA FP16](benchmark_results/policy-lab/pikapro-portable-profile-cuda-float16-v1.json)

| 模型 | CPU FP32 | CPU BF16，动作变化 | CUDA FP16，动作变化 | 16 位权重 |
| --- | ---: | ---: | ---: | ---: |
| 12.41M 动态动作标识 | 3.07 ms | 2.14 ms，7/512 | 0.88 ms，1/512 | 23.67 MiB |
| 98.06M 自我对弈 | 17.43 ms | 12.23 ms，1/512 | 4.50 ms，1/512 | 187.04 MiB |

同一脚本可使用 PyTorch CPU 或 MPS，检查点以 CPU 载入后再移动设备。M4 Pro 仍须在实机测量。默认比赛实验继续使用 FP32，低精度的胜率影响待验证。 [可移植推理命令实现](pokemon_agent/research_policy/pikapro_inference.py)

## 固定对手联赛的 PPO 续训

对 12,409,546 参数的动作标识屏蔽版从第 450 步监督检查点进行 PPO 续训。对手冻结为同一个起点及两档历史 PPO 策略。用 1,537 个新训练池持续轮换对手与座位，另留 129 个池做 Rust 内部诊断。每一侧均以自身视角推理，合法掩码对双方排除太晶，使用终局胜负奖励。独立入口试过 Rust 内建启发式，在 782 个模拟终局的短测中观察到太晶使用，所以联赛采用三档能够限制双方动作的外置策略。 [选秀与分池登记](benchmark_results/policy-lab/pikapro-league-data-v1/registration.json) [联赛实现](pokemon_agent/research_policy/pikapro_league.py) [固定加速器接口](https://github.com/spedr/pikapro-engine/tree/0bfff72d3b6a15ce56a226655b8fce45a15d3016)

RTX 4090 完成 180 批 rollout 和 4,320 个梯度小批次。记录 178,739 场 Rust 战斗终局、88 场截断和 1,968,747 次学习器决策。训练墙钟 45.30 秒，模拟与采样 24.86 秒，梯度更新 18.79 秒，CUDA 张量分配峰值 678.50 MiB。在固定 Draft 的 129 个留出池上，三个本地策略各换座 258 場。起点分别胜 128、105 和 97 场，终点分别胜 165、129 和 145 场。这里对手来自训练联赛，度量的是未用卡池的迁移。 [完整学习曲线](checkpoints/policy-lab/pikapro-league-warm-v1/training.json)

预先比较监督起点与第 180 步检查点，分别用另一组 128 个新池对阵 Joint 与 Forecast-replies。两组共 1,024 场完整 Showdown，均沿用 Joint Draft，并由对应模型接管 Preview 和 Battle。 [逐池差](benchmark_results/policy-lab/pikapro-league-paired-v1.json)

| 对手 | 监督起点 | 联赛 PPO | 95% 配对胜率增量 |
| --- | ---: | ---: | ---: |
| Joint | 32/256（12.50%） | 43/256（16.80%，12.50%–21.09%） | +4.30 pp（−1.17 至 +9.77） |
| Forecast-replies | 25/256（9.77%） | 49/256（19.14%，14.84%–23.83%） | +9.38 pp（+3.91 至 +14.84） |

Windows 单线程 Battle P95 分别为 2.81 和 2.88 ms，模型执行 512 次 Preview 及 4,112 次 Battle，未发生回退或时钟事件。两组完整对战墙钟分别为 29.72 和 32.97 秒，API 花费 USD 0。同容量下，联赛续训在 Forecast-replies 上有明确的配对增量。直接由网络决策的绝对胜率仍低。进一步比较容量时也需要保留对手分布和奖励配方。 [Joint 结果](benchmark_results/policy-lab/pikapro-league-joint-dev128/report.json) [Forecast-replies 结果](benchmark_results/policy-lab/pikapro-league-forecast-dev128/report.json)

### 同起始策略的容量对照

从同一监督检查点出发，保留原始 6 层以及另增 11、24 层两档。新增残差层的末层输出初始化为零，训练前保持相同输出。三档使用同一训练池、固定对手、PPO 轮数、合法动作掩码及第二个训练随机种子，再在另两组 128 池上分别对 Joint 和 Forecast-replies 完成同池换座。以完整对局的胜率差判断更大的容量是否值得相应的训练与推理成本。

在 512 个留出局面上，三档初始策略和价值输出逐项完全一致。三档合计跑完 535,733 场 Rust 战斗终局、约 590.73 万次学习器决策及 1,536 场 Showdown 整赛。所有区间均按卡池自助采样。 [初始输出核对](benchmark_results/policy-lab/pikapro-league-capacity-matched-start.json) [数据和配对差](benchmark_results/policy-lab/pikapro-league-capacity-v1.json) [容量、胜率与计算曲线](benchmark_results/policy-lab/pikapro-league-capacity-v1.png)

| 容量 | RTX 4090 训练时间、峰值张量 | 对 Joint 胜率，95% 区间 | 对 Forecast-replies 胜率，95% 区间 | Windows 单局面 Battle P95 |
| --- | --- | --- | --- | --- |
| 12.41M | 54.52 s，678 MiB | 43/256（16.80%，12.50%–21.48%） | 53/256（20.70%，15.63%–25.78%） | 2.75–2.88 ms |
| 30.11M | 74.71 s，1,027 MiB | 43/256（16.80%，12.50%–21.09%） | 42/256（16.41%，12.11%–20.70%） | 5.68–5.94 ms |
| 51.03M | 103.70 s，1,532 MiB | 48/256（18.75%，14.45%–23.05%） | 40/256（15.63%，11.72%–19.92%） | 9.24–9.44 ms |

51.03M 较 12.41M 的配对整赛差对 Joint 为 +1.95 pp（95% 区间 −2.73 至 +6.64），对 Forecast-replies 为 −5.08 pp（−10.94 至 +0.78）。固定约 197 万动作与当前 PPO 配方时，增加深度明显提高了算力成本，胜率未呈单调提升。51.03M 裸权重约占 194.67 MiB（FP32）或 97.33 MiB（16 位）。这是部署容量估计，Mac 的端到端时钟仍待实机测量。此轮 API 花费 USD 0。 [逐局 Joint](benchmark_results/policy-lab/pikapro-league-capacity-joint-dev128/report.json) [逐局 Forecast-replies](benchmark_results/policy-lab/pikapro-league-capacity-forecast-dev128/report.json)

### Preview 与 Battle 分开使用续训权重

在 128 个另选开发池继续对 Forecast-replies 做四组换座，共 1,024 场完整 Showdown。Joint 固定负责 Draft。四组在 Preview 和 Battle 分别用原监督起点或同一个 12.41M 联赛第 180 步检查点。动作投影保持相同，模型均从各自正常请求和公开协议读取状态。 [登记](benchmark_results/policy-lab/pikapro-league-phase-dev128/registration.json) [四组逐池结果](benchmark_results/policy-lab/pikapro-league-phase-dev128/report.json)

| 使用联赛权重的阶段 | 整赛胜率 | 相对两个阶段均用监督起点，95% 配对增量 |
| --- | ---: | ---: |
| 两阶段均用监督起点 | 21/256（8.20%） | 同池基线 |
| Preview | 29/256（11.33%） | +3.13 pp（−1.56 至 +7.81） |
| Battle | 41/256（16.02%） | +7.81 pp（+2.73 至 +12.89） |
| Preview 与 Battle | 40/256（15.63%） | +7.42 pp（+2.34 至 +12.50） |

同时替换两个阶段的交互为 −3.52 pp（95% 区间 −10.55 至 +3.52）。在此对手上，续训的 Battle 权重在保留相同 Preview 策略时也带来明确增量。批次用时 76.37 秒，全组未发生时钟事件或动作投影回退。该试验使用网络直接选招，和冻结搜索的组合效果仍要单独衡量。 [阶段切换实现](pokemon_agent/research_policy/pikapro_phase_ablation.py)

### 联赛模型的公开动作与续局诊断

从与检查点训练隔离的既有开发报告复现 69 场带轨迹整赛的胜者，在 178 个局面用相同可见请求生成监督、联赛与可见招式模型的合法提名。每个分支的第一步在对手提交动作前独立采样，再用 Joint 或限时公开搜索续局至终局。两个续局共享相同的 8 个新随机种子。轨迹采样偏向输局，实验共 10,032 条模拟终局、墙钟 357.43 秒。 [样本锁与续局](benchmark_results/policy-lab/pikapro-nomination-replay-v1/audit.json)

公开搜索续局下，联赛提名较监督起点 **+4.56 pp**（95% 池级区间 **+0.44 至 +8.90**），较冻结实录动作 **−12.82 pp**（**−18.89 至 −7.36**）。在一个独立模拟半样本筛选联赛备选、另半样本计分并对调后，相对冻结动作增量 **+2.07 pp**（**+0.37 至 +4.22**）。模拟分支在隔离引擎中恢复真实状态用于计分，提名模型只读玩家请求与公开日志。带分支筛选的完整换座对照与这些诊断结果分开报告。 [同宽整赛登记](benchmark_results/policy-lab/pikapro-league-search-dev12/registration.json)

### Windows 和 Apple Silicon 的相同推理入口

核实 PyPI 的 Windows x64 与 macOS ARM64 wheel 来自同一个签发提交。25 份共用 Python 接口文件逐字节相同，运行时导入前检查所有包文件的哈希、版本与动作索引。新入口在 Windows 上实跑 **48 场**换座，CPU 与 CUDA 各为 7/24，24 个配对决策轨迹指纹全等，两侧零动作投影回退与时钟事件。此次并发负载下 Battle P95 为 CPU 7.01 ms、CUDA 4.02 ms。macOS ARM64 wheel 已保存和校验，M4 Pro 实机 CPU/MPS 推理与完整比赛仍待验证。 [PyPI 发布及签名元数据](https://pypi.org/project/pikapro/0.2.0/#files) [静态核验](benchmark_results/policy-lab/pikapro-cross-platform-wheel-audit-v1.json) [Windows 整赛](benchmark_results/policy-lab/pikapro-portable-windows-dev12/report.json)

同一入口支持显式选择本机 CPU、CUDA 与 MPS。M4 Pro 复现时，用 CPython 的 ARM64 解释器，把审查 wheel 安装到专属目录，按研究工作树已有锁文件安装 Showdown 与 PyTorch，再用同一检查点运行 `pokemon_agent.research_policy.pikapro_portable bench`。用 `--device cpu --device mps` 比较 P95 和逐局轨迹。 [可运行入口](pokemon_agent/research_policy/pikapro_portable.py)

### 固定容量下的训练卡池与训练量对照

两组使用同一个 12.41M 监督起点、相同 PPO 配方、训练种子与三个冻结对手。新采集的 12,289 个训练池中，前 1,537 个也是小数据组的全部训练池。另有 129 个共同内部留出池。两个训练组在第 180 和 720 批提取检查点，连同监督起点，在各 192 个新池对 Joint 与 Forecast-replies 做 3,840 场完整换座 Showdown。 [数据登记](benchmark_results/policy-lab/pikapro-league-data-scale12289-v1/registration.json) [配对结果](benchmark_results/policy-lab/pikapro-league-data-scale-v1.json) [数据和算力曲线](benchmark_results/policy-lab/pikapro-league-data-scale-v1.png)

初始两个权重与监督起点逐张量一致。两组训练分别有 3,072 和 24,386 种实际六人阵容。共同内部留出的 129 个双方阵容组合均未出现在训练，大组训练和内部留出有一支单独的六人阵容相同。 [实际阵容与初始权重核对](benchmark_results/policy-lab/pikapro-league-data-scale-roster-audit-v1.json)

| 训练池与采样批数 | 对 Joint | 对 Forecast-replies |
| --- | ---: | ---: |
| 监督起点 | 46/384（11.98%） | 31/384（8.07%） |
| 1,537 × 180 | 64/384（16.67%） | 62/384（16.15%） |
| 1,537 × 720 | 73/384（19.01%） | 62/384（16.15%） |
| 12,289 × 180 | 65/384（16.93%） | 71/384（18.49%） |
| 12,289 × 720 | 81/384（21.09%） | 70/384（18.23%） |

12,289 池组训练 720 批后，较相同监督起点对 Joint 提高 **9.11 pp**（95% 配对区间 **+4.69 至 +14.06**），对 Forecast-replies 提高 **10.16 pp**（**+5.73 至 +14.58**）。同一大数据组从 180 增至 720 批，对 Joint **+4.17 pp**（**0.00 至 +8.59**），对 Forecast-replies **−0.26 pp**（**−4.43 至 +3.91**）。两个预算下扩充训练池的配对区间均跨零。续训相对监督起点的收益再次出现，扩充卡池和继续增加采样的独立收益尚不稳定。 [Joint 逐局](benchmark_results/policy-lab/pikapro-league-data-scale-joint-dev192/report.json) [Forecast-replies 逐局](benchmark_results/policy-lab/pikapro-league-data-scale-forecast-dev192/report.json)

RTX 4090 两组累计训练 **558.75 秒**，采样 **1,448,998 场 Rust 战斗终局**、568 场截断和 **15,694,634 次学习器决策**。CUDA 张量分配峰值均为约 678 MiB。两批 Showdown 用时 282.28 秒，无非法提交、时钟事件或动作投影回退。最大数据组第 720 批在并发 Windows 环境的 Battle P95 为 4.21–5.47 ms。API 花费 USD 0。 [小数据训练记账](checkpoints/policy-lab/pikapro-league-scaled-1537-v1/training.json) [大数据训练记账](checkpoints/policy-lab/pikapro-league-scaled-12289-v1/training.json)

### 固定观测与预算，改变教师谱系

在 768 个训练池和 128 个内部留出池完成 1,792 场换座 Showdown，耗时 188.79 秒。实际轨迹由 Joint 或 Forecast 对 Forecast-replies 产生。在同一玩家视图上，Forecast-replies 和课程版 Champions Lab Search 分别给出合法 Battle 标签。两个数据集的观测、动作掩码、结局和留出分区逐项相同。训练部分 15,439 行，留出 2,541 行，标签分别改变 9,068 和 1,488 行。Preview 共用实际落子。价值目标是实际轨迹的终局，对未执行的教师招式没有反事实终局标签。 [注册与逐片校验](benchmark_results/policy-lab/pikapro-teacher-mix-train768-held128/registration.json) [同数据核验](benchmark_results/policy-lab/pikapro-teacher-mix-train768-held128/pairing-audit.json)

两组从同一个 12.41M 监督权重出发，从 89,407 个训练位置按相同采样权重各做 720 步、每步 512 行。新增教师样本采样概率为 35%。RTX 4090 两组共约 7 秒，峰值 CUDA 张量约 1,016 MiB。外部教师自己的留出交叉熵在 360 步时从 3.124 降至 2.989，720 步时回到 3.017。对应留出价值 MSE 从 0.795 升到 0.827。整赛使用另抽开发池。 [本地教师训练记录](checkpoints/policy-lab/pikapro-mix-forecast-replies/training.json) [外部教师训练记录](checkpoints/policy-lab/pikapro-mix-champions-lab-search/training.json)

四种对手各用不同的新池，共 448 池、2,688 场完整换座。表中比较列为外部教师减同预算本地教师，按池配对。 [逐对手结果](benchmark_results/policy-lab/pikapro-teacher-mix-paired-v1.json)

| 测试对手 | 监督起点 | 本地教师 | 外部教师 | 配对差（95% 区间） |
| --- | ---: | ---: | ---: | --- |
| Joint | 31/256 | 31/256 | 29/256 | −0.78 pp（−5.47 至 +3.91） |
| Forecast-replies | 18/256 | 26/256 | 31/256 | +1.95 pp（−2.73 至 +6.64） |
| Champions Lab Search | 15/192 | 17/192 | 16/192 | −0.52 pp（−5.21 至 +4.17） |
| EZPE | 24/192 | 20/192 | 16/192 | −2.08 pp（−6.25 至 +1.56） |

外部教师相对共同起点在 Forecast-replies 增加 5.08 pp（95% 配对区间 +0.78 至 +9.38），相对同预算本地教师的四个区间均跨零。在未用于训练的 EZPE 上相对起点下降 4.17 pp（−8.85 至 +1.04）。未出现非法提交或时钟代选。四批墙钟合计 413.83 秒，有并发重叠。外部标签提供了明显不同的行动分布。现有混合比例和硬标签目标下缺乏泛化收益，暂缓扩大教师标签或参数规模。

### 从搜索实际访问的叶节点学习终局价值

在 384 个训练池和 120 个留出池上完成 1,008 场换座 Showdown，9950X 采集墙钟 **429.37 秒**。训练实战轨迹覆盖 Forecast-replies 与 Champions Lab Search，EZPE 只进入留出。936 个可用局面分别从玩家视角重建一个合法假设，使用新的随机源推演最多 6 项己方选择与 4 项对手回复。沿同一搜索内核记录实际到达的一层和两层叶节点，再用两种同源的 Node 续局策略各做四次配对随机推演。模型特征、原评价和终局标签全部来自假设模拟，实际对手未公开的阵容和真实后续随机状态不进入。累计 **316,728 条终局续局**，另有 3,432 个已终局叶节点。 [数据登记与完成计数](benchmark_results/policy-lab/public-leaf-train384-held120/) [公开搜索一致性测试](tests/test_external_opponent.py)

每种网络用 25,841 个训练叶节点做 2,500 次更新，另外 4,437 个按池分离的叶节点用于选轮次。相对目标增加同一局面、同一对手回复、同一深度下 62,628 对候选的终局概率差。留出为 9,313 个非终局叶节点、225 个可比较局面和 118 个有样本的卡池。RTX 4090 三组共约 14.08 秒，峰值 CUDA 分配约 55.71 MiB。API 花费 USD 0。 [模型和拟合曲线](checkpoints/policy-lab/public-leaf-v1/report.json)

| 参数与目标 | 留出 NLL | 相对原评价器的配对模拟终局差，95% 卡池区间 |
| --- | ---: | --- |
| 9,217，绝对终局值 | 0.4155 | +0.88 pp（−0.22 至 +2.00） |
| 9,217，加入相对目标 | 0.4134 | +0.83 pp（−0.23 至 +1.84） |
| 30,113，加入相对目标 | 0.4118 | +0.85 pp（−0.27 至 +1.99） |

同容量下加入相对目标的配对差为 −0.05 pp（−0.46 至 +0.38）；增至 30,113 参数的额外配对差为 +0.02 pp（−0.68 至 +0.71）。9,217 参数配对版单独对训练外 EZPE 的模拟终局差为 +1.57 pp（+0.08 至 +3.22）。改用更宽的网络降低了留出误差，局部选招收益未可靠增加。Windows 单局面、48 条深度二分支的 16 次交替测量中，P95 从原评价的 331.03 ms 增至 342.42 ms。这里的计时包括完整分支模拟，Mac 实机推理尚待验证。固定开局的 128 场四对手整赛中，两组同胜 57/64，配对差 0.00 pp（−6.25 至 +7.81）。 [模型间配对](benchmark_results/policy-lab/public-leaf-paired-capacity-v1.json) [Windows 运行成本](benchmark_results/policy-lab/public-leaf-windows-depth2-profile.json) [整赛核验](benchmark_results/policy-lab/public-leaf-fixed-dev8/matched-setup-audit.json)

mewstruck 的固定方法文档给出了不同路线的外部参照。作者报告用逐宝可梦、招式和场地 token 训练约 7M 至 24M 参数的不同代网络，使用终局奖励的历史策略联赛，并单独消融搜索。其搜索价值蒸馏未带来收益，对手阵容信念质量则有明显影响。这提示下一轮优先比较结构化观测和对手信念输入，再用等规模采样验证容量。作者的 Reg M-C 数据与课程卡池和胜率分开登记。 [作者方法与消融](https://github.com/pkmnbotguy/pkmn_stuff/blob/68b3874ad79b987bc384850550679d1c4e7e0216/docs/METHOD.md)

### 同一观测下的按宝可梦分组表示

用固定 Pikapro 0.2.0 的 1,688 维合法玩家编码。现场核对了 12 个宝可梦行的起点和场地位置。结构化版每只宝可梦一个 token，场地和双方条件另作一个 token。用 7 层注意力交换信息，屏蔽尚无观测的行。与平坦残差 MLP 共享原始字段、同一动作约束、采样序列和策略／终局价值损失。 [字段定义](https://github.com/spedr/pikapro-engine/blob/0bfff72d3b6a15ce56a226655b8fce45a15d3016/docs/python/encoders.md) [实机列校验](benchmark_results/policy-lab/pikapro-entity-layout-v1.json) [隐行与批大小回归](tests/test_pikapro_entities.py)

复用既有的 73,968 条开发训练决策和 6,621 条内部留出决策。两组从零训练，各执行 2,400 步、批量 384，均按同一留出 NLL 规则选权重。11.25M 平坦版于第 400 步取得留出 NLL 2.6220，整段 GPU 拟合 9.05 秒；11.86M 结构化版于第 1,600 步取得 NLL 2.2952，整段 34.64 秒。CUDA 张量峰值分别约 848 和 1,317 MiB。此对照固定数据和总更新数，参数量相差约 5.36%，实际训练时间不同。 [训练和模型](checkpoints/policy-lab/pikapro-entity-v1/report.json)

三个对手各用 96 个不同的新池，三组共 **1,728 场完整换座**。三个模型都接管各自的 Preview 和 Battle，Draft 使用 Joint。

| 完整整赛对手 | 平坦监督 | 结构化监督 | 此前 12.41M 联赛版 | 结构化相对平坦，95% 卡池配对区间 |
| --- | ---: | ---: | ---: | --- |
| Joint | 21/192 | 47/192（24.48%） | 35/192 | +13.54 pp（+7.29 至 +19.27） |
| Forecast-replies | 14/192 | 34/192（17.71%） | 36/192 | +10.42 pp（+4.69 至 +16.15） |
| EZPE | 11/192 | 36/192（18.75%） | 39/192 | +13.02 pp（+6.77 至 +19.79） |

结构化监督对先前联赛版的配对区间仍全部跨零。三个对手上的 Windows 单线程 Battle P95 为 11.69–12.61 ms，无计时事件。另用 16 个新池分别跑 Windows CPU 与 CUDA，32 个换座场次的逐次动作哈希全部相同，Battle P95 为 9.98 与 9.75 ms。M4 Pro 实测仍待完成。已开始相同联赛采样量的两种架构 PPO 续训，以及冻结搜索中单个候选的整赛增量验证。 [胜率与配对统计](benchmark_results/policy-lab/pikapro-entity-paired-results-v1.json) [跨设备整赛](benchmark_results/policy-lab/pikapro-entity-portability-dev16/report.json) [搜索融合登记](benchmark_results/policy-lab/pikapro-entity-search-dev8/registration.json)

结构化网络的第 180 批 PPO 权重产生于 **139,010 场 Rust 终局**、45 场截断及 **1,464,184 次模型采样决策**，RTX 4090 墙钟 191.52 秒。再用两个各 96 个新池的独立组做 1,152 场完整 Showdown，和结构化监督起点、上代联赛版配对。相对自己的监督起点，对 Joint 从 37/192 到 **52/192（27.08%）**，配对差 **+7.81 pp（+0.52 至 +15.10）**。对 EZPE 从 39/192 到 **43/192（22.40%）**，差 **+2.08 pp（−4.17 至 +8.33）**。相对上代联赛版，两组均未观察到可靠差异。待收齐两种架构各 360 批后的端到端对照。 [强化学习配对](benchmark_results/policy-lab/pikapro-entity-ppo180-paired-v1.json) [拟合和完整赛曲线](benchmark_results/policy-lab/pikapro-entity-learning-curve-v1.png)

两种架构均已完成 360 批，各用 12,289 个已登记训练池和同一组冻结联赛对手。续训合计 **543,116 场 Rust 终局、5,882,145 次学习器采样决策**，总墙钟 472.02 秒。结构化版耗时 385.44 秒、训练张量峰值约 2,091 MiB，平坦版为 86.58 秒和约 580 MiB。该设计等采样批次，计算成本随架构变化。 [平坦续训](checkpoints/policy-lab/pikapro-entity-league-flat-v1/training.json) [结构化续训](checkpoints/policy-lab/pikapro-entity-league-entity-v1/training.json)

360 批权重在另外 288 个开发池上完成 **2,880 场完整换座 Showdown**。Joint、Forecast-replies 和独立 EZPE 各用 96 个不重叠的池。五组均使用 Joint Draft，权重用于 Preview 和 Battle。每一列的增量使用同一对手的卡池配对，区间为 95%。 [逐局来源、各权重胜率及配对区间](benchmark_results/policy-lab/pikapro-entity-ppo360-paired-v1.json)

| 对手 | 结构化 360 批胜率，95% 区间 | 相对结构化监督起点 | 相对平坦 360 批 | 相对前代 720 批 |
| --- | --- | --- | --- | --- |
| Joint | 55/192（28.65%，22.92%–34.38%） | +13.02 pp（+6.25 至 +19.79） | +10.94 pp（+4.17 至 +18.23） | +10.42 pp（+2.60 至 +18.23） |
| Forecast-replies | 47/192（24.48%，18.75%–30.21%） | +3.12 pp（−4.17 至 +10.42） | +8.85 pp（+1.56 至 +15.62） | +5.73 pp（−0.52 至 +12.50） |
| EZPE | 42/192（21.88%，16.67%–27.60%） | +2.60 pp（−4.69 至 +9.90） | +4.17 pp（−3.12 至 +11.46） | +6.25 pp（−0.52 至 +13.02） |

另一次 180 批测试用了不同的开发池，无法从两张表直接判断从 180 增至 360 批的收益。三组 360 批评测的墙钟合计 394.17 秒，存在并发重叠。结构化权重的 Windows Battle P95 为 11.87–13.23 ms。整赛未消耗 API。结果支持继续测试结构化策略的容量，并在相同卡池和相同搜索预算下验证提名收益。独立外部策略上的强化收益仍不确定。 [本批池指纹核查](benchmark_results/policy-lab/entity-and-draft-pool-audit-v1.json)

### 固定结构化深度的四档宽度对照

固定七层、八注意力头、可见输入、数据和优化器，改变宽度 448、720、928、1,328。四组各做 2,400 步、批量 384。每 200 步在同一留出集上测量，按留出 NLL 保存等更新预算的最优权重，同时保留拟合墙钟不超过 50 秒的检查点。50 秒包含之前的验证和保存开销，比较的是运行上限。 [训练锁](checkpoints/policy-lab/pikapro-entity-width-scale-v1/registration.json)

四组等更新权重均将进入完整比赛，不根据留出误差淘汰。测试预先分配给 Joint、Forecast-replies 与独立 EZPE，各 96 个新开发池，共 2,304 场完整换座。选秀固定为 Joint，网络负责 Preview 和 Battle。各组保存包括搜寻之外的单步行动计时。后续检查点只在同预算的搜索融合开发对照通过后考虑锁定。

四组拟合已完成，合计 **293.25 秒**，每组 **921,600 次样本抽取**，原始数据仍为 73,968 个训练位置与 6,621 个留出位置。四档全预算权重均选于第 1,600 步。100.59M 的终局价值 MSE 较低，动作 NLL 较高。固定数据和优化配方下，扩大宽度提高了成本，教师动作拟合没有改善。 [完整训练曲线](checkpoints/policy-lab/pikapro-entity-width-scale-v1/report.json)

| 参数 | 留出动作 NLL | 留出终局价值 MSE | 50 秒上限内最低动作 NLL | RTX 4090 训练段 | CUDA 张量峰值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11,856,962 | 2.2952 | 0.7147 | 2.2952 | 31.75 秒 | 1,315 MiB |
| 30,022,210 | 2.3654 | 0.6846 | 2.3654 | 51.81 秒 | 2,035 MiB |
| 49,504,322 | 2.4088 | 0.7262 | 2.4088 | 73.92 秒 | 2,626 MiB |
| 100,589,122 | 2.4745 | 0.6646 | 2.5494 | 135.77 秒 | 3,969 MiB |

已完成全部 **2,304 场**完整换座，三批各自墙钟合计 666.89 秒，含并行重叠。每个胜率均来自独立的 96 池／192 场，区间按池配对。 [逐组胜率和 95% 区间](benchmark_results/policy-lab/pikapro-entity-width-paired-v1.json) [规模曲线](benchmark_results/policy-lab/pikapro-entity-width-curve-v1.png)

| 参数 | Joint | Forecast-replies | EZPE 课程适配 | Windows Battle P95 |
| --- | ---: | ---: | ---: | ---: |
| 11.86M | 35/192（18.23%） | 40/192（20.83%） | 28/192（14.58%） | 6.84–10.66 ms |
| 30.02M | 42/192（21.88%） | 34/192（17.71%） | 27/192（14.06%） | 14.27–21.72 ms |
| 49.50M | 36/192（18.75%） | 26/192（13.54%） | 42/192（21.88%） | 22.59–34.11 ms |
| 100.59M | 34/192（17.71%） | 26/192（13.54%） | 37/192（19.27%） | 43.63–65.18 ms |

49.50M 相对 11.86M 对 EZPE 增加 **7.29 pp**（95% 配对区间 **+0.52 至 +14.58**），对 Forecast-replies 减少 **7.29 pp**（**−14.06 至 −0.52**），对 Joint 为 **+0.52 pp**（−6.77 至 +7.81）。其余容量没有跨对手的稳定改善。各宽度在本轮共用同样规模的示范和训练批次。

100.59M 的 FP32 权重文件为 383.75 MiB，约用 29.92 秒在 Windows CPU 和 CUDA 分别完成 32 场。全部场次的动作轨迹指纹一致，两者均为 4/32，Battle P95 分别为 76.81 和 4.67 ms。Mac 实机内存、MPS 延迟和轨迹一致性待测。所有宽度对局均无时钟或非法动作事件，API 花费 USD 0。 [最大宽度跨设备实测](benchmark_results/policy-lab/pikapro-entity-width-portability-dev16/report.json)

### 11.86M 与 30.02M 的等采样联赛 PPO

30.02M 用 11.86M 已登记的 12,289 个训练池、三个固定联赛对手和同样的 180 批 PPO 设置。30.02M 共经历 **136,397 场 Rust 战斗终局、52 场截断和 1,468,724 次学习器采样决策**，用时 **321.29 秒**，CUDA 张量峰值约 **3,530 MiB**。11.86M 的同批次为 139,010 场终局、45 场截断、1,464,184 次决策和 191.52 秒。各模型的采样轨迹随策略变化。 [30.02M 联赛设置](checkpoints/policy-lab/pikapro-entity-width-w720-ppo180-v1/config.json) [完整续训](checkpoints/policy-lab/pikapro-entity-width-w720-ppo180-v1/training.json)

两组各用 96 个不重叠的新开发池，完成 **1,536 场换座 Showdown**，核对监督起点及两种 PPO 权重。全部合法且无时钟事件。两批各自墙钟合计约 273.21 秒，存在并发重叠。30.02M PPO 的 Windows Battle P95 为 17.49–17.78 ms，11.86M PPO 为 8.42–8.67 ms。 [逐组统计](benchmark_results/policy-lab/pikapro-entity-width-ppo180-paired-v1.json) [新池核验](benchmark_results/policy-lab/pikapro-entity-width-ppo180-pool-audit-v1.json)

| 对手 | 11.86M 监督 → PPO | 30.02M 监督 → PPO | 30.02M PPO 减 11.86M PPO，95% 配对区间 |
| --- | ---: | ---: | --- |
| Joint | 38/192 → 53/192 | 33/192 → 33/192 | −10.42 pp（−17.19 至 −3.65） |
| EZPE | 36/192 → 48/192 | 37/192 → 41/192 | −3.65 pp（−11.46 至 +4.17） |

相对各自监督起点，30.02M 的续训差为 0.00 与 +2.08 pp，两个区间均跨零。两档宽度的续训增量之差也跨零。现有数据支持保留 11.86M 作为联赛主研究线。再次训练更宽网络优先改变数据多样性或优化配方，并在独立外部对手上验证。 [完整配对统计](benchmark_results/policy-lab/pikapro-entity-width-ppo180-paired-v1.json)

### 外部策略实际落子与终局加权

新增两个独立谱系的实际 Showdown 交互。课程版 Champions Lab Search 与 EZPE 轮流对 Joint 和锁定的 11.86M PPO 换座，记录它们实际执行的合法动作、各自玩家可见的局面和终局结果。先在 8 个独立池完成 16 场，152 项决策均成功映射，再登记 3,072 个训练池和 384 个内部留出池。 [实跑校准](benchmark_results/policy-lab/pikapro-external-actual-smoke8/completed.json) [主数据登记](benchmark_results/policy-lab/pikapro-external-actual-train3072-held384/registration.json)

三组从相同 11.86M PPO 权重开始，各 900 步，批量 384。仅旧示范复训为训练步数对照。两个混合组以相同顺序采样相同外部标签，占每批一半。终局加权组沿用原组的策略损失总权重，以终局回报减启动模型的价值估计来改变外部动作的权重。此设计借鉴 AWR，并将额外监督固定为各轨迹中的实录行为。最终权重固定取第 900 步。整赛开发验证另用 Joint、Champions Lab、EZPE 和本轮外部训练未用的 ABRA。 [AWR 论文](https://arxiv.org/abs/1910.00177) [实验实现](pokemon_agent/research_policy/pikapro_external_adapt.py)

采集完成 **6,912 场完整换座**，9950X 上墙钟 **780.05 秒**。共有 68,018 项可见决策，其中 33 项实录动作超出当前原生动作映射，保留的 67,985 项全部通过合法掩码核验。60,428 项归入训练，7,557 项来自按池隔离的内部留出。所有 3,456 个池都留下动作，原生能力的回退和决策数逐项记账。 [采集完成记录](benchmark_results/policy-lab/pikapro-external-actual-train3072-held384/completed.json) [数据分区和合法性核验](benchmark_results/policy-lab/pikapro-external-actual-dataset-audit-v1.json)

三组共抽取 **1,036,800 次训练位置**，CUDA 拟合墙钟合计 **31.70 秒**，峰值张量分配约 **1,824 MiB**。在真实外部留出上，无权重混合的 NLL 为 Champions Lab **3.205**、EZPE **2.650**，仅重训原示范的两个值为 **4.137／3.226**。终局加权组为 **3.226／2.649**。比较双方真实对赛的判断来自另外的卡池。 [训练记录](checkpoints/policy-lab/pikapro-external-actual-adapt-v1/report.json)

在另外 384 个不重叠开发池完成 **3,072 场完整换座**。每个对手有 96 个池，每个权重有 192 场。己方 Draft 都用 Joint，网络负责 Preview 与 Battle。四批墙钟合计 434.30 秒，存在并行重叠。Windows Battle P95 为 7.97–10.62 ms。所有对局合法，无时钟事件或 API 成本。 [逐对手胜率和配对统计](benchmark_results/policy-lab/pikapro-external-actual-adapt-paired-v1.json) [池核验](benchmark_results/policy-lab/pikapro-external-actual-adapt-pool-audit-v1.json)

| 完整赛对手 | 初始 PPO | 原示范续训 | 外部混合模仿 | 外部终局加权 |
| --- | ---: | ---: | ---: | ---: |
| Joint | 50/192 | 51/192 | 52/192 | 59/192 |
| Champions Lab Search | 41/192 | 27/192 | 38/192 | 27/192 |
| EZPE | 29/192 | 34/192 | 42/192 | 41/192 |
| ABRA DODUO | 66/192 | 62/192 | 62/192 | 62/192 |

外部混合模仿相对初始 PPO 对 EZPE 增加 **6.77 pp**（95% 配对区间 **−0.52 至 +14.58**），对补训之外的 ABRA 差 **−2.08 pp**（**−10.94 至 +6.77**）。四种对手每种等权的整体差为 **+1.04 pp**（**−2.99 至 +5.08**）。终局加权对 Champions Lab 下降 **7.29 pp**（**−13.54 至 −1.04**）。保留初始 PPO 作为网络基准。数据改变了模型拟合和个别对局表现，稳定的跨对手增益仍待验证。

### 固定容量下的双槽联合动作头

固定七层 448 维结构化骨干、观测、选卡与动作掩码。稠密头直接计算 1,089 个分数。分解头分别给两槽各 27 项打分，再加一个秩 12 的联合兼容项。360 个 Preview 动作共用相同形式和初始化。因基础编码将 Pokémon 固定在注册行，分解头从全局上下文预测两个槽位的动作，不从行序推断当前出场位置。已核验 729 个 Battle 索引与原生合法索引顺序一致。 [原生动作与行定义](https://raw.githubusercontent.com/spedr/pikapro-engine/0bfff72d3b6a15ce56a226655b8fce45a15d3016/docs/python/concepts.md#actions-and-rows) [本地动作核验](benchmark_results/policy-lab/pikapro-entity-heads-holdout-v1.json)

11,856,962 参数稠密组和 11,844,839 参数分解组各在**同 73,968 个训练位置**执行 2,400 步，每批 384。RTX 4090 拟合分别 **37.23／36.86 秒**，峰值张量 **1,315／1,320 MiB**。稠密组复现旧检查点的全部 95 个张量。内部 Battle Top-1 从 35.42% 到 36.66%，全阶段 NLL 从 2.295 到 2.325。在未用于本次训练的 7,557 条外部留出位置上，Battle Top-1 为 23.64% 和 23.82%，全阶段 NLL 为 3.282 和 3.384。 [拟合曲线](checkpoints/policy-lab/pikapro-entity-heads-v1/report.json) [分阶段及换人留出](benchmark_results/policy-lab/pikapro-entity-heads-holdout-v1.json)

288 个新池、1,728 场完整换座中，稠密监督／分解监督／既有稠密 PPO360 对 Joint 为 **39／41／50** 胜，对 Forecast-replies 为 **33／35／48** 胜，对独立 ABRA 为 **57／57／80** 胜，每组每对手 192 场。两监督组的全部配对区间均跨零。稠密 PPO 对 ABRA 相对稠密监督增加 **11.98 pp**（95% 配对区间 **+3.65 至 +20.31**）。另取 96 个新池、768 场用于阶段拆分。仅替换 Battle 时对 Forecast-replies 从 **31/192** 到 **35/192**，差 **+2.08 pp**（**−4.17 至 +7.81**）。分解头的 Windows CPU 与 CUDA 32 场动作轨迹一致，Battle P95 为 **13.24／6.29 ms**。 [整赛统计](benchmark_results/policy-lab/pikapro-entity-heads-supervised-paired-v1.json) [阶段对照](benchmark_results/policy-lab/pikapro-entity-heads-phase-dev96/report.json) [跨设备对照](benchmark_results/policy-lab/pikapro-entity-heads-portability-dev16/report.json)

再让分解组沿用稠密 180 批 PPO 的 12,289 个训练池、三个固定联赛对手、采样和优化设置。分解组完成 **139,199 场 Rust 战斗终局**、39 场截断、**1,465,527 次学习器采样决策**，RTX 4090 实耗 **192.11 秒**，峰值张量 **2,094 MiB**。旧稠密组的对应总数为 139,010 场 Rust 终局、1,464,184 次采样决策、191.52 秒。两组轨迹随实际策略变化。 [分解头续训设置](checkpoints/policy-lab/pikapro-entity-factored-ppo180-v1/config.json) [采样与时间记录](checkpoints/policy-lab/pikapro-entity-factored-ppo180-v1/training.json)

288 个另外的开发池上完成 **2,304 场完整换座**。每组每对手 192 场，四组仍用 Joint Draft。相同的两个模型分别用于各自的 Preview 和 Battle。 [逐对手配对](benchmark_results/policy-lab/pikapro-entity-heads-ppo180-paired-v1.json)

| 对手 | 稠密监督 → PPO180 | 分解监督 → PPO180 | 分解减稠密 PPO180，95% 池级区间 |
| --- | ---: | ---: | --- |
| Joint | 38/192 → 48/192 | 34/192 → 51/192 | +1.56 pp（−5.73 至 +8.85） |
| Forecast-replies | 38/192 → 59/192 | 42/192 → 36/192 | −11.98 pp（−19.27 至 −5.21） |
| ABRA DODUO | 56/192 → 73/192 | 52/192 → 68/192 | −2.60 pp（−9.90 至 +4.69） |

分解头相对自身监督起点在 Joint 增加 **8.85 pp**（95% 区间 **+1.56 至 +16.67**），对 ABRA 增加 **8.33 pp**（**−0.52 至 +17.19**）。Forecast-replies 上两种 PPO 训练增量的差为 **−14.06 pp**（**−23.96 至 −4.17**），因此保留稠密结构作为主线。新分解 PPO 的 Windows Battle P95 **7.81–12.39 ms**，对局无非法动作及时间事件。 [完整结果](benchmark_results/policy-lab/pikapro-entity-heads-ppo180-paired-v1.json)

### 固定战斗执行器的阵容学习

把每场唯一的 Preview 决策作为学习动作。两档网络只在 Preview 参与采样和更新，用同一个冻结的 11.86M PPO360 执行后续 Battle。三种对手策略均冻结。策略学习者只消费自己当时的可见局面、合法动作和模拟终局奖励，截断场次从训练样本排除。两档用同一个 12,289 训练池登记、种子和每批 576 场的采样安排，每档实际抽到其中 12,287 个不同池。两个 Preview 起点分别来自既有的强化学习权重，容量比较以各自起点到续训的增量为主。 [训练入口](pokemon_agent/research_policy/pikapro_preview_ppo.py) [原训练池登记](benchmark_results/policy-lab/pikapro-league-data-scale12289-v1/registration.json)

| 参数量 | 180 批终局与截断 | 冻结执行器采样决策 | RTX 4090 墙钟，峰值张量 | 774 场内部留出胜数，起点／90 批／180 批 |
| --- | --- | --- | --- | --- |
| 11.86M | 103,645 终局，35 截断 | 963,786 | 118.37 秒，1,263 MiB | 548／555／542 |
| 30.02M | 103,649 终局，31 截断 | 968,610 | 144.38 秒，2,135 MiB | 556／553／533 |

留出 Rust 对局用于诊断，两个模型的最后检查点均未超出各自起点胜数。完整验证让每个检查点保留同一 Battle 执行器，通过共同 Draft 流程在另两组共 192 个新开发池对独立 ABRA DODUO 与 Champions Lab Search 换座。评估预先固定 0、90、180 三个检查点，共完成 **2,304 场**。 [11.86M 训练日志](checkpoints/policy-lab/pikapro-preview-terminal-11m-v1/training.json) [30.02M 训练日志](checkpoints/policy-lab/pikapro-preview-terminal-30m-v1/training.json)

| 完整对局 | 11.86M 胜数，0／90／180 | 30.02M 胜数，0／90／180 | 180 批相对起点的胜率配对变化，11.86M／30.02M |
| --- | --- | --- | --- |
| ABRA DODUO | 68／72／64，每档 192 局 | 68／62／70，每档 192 局 | −2.08 pp／+1.04 pp |
| Champions Lab Search | 37／33／35，每档 192 局 | 29／35／33，每档 192 局 | −1.04 pp／+2.08 pp |

两档第 180 批分别改变 92–106 场、72–83 场的实际四人阵容。所有终点相对起点的 95% 卡池配对区间均跨零。30.02M 的训练收益相对 11.86M 在两个对手上的点估计均为 +3.13 pp，区间分别为 −5.21 至 +10.94、−5.21 至 +11.46 pp。固定 Battle 的 Windows 决策 P95 约 14–16 ms，第 180 批两档的 Preview P95 分别为 15.96–17.72、29.92–33.05 ms。两种容量的整赛差不足以支持扩大这条训练路线。此轮整赛各批墙钟 67.01 和 210.79 秒，API 用量及成本均为 0。 [逐池统计及区间](benchmark_results/policy-lab/pikapro-preview-terminal-scaling-v2.json) [规模与迁移曲线](benchmark_results/policy-lab/pikapro-preview-terminal-scaling-v2.png)

同类公开研究也报告了容量和时钟需要联合测量。Felipe Molino 在 Reg M-C 开放队表的独立项目中报告训练与搜索融合的胜率随每步预算改变，小预算下较简单的搜索赢得更多。其 M4 使用报告可用作设计参照，本项目 Mac 延迟待实机测量。 [作者的预算与胜率对照](https://felipemolino.com/#research) [预登记方法](https://felipemolino.com/papers/vgc-selfplay-design/)

同一个跨平台入口现支持分别加载 Preview 与 Battle 权重。30.02M Preview 和 11.86M Battle 的组合在 Windows CPU/CUDA 各完成 32 局换座 Showdown，32 组轨迹哈希全部一致。Preview P95 为 **17.25／5.01 ms**，Battle P95 为 **7.66／3.33 ms**，无动作投影回退或时钟事件。两份 FP32 权重的理论张量占用约 160 MiB，不含 Torch、Node 或加载峰值。签发的 Apple Silicon wheel 已固定，M4 Pro 上 CPU/MPS 的时钟、内存与轨迹仍需实机验证。 [两阶段跨设备实跑](benchmark_results/policy-lab/pikapro-preview-terminal-portability-dev16/report.json) [跨平台入口](pokemon_agent/research_policy/pikapro_portable.py) [原生依赖发布](https://pypi.org/project/pikapro/0.2.0/#files)

### 配对终局对阵容相对价值的监督

锁定 1,536 个新训练卡池和 256 个另抽内部留出池。相同 Draft 及对手带四假设下，从 11.86M 联赛策略的合法菜单取 12 个方案，包括同首发的六套后排和六套不同有序首发。每个方案用共同的开始随机数、两种己方执行器与两种对手执行器的四组组合，做两轮独立随机抽样。核查 16 条试验轨迹中的同种子和异种子重置，阵容和玩家可见观察保持一致，异种子随机序列无重合。 [卡池登记](benchmark_results/policy-lab/pikapro-paired-lineup-pools-v1/registration.json) [种子核查](benchmark_results/policy-lab/pikapro-paired-lineup-seed-audit-v1.json)

训练盘与留出盘分别产生 **294,815 和 49,139 个原生终局**，另有 97 和 13 个截断，生成墙钟 **276.18 秒**。用一轮采样选阵容、另一轮独立采样计分，两种固定方向的留出增量为 **+11.60 pp**（95% 区间 +9.28 至 +14.00）和 **+13.85 pp**（+11.72 至 +16.10）。从一个己方执行器选出的阵容迁移到另一个时，留出增量为 +6.58 pp 和 +4.49 pp。它们是固定模拟器配置下的阵容价值诊断。

两档数据量共用同一个 11.86M 起点和 240 批相对价值拟合，每批 192。384 池组与 1,536 池组在固定内部留出上的实际模型选阵增量分别为 **−0.49 pp**（−2.08 至 +1.05）和 **+1.10 pp**（+0.10 至 +2.12）。分别用时 2.85、2.73 秒，续训峰值 CUDA 张量约 915 MiB。采集后首次写报告时数值序列化失败，完整轨迹已落盘并核对哈希，续训从原盘恢复。 [训练设置与结果](checkpoints/policy-lab/pikapro-paired-lineup-v1/report.json)

另用两个独立 96 池开发组完成 **1,152 场**完整换座 Showdown，固定 Joint Draft 和 11.86M PPO360 战斗执行器。两档重新排序同一模型的合法 Preview 菜单。全部对局均无非法动作、计时事件或学习策略回退。

| 对手 | 起点／384 池／1,536 池，各 192 场 | 1,536 池较起点，95% 卡池配对区间 |
| --- | ---: | ---: |
| ABRA DODUO | 80／77／81 | +0.52 pp（−2.60 至 +3.65） |
| Champions Lab Search | 37／33／40 | +1.56 pp（−1.04 至 +4.69） |

1,536 池组分别实际更换阵容或首发顺序 38、33 次，Windows Preview P95 为 20.29、19.97 ms，锚点为 11.61、12.06 ms。两个整赛批次墙钟分别为 28.39 和 88.14 秒，存在并发重叠。跨对手迁移的增量仍不明确。在继续扩大网络容量前，优先检验能否以比赛时钟内的独立模拟保留更多可利用的配对信号。 [实战配对和时钟](benchmark_results/policy-lab/pikapro-paired-lineup-summary-v1.json)

### 相同配对终局标签的四档宽度

将已有同训练谱系的 11.86M、30.02M、49.50M 和 100.59M 监督检查点，在同一份 1,536 池终局标签上各做 240 次更新，每批 192 次抽取。提名菜单、联合阵容比较、独立内部留出及采样种子固定。四档拟合的 Windows CUDA 耗时含加载为 4.82、6.29、11.34、12.99 秒，最大档峰值 CUDA 张量约 2.82 GiB。相对同一冻结菜单首项，内部模拟得分差分别为 −0.57、−1.53、−1.48 和 −1.09 pp。另一既有 11.86M PPO 起点的配对学习结果作为整赛参照。 [容量与计算记录](checkpoints/policy-lab/pikapro-paired-width-v1/report.json) [试验入口](pokemon_agent/research_policy/pikapro_paired_width.py)

使用两个分别预登记的 64 池组，在真实 Showdown 跑完 **1,536 场完整换座**。所有候选使用同一 Draft、同一基础 Preview 菜单及同一个 Battle 权重。两批墙钟 88.89 和 257.05 秒，均无时钟、非法动作或学习策略回退。 [逐组统计和时钟](benchmark_results/policy-lab/native-preview-width-evidence-v1.json)

| Preview 策略 | ABRA DODUO 胜数 | Champions Lab Search 胜数 | Windows CPU Preview P95 |
| --- | ---: | ---: | ---: |
| 既有锚点 | 46/128 | 25/128 | 15.10–17.05 ms |
| 上轮 11.86M PPO 起点，配对学习 | 43/128 | 20/128 | 27.71–28.99 ms |
| 11.86M 监督起点，配对学习 | 46/128 | 25/128 | 27.06–28.69 ms |
| 30.02M 监督起点，配对学习 | 41/128 | 26/128 | 39.99–43.41 ms |
| 49.50M 监督起点，配对学习 | 42/128 | 26/128 | 55.87–58.18 ms |
| 100.59M 监督起点，配对学习 | 42/128 | 22/128 | 98.53–105.79 ms |

100.59M 对 ABRA 及 Champions Lab 较锚点的配对差分别为 −3.13 pp（95% 区间 −10.16 至 +3.91）和 −2.34 pp（−8.59 至 +3.13）。两个对手均无跨容量一致的胜率增益；延迟则随容量持续增加。上轮 PPO 起点配对学习的正点估计也未在此批重复。 [容量、完整胜率和时钟曲线](benchmark_results/policy-lab/native-preview-width-curve-v1.png)

### 相近容量下的阵容角色结构

本轮固定 11.86M PPO360 起点、1,536 池的 294,815 条训练终局和 256 池的 49,139 条内部留出终局。三组分别训练 600 批，每批 192 次抽样，共 115,200 次场景抽样。角色模型共享带四组合的评分权重，保留有序首发，将两名后排按无序组合编码，并加入己方和对手公开阵容间的注意力。交换后排槽位的同分性质经过测试。集合注意力的设计参考及跨阵容评测依据见原论文。 [实现](pokemon_agent/research_policy/pikapro_role_lineup.py) [Set Transformer](https://proceedings.mlr.press/v97/lee19d.html) [VGC-Bench](https://arxiv.org/abs/2506.10326)

| Preview 训练 | 总参数／可训练参数 | 4090 耗时／峰值张量 | 内部留出差，95% 卡池区间 |
| --- | ---: | ---: | ---: |
| 稠密 | 11.857M／11.857M | 9.20 秒／635 MiB | +0.47 pp（−0.87 至 +1.81） |
| 共享角色，冻结骨干 | 11.583M／0.216M | 4.17 秒／233 MiB | +0.10 pp（−1.76 至 +1.95） |
| 共享角色，全量微调 | 11.583M／11.583M | 9.74 秒／652 MiB | +1.76 pp（−0.42 至 +3.96） |

另抽两个 96 池开发组，固定 Draft、基础 Preview 菜单与 Battle 执行器，完成 **1,536 场换座 Showdown**。所有策略均通过合法投影。两批墙钟为 90.89 和 261.82 秒，允许并发。

| 对手 | 起点／稠密／冻结骨干／全量微调，各 192 场 | 全量微调较起点，95% 卡池配对区间 | 全量微调较稠密，95% 卡池配对区间 |
| --- | ---: | ---: | ---: |
| ABRA DODUO | 73／74／66／76 | +1.56 pp（−5.21 至 +8.33） | +1.04 pp（−5.73 至 +7.81） |
| Champions Lab Search | 32／37／36／37 | +2.60 pp（−3.13 至 +8.33） | 0.00 pp（−6.25 至 +6.25） |

全量微调在两个对手上分别更换 147 和 162 个合法 Preview 提名。实测 Windows CPU Preview P95 为 35.39 和 30.60 ms，稠密分别为 33.10 和 29.95 ms。同一对照下两个差值区间都跨零。现有证据支持继续测试何时值得更换阵容，对增大网络的胜率收益仍无明确依据。复用的是既有模拟标签和现有 PPO 起点，本轮未新增自我对弈。 [训练记录](checkpoints/policy-lab/pikapro-role-lineup-v1/report.json) [整赛、配对差及时间](benchmark_results/policy-lab/pikapro-role-lineup-summary-v1.json)

### 终局标签对己方战斗执行器的敏感性

在八个已发生改阵容的开发案例上固定对手公开假设、对方策略和种子，只把己方续局策略从 Joint 换成冻结冠军的 Battle 搜索。16 个配对的终局胜负差有 7 个一致、8 个在持平与单边胜负之间改变，以及 1 个从 −1 变为 +1。两套执行器对相同阵容的偏好可能不同。冻结执行器的实际耗时中位为每案 66.58 秒，适合离线生成对齐标签。本轮重点测量监督目标，未新增训练权重。后续容量对照会用同量的独立标签，并以完整对局判断能否迁移。 [匹配假设的执行器对比](benchmark_results/policy-lab/preview-own-executor-transfer-v1.json)

### 蒸馏冻结 Battle 的配对阵容评价

在新开发池轮换冻结 Draft 和启发式 Draft 的席位。从同一个 11.86M 原生网络的合法菜单选取首选、一项后排变体和一项首发变体，分别在两个不同对手公开阵容假设下完成 Showdown。两种己方执行器使用相同对手、初始种子和阵容。主教师为冻结 Battle 搜索，平行监督由 Joint 产生，两个假设分别配 Ace 代码和 Joint。样本保存可见观测、三项真实合法选择、对手假设、分支种子及两套终局标签。 [采集入口](pokemon_agent/research_policy/frozen_preview_panel.py) [训练与留出卡池](benchmark_results/policy-lab/frozen-preview-transfer-pool-audit-v2.json)

两个容量均沿用以前的同架构权重，每批 192 条，144 条来自既有原生终局演练，48 条来自新 Showdown 终局。相同开始权重、更新数、抽样种子和留出卡池下，只更换新数据的己方执行器。验证对象是未见卡池上、由冻结 Battle 执行的阵容相对终局评价。 [蒸馏实验](pokemon_agent/research_policy/frozen_preview_distill.py)

两个并行批次各完成 216 条冻结 Battle 和 216 条 Joint 续局，合计 **864 条**，覆盖 48 个不同的训练池和 24 个留出池。采集耗时分别为 **1,053.95** 和 **1,010.52 秒**。冻结执行器共做 3,998 次 Battle 决策，累计决策时间 4,244.82 秒。48 池的 192 个配对差中，两个执行器有 119 个终局差一致，3 个方向相反。留出盘的 96 个配对差中有 68 个一致，无方向相反。该差异包括胜负与持平之间的改变。 [首批采集](benchmark_results/policy-lab/frozen-preview-panel-train24-held12/report.json) [次批采集](benchmark_results/policy-lab/frozen-preview-panel-train24-held12b/report.json) [差值与设备时钟](benchmark_results/policy-lab/frozen-preview-distill-device-profile-v1.json)

每组从匹配权重继续做 **450 次 CUDA 更新**，共 86,400 条抽样，其中 21,600 条来自新的 Showdown 样本。24 池组沿用 48 池组的子集，两组共享同一 24 池留出盘。下表使用冻结搜索终局计分，区间按池配对。

| 参数 | 新训练池 | Joint 标签／冻结标签的留出所选终局值 | 冻结减 Joint，95% 配对区间 | 单次训练墙钟／峰值 CUDA 张量 |
| --- | ---: | ---: | ---: | ---: |
| 11.86M | 24 | 81.25%／83.33% | +2.08 pp（−6.25 至 +12.50） | 13.18–15.09 秒／653 MiB |
| 11.86M | 48 | 85.42%／79.17% | −6.25 pp（−18.75 至 +2.08） | 9.04–10.44 秒／653 MiB |
| 30.02M | 24 | 75.00%／75.00% | 0.00 pp（0.00 至 0.00） | 14.98–15.26 秒／1,215 MiB |
| 30.02M | 48 | 72.92%／75.00% | +2.08 pp（0.00 至 +6.25） | 9.81–10.35 秒／1,215 MiB |

两种起点在同一留出上为 81.25% 和 79.17%，以上终局值来自固定公开阵容假设下的续局。耗时在共享负载下测得，本实验的数据生成远比拟合耗时。两个容量的 FP32 权重分别约 45.3 和 114.6 MiB。固定三项合法候选的 Windows 单线程 CPU 排序 P95 为 8.98 和 16.66 ms，RTX 4090 为 3.82 和 2.79 ms。CUDA 与 CPU 在各 192 次落子中的选项全部一致。探针支持 MPS，M4 Pro 的真实延迟、内存与轨迹仍待在设备上测量。 [24 池训练](checkpoints/policy-lab/frozen-preview-distill-small-v1/report.json) [48 池训练](checkpoints/policy-lab/frozen-preview-distill-all-v1/report.json) [独立设备探针](pokemon_agent/research_policy/frozen_preview_profile.py)

在知道训练结果前登记两个各 48 池的外部开发组。七组完成 **1,344 场完整换座 Showdown**，合法 Preview 菜单为 12 项，共享 Joint Draft 和固定 11.86M PPO360 Battle。训练的新标签只覆盖菜单中三项，并来自另一个己方执行器，因此本轮检验跨执行器迁移。比赛时钟、非法动作和移动投影回退均为零。 [预登记](benchmark_results/policy-lab/frozen-preview-distill-external-design-v1.json) [逐组结果与区间](benchmark_results/policy-lab/frozen-preview-distill-transfer-v1.json) [留出和整赛曲线](benchmark_results/policy-lab/frozen-preview-distill-transfer-v1.png)

| 对手 | 起点／旧 11.86M／旧 30.02M | 11.86M Joint／冻结 | 30.02M Joint／冻结 | 冻结减 Joint，11.86M／30.02M（95% 配对区间） |
| --- | ---: | ---: | ---: | ---: |
| ABRA DODUO | 41／38／38 | 36／32 | 39／37 | −4.17 pp（−13.54 至 +5.21）／−2.08 pp（−10.42 至 +5.21） |
| Champions Lab Search | 19／17／17 | 16／14 | 22／14 | −2.08 pp（−7.29 至 +3.13）／−8.33 pp（−14.58 至 −3.13） |

每列每档各 96 场。两种标签在四组模型和对手组合中分别改变 39、42、40、41 套有序阵容，净损失全来自实际改选。两轮对照墙钟 51.97 和 155.62 秒，两档新模型的 Windows 完整 Preview P95 分别为 26.71–28.99 和 36.52–48.82 ms。30.02M Joint 在 Champions Lab 比同池锚点多三胜，配对差为 +3.13 pp（−4.17 至 +10.42），在 ABRA 则少两胜。四种训练成本接近，冻结搜索教师的额外采集成本未换来稳定迁移。未来扩充同种终局数据前，应分离 3 项到 12 项的菜单外插和冻结搜索到 PPO 的执行器差异。Jev 与 DeepSeek 请求均为零。

### 训练菜单覆盖与实际 Battle 执行器

从真实 Showdown 玩家通道直接读取 Preview 观测和合法掩码，构造出场时使用的同一 12 项菜单。每池固定公开选秀与两个不同的对手首发。对手分别使用 Joint 和 30.02M PPO；己方的 Joint 和 11.86M PPO360 在相同首发和随机数下各跑一遍。128 个训练池和 32 个留出池各有 48 条完整续局，共 **7,680 条**，采集墙钟 **171.30 秒**。最初的预检发现原生请求只能投影一次，之后改用静态动作表投影候选，单独校验首选与出场接口一致。四个失败预检池永久排除。另取四池完成 192 条试跑。 [采集代码](pokemon_agent/research_policy/showdown_preview_panel.py) [训练及留出登记](benchmark_results/policy-lab/showdown-full-preview-train128-held32/registration.json)

每个容量分别做 32／128 池、Joint／PPO360 教师、三项／十二项菜单的交叉对照。同容量共享起点，各续训 **700 次**。每组 134,400 条抽样，其中 33,600 条为新数据，其余为原生续局回放。16 组共 2,150,400 条场景抽样，RTX 4090 累计拟合墙钟 **257.33 秒**。单组 **10.79–19.48 秒**，两档峰值 CUDA 张量约 **654 和 1,216 MiB**。32 池组复用大训练组的前 32 池，两者使用同一个未进入训练的 32 池留出盘。

| 容量 | 32／128 池全菜单减三项，PPO 教师 | 128 池全菜单 PPO 减 Joint |
| --- | --- | --- |
| 11.86M | +6.25／+14.06 pp，后者 95% 区间 +1.56 至 +28.13 | +10.94 pp（0.00 至 +23.44） |
| 30.02M | −1.56／+1.56 pp，后者 95% 区间 −7.81 至 +10.94 | −10.94 pp（−21.88 至 −1.56） |

原内部留出结果采用固定两套分支的续局终局，模型只在这一步切换阵容。三种外部对手另抽各 48 个卡池，完整换座 **3,168 场**。11 组沿用 Joint Draft、固定 PPO360 Battle 和相同 12 项菜单，比较训练标签及覆盖范围。下表为每组 96 场的真实结果。 [预登记](benchmark_results/policy-lab/showdown-full-preview-transfer-design-v1.json) [逐局配对检验](benchmark_results/policy-lab/showdown-full-preview-transfer-v1.json) [规模曲线](benchmark_results/policy-lab/showdown-full-preview-transfer-v1.png)

| 对手 | PPO 锚点 | 11.86M：全菜单 PPO／Joint 标签 | 30.02M：全菜单 PPO／Joint 标签 | 11.86M 教师差，95% 卡池配对区间 |
| --- | ---: | ---: | ---: | ---: |
| ABRA DODUO | 36 | 43／34 | 38／31 | +9.38 pp（+1.04 至 +17.71） |
| Champions Lab Search | 25 | 18／18 | 19／17 | 0.00 pp（−7.29 至 +7.29） |
| EZPE 课程适配 | 23 | 19／17 | 20／22 | +2.08 pp（−5.21 至 +9.38） |

11.86M 全菜单 PPO 对 ABRA 相对锚点为 +7.29 pp（0.00 至 +14.58），对 Champions Lab 与 EZPE 分别少七胜和四胜。相同 PPO 教师下，十二项对三项的实战差分别为 +7.29、−2.08、−8.33 pp，EZPE 的配对区间为 −14.58 至 −2.08。新权重的 Windows 完整 Preview P95 在 11.86M 为 **18.17–26.87 ms**，在 30.02M 为 **27.59–42.64 ms**。三个批次墙钟 **64.79、232.23、301.88 秒**，并行执行。未见实战超时、非法动作或移动投影回退，API 费用为零。

### 固定对手后的阵容评价复跑

在上节同一 32 池留出盘固定公开阵容、对手策略和己方 PPO，对每个对手假设另外抽两次 RNG。共 **1,536 条 Showdown 续局**，用时 **56.35 秒**。按原两条终局选择的阵容在独立随机种子上仍优于锚点 **21.09 pp**（95% 卡池区间 +11.72 至 +31.25）。这是由原终局挑选后在相同对手配置重算的诊断。若在一个对手配置中挑阵容，再到另一个配置重算，两个方向分别为 **−1.56** 和 **+4.69 pp**，区间均跨零。保持原对手时则分别为 **+32.81** 和 **+15.63 pp**。两种配置同时更换了对手阵容和 Battle 政策，尚无法归因到其中一个。

固定对手并重新抽种子后，11.86M 全菜单和三项组分别相对锚点 **+8.59、+9.38 pp**，30.02M 两组分别 **−0.78、−4.69 pp**。原留出盘的大幅全菜单差未重现。下一轮优先把标签扩展到更多对手风格和独立随机数，并将预览的泛化与 Battle 本身的弱点分开检验。 [复跑逐池结果](benchmark_results/policy-lab/showdown-full-preview-ppo-rng-repeat32/report.json)

### 冻结搜索决选动作的双容量训练

从 48 个训练卡池的 96 场完整比赛中取得 **250 个**实际决选局面，从另一组 20 池和独立对手的 40 场完整比赛取得 **105 个**留出局面。标注器生成 **35,288 条**公共假设下的 Showdown 终局续局。训练对手为 Ace 和 ABRA，留出对手为公开 Quicksilver 和 Champions Lab Search。四批并行运行，墙钟分别为 591.83、555.13、846.52 和 325.79 秒。前置试跑另有八场整赛及 1,848 条续局。 [采集与合法菜单](POLICY_LAB_RESEARCH.md#冻结-battle-实际决选菜单的终局监督) [独立池核验](benchmark_results/policy-lab/battle-finalist-full-pool-audit-v1.json)

11.86M 和 30.02M 两个已训练的 PPO 起点，各以 24／48 池继续做 600 次更新，每组 76,800 次抽样。四次拟合 RTX 4090 累计 **32.21 秒**，两档峰值 CUDA 张量约 **482 和 963 MiB**。相对收益通过足够接近冻结搜索分数的候选计算，目标取两种续局控制器的 75% 平均与 25% 最差结果。下表按留出卡池配对重抽。

| 容量 | 24 池选招续局差 | 48 池选招续局差，95% 区间 | 48 池终局相对值 MAE |
| --- | ---: | ---: | ---: |
| 11.86M | −0.92 pp | −0.27 pp（−1.09 至 +0.41） | 0.409 |
| 30.02M | −1.31 pp | −0.62 pp（−1.85 至 +0.49） | 0.609 |

用未微调的完整骨干另训 115,585 和 185,217 参数的零起始终局头，输入含原生动作嵌入、上下文及原搜索分数差。四组各做 300 次更新，单组 0.75–1.23 秒。留出 MAE 为 0.097–0.103，固定预测零差为 0.086。全训练池两组的选招续局差分别为 −0.28 和 −0.46 pp，区间包含零。它们保留为离线校准证据。 [原 PPO 续训](checkpoints/policy-lab/battle-finalist-fit-v1/report.json) [分层半量](checkpoints/policy-lab/battle-finalist-fit-half-v1/report.json) [独立价值头](checkpoints/policy-lab/battle-finalist-calibrated-head-v1/report.json)

105 个留出局面中，72 个有通过搜索分差门槛的备选，16 个有正向终局差。用一种续局控制器选招、另一种重新计分，两方向配对增益分别为 +0.12 pp（−0.76 至 +1.02）和 +0.41 pp（−0.68 至 +1.47）。这个结果和 PokaiTrainer 对随机终局标签噪声的讨论一致。后续需要提高对手假设和续局策略覆盖，再看更大的网络能否学到可迁移的条件价值。 [控制器迁移审计](benchmark_results/policy-lab/battle-finalist-device-and-label-v1.json) [PokaiTrainer 价值校准](https://arxiv.org/html/2608.29197v2#S7)

用同一批留出菜单测 Windows 的模型排序。11.86M 与 30.02M 的单线程 CPU P95 为 **10.47 和 23.54 ms**，CUDA 为 **4.66 和 6.36 ms**，各 315 次选项跨设备全部一致。测速不含 Showdown 搜索及合法动作映射。单后端测速入口也在 Windows CPU 上实跑，MacBook CPU／MPS 待实机测量。两档完整比赛均未超过等预算对照。 [规模曲线](benchmark_results/policy-lab/battle-finalist-scaling-v1.png) [便携测速](benchmark_results/policy-lab/battle-finalist-portable-cpu-v1.json) [完整比赛](POLICY_LAB_RESEARCH.md#冻结-battle-实际决选菜单的终局监督)

## 对手回复条件化与容量

在两档已训练的密集实体骨干上固定权重，比较同样容量与更新数的两个相对终局头。平均头拟合每个动作的加权终局差。条件头拟合给定假设阵容、同时行动的对手回复和双方续局控制器时的终局差，决策时按同一组权重求平均。训练抽取同一半模拟种子，留出使用另一组对手、14 个独立卡池、80 个 Battle 局面及四个另抽模拟种子。半量与全量有 16、32 个训练卡池和 82、155 个公开局面，来自 Ace Trainer 与 ABRA。 [训练登记](checkpoints/policy-lab/battle-finalist-cross-fit-v1/registration.json) [标注方法](pokemon_agent/research_policy/battle_finalist_matrix.py)

| 实体骨干 | 终局头 | 16 → 32 池留出 MAE | 16 → 32 池独立续局选招差 |
| --- | --- | --- | --- |
| 11.86M | 平均 | 0.1150 → 0.1025 | +0.99 → +0.56 pp |
| 11.86M | 条件 | 0.1202 → 0.0960 | +1.38 → +0.57 pp |
| 30.02M | 平均 | 0.1081 → 0.1004 | +1.75 → −0.09 pp |
| 30.02M | 条件 | 0.1244 → 0.1030 | +0.51 → +0.99 pp |

固定预测零差的留出 MAE 为 0.0781。32 池时，11.86M 两头的选招续局差的 95% 卡池配对区间分别为 +0.05 至 +1.17 pp、+0.06 至 +1.18 pp。相同训练池加大骨干并未同时改善误差和选招。八组各进行 600 次 CUDA 更新，批量为 128，分别仅训练 157,825 或 227,457 参数的新头。单组训练含特征计算为 0.84–1.87 秒，记录的 CUDA 分配峰值约 89–186 MiB。两档全量条件头在 Windows 单线程 CPU 的 240 次真实局面评分 P95 为 6.82／14.48 ms，单次及合批得分最大差小于 0.000001。延迟范围是公开提案输入与网络排序。M4 Pro 的完整比赛延迟待实机测量。 [规模曲线](benchmark_results/policy-lab/battle-finalist-cross-scaling-v1.png) [设备证据](benchmark_results/policy-lab/battle-finalist-cross-cpu-v1.json) [训练结果](checkpoints/policy-lab/battle-finalist-cross-fit-v1/report.json)

四档已保留的 FP32 骨干文件盘占分别为 45.26、114.56、188.88 和 383.75 MiB。在 M4 Pro 上还需单独测量模型、Showdown 工作进程和原生观察器的联合峰值内存，以及完整比赛过程中的推理延迟。 [历史宽度试验](checkpoints/policy-lab/pikapro-entity-width-scale-v1/report.json)

Student of Games 将公共状态连同对双方信息状态的信念作为价值网络输入，并把实战搜索遇到的叶节点交给独立求解器生成策略及价值监督。本项目这批数据只有有限的公开阵容假设、回复候选及固定续局控制器。可检验的迁移是保留搜索时的假设权重与局面查询，针对高不确定、高影响的训练局面另抽分支，在相同续局预算下对照均匀采样。先验证可靠的选招增益，再扩展训练局面覆盖和骨干更新。 [Student of Games 论文与训练流程](https://pmc.ncbi.nlm.nih.gov/articles/PMC10651118/)

训练池上的方差分解覆盖 200 个通过门槛的备选动作。在已经配对双方控制器、阵容与回复的条件下，模拟随机分支和 HP 抽样仍解释 ABRA 和 Ace 两组动作终局差方差的 69.21% 和 64.27%。更换任一续局控制器及其交互另外解释 19.59% 和 26.74%。这是这批标注设计下的分解，据此把更多预算用于新局面和独立模拟分支。另可对照 EliteFurretAI 随阶段混合位置与终局监督的设计，该项目的公开文档提供定义和内部评估口径。 [训练池方差及分段](benchmark_results/policy-lab/battle-finalist-cross-variance-v1.json) [EliteFurretAI 价值标签](https://github.com/caymansimpson/EliteFurretAI/blob/ebee08a1dddfe41069ef70a288c27e49ff79c117/src/elitefurretai/supervised/SUPERVISED.md)

对冻结版的 96 场开发局回溯，详细战斗轨迹保留了全部 14 场失利与抽样的 14 场胜局。有详细轨迹的 28 场中，10 场到达双方各剩两只且无替补的状态，包含三场失利。双方各最多三只的阶段覆盖 23 场保留轨迹。完整对局的残局出现率还需要前瞻采集全部轨迹。ECE1508Project 的独立残局训练说明了如何从公开战斗过程恢复 2v2 起点，可作为阶段采样参照。课程里还应覆盖有可换后排和数量不对称的残局，以测试更广的适用范围。 [课程轨迹覆盖](benchmark_results/policy-lab/battle-endgame-coverage-v1.json) [ECE1508Project 固定研究说明](https://github.com/TemurAscendancy/ECE1508Project/blob/5419cee2adc83f32a891c693f0dd44ee47989ad7/README.md)

11.86M 条件头在四对手开发对照较等预算多一胜，锁定后在另八个池对公开 Quicksilver 与 Pivot Pressure 复核，合计少一胜。两批条件头与等预算均为 56/64。后续容量对照需要在更丰富的独立局面上重测目标精度和实际改招收益。 [独立完整比赛](POLICY_LAB_RESEARCH.md#条件头的独立开发复核)

## 配对终局标注的预算曲线

48 个训练池与 20 个独立留出池完成 136 场新源整赛，覆盖 **496 个**实际搜索中的近似备选局面。其中 328 个训练局面来自 Ace Trainer 代码版及 ABRA，168 个留出局面来自公开 Quicksilver 及 Champions Lab Search。标注在公开假设中完成 **36,672 条**有效配对续局，另有两场校准及 480 条续局。相比上一批的 235 局面及 94,976 条主批续局，本批两个候选的采集集中于更多独立局面。候选菜单宽度和控制器数量有变，报告分别保留各项规模。 [数据及配置](benchmark_results/policy-lab/battle-paired-probe-allocation-v1/report.json)

| 选招规则 | 每个留出局面的平均配对数 | 独立模拟分支收益 | 95% 卡池配对区间 |
| --- | ---: | ---: | ---: |
| 始终换最好的备选 | 0 | −1.89 pp | −3.59 至 −0.37 |
| 每场景一次 | 6.15 | +0.03 pp | −0.27 至 +0.32 |
| 每场景均衡两次 | 12.31 | +0.30 pp | +0.05 至 +0.63 |
| 按概率与方差分配第二批 | 12.31 | −0.02 pp | −0.26 至 +0.19 |

从同一局面、同一计分分支直接作配对差，均衡比自适应多 **0.33 pp**，95% 卡池配对区间 +0.09 至 +0.61。均衡比一次采样多 0.27 pp，区间 −0.004 至 +0.553。一次与均衡两次的终局计算时间 P95 分别为 **438.12 和 837.67 ms**，来自离线配对耗时之和，重建和 IPC 另计。在本批支持和算力下，这个自适应分配规则没有建立优势。已有骨干继续保留，本批把算力用于采集、预算对照和整赛，模型宽度沿用此前实验。 [预算曲线](benchmark_results/policy-lab/battle-paired-probe-allocation-v1.png) [直接配对差](benchmark_results/policy-lab/battle-paired-probe-allocation-contrasts-v1.json)

训练池按阶段复算，直接采用最高分备选在第 1–2 回合的模拟差为 −2.28 pp，第 3–5 回合为 −0.01 pp，第 6 回合起为 −0.68 pp。均衡两次对应 +0.13、+0.40、+0.02 pp，仍是训练池机制诊断。继续采集时要保留开局与中盘的多种备选及短期可见状态目标，才能同时监督战术表现、终局价值与估计不确定性。 [训练池分段结果](benchmark_results/policy-lab/battle-paired-probe-training-phases-v1.json)

## 同一真实轨迹上的短期战术与长期价值

以课程适配的 Champions Lab Search 和 EZPE 两个独立谱系分别对 Joint 或锁定的本地 11.86M PPO 换座。主批跑完 5,120 场完整 Draft、Preview、Battle，采集 37,768 个常规战斗局面。2,048 个卡池用于训练，另 512 个从未参与参数更新的开发池用于留出。Windows 采集耗时 408.51 秒，未调用付费 API。 [数据登记](benchmark_results/policy-lab/horizons-external-train2048-held512/registration.json) [采集核验](benchmark_results/policy-lab/horizons-external-train2048-held512/completed.json)

模型输入限于落子前的玩家观测和合法的双槽动作索引。未来 1／3 个常规回合的自方 HP、双方公开击倒数只用于训练监督，提前结束或没有相应请求的目标各自遮蔽。两档分别观测到 32,655 和 22,425 项。对照与试验使用相同骨干和初始化，监督相同的落子和整局终点，试验组额外学习两段战术结果。四档容量固定每批 192 局面和 1,500 次更新，49M 档另比较四分之一训练池。 [预登记](benchmark_results/policy-lab/horizons-design-v1.json) [采集实现](pokemon_agent/research_policy/battle_horizons.py) [训练实现](pokemon_agent/research_policy/battle_horizon_train.py)

49M 全数据的整赛使用 96 个另外抽取的卡池。每个对手 32 池，每组每池换座。Draft 使用同一策略，己方 Preview 使用同一锁定模型，逐池核对所选四只及首发。比较三组权重的 Battle 策略输出，保留策略训练起点本身作为对照。

| 对手 | 训练起点 | 终局监督 | 终局与战术监督 |
| --- | ---: | ---: | ---: |
| ABRA DODUO 课程适配 | 14/64 | 20/64 | 16/64 |
| Champions Lab Search 课程适配 | 6/64 | 5/64 | 5/64 |
| EZPE 课程适配 | 12/64 | 11/64 | 14/64 |
| 合计 | 32/192 | 36/192 | 35/192 |

战术监督相对同预算终局监督 **−0.52 pp**，95% 卡池配对区间 **−6.25 至 +5.21**。相对训练起点 **+1.56 pp**，区间 **−5.21 至 +8.85**。三组归档覆盖 576 场，均通过合法性和时钟核验。纯模型 Battle 强度仍低。冻结搜索冠军的盲测成绩继续单列。 [整赛对照和配对区间](benchmark_results/policy-lab/horizons-battle-paired-v1.json)

首轮训练在第二个进度文件写入时触发独占创建错误。49M 全数据两版权重、训练点及实际比赛已完成并原样保存，补跑其余组改用逐组独立报告。代码 AST 核对表明模型、数据读取、评分和更新函数逐项相同。 [首轮完整组](checkpoints/policy-lab/horizons-fit-width-v1/partial.json) [恢复后的训练记录](checkpoints/policy-lab/horizons-fit-width-v1-recovered/report.json)

| 参数量与数据量 | 终局监督 Brier | 添加战术监督 Brier | 单组更新耗时 | 单线程 CPU 评分 P95 |
| --- | ---: | ---: | ---: | ---: |
| 11.95M，2,048 池 | 0.19779 | 0.20103 | 17.0–17.2 s | 5.5–5.6 ms |
| 30.15M，2,048 池 | 0.18791 | 0.18634 | 19.0–19.2 s | 12.5–12.7 ms |
| 49.65M，2,048 池 | 0.18428 | 0.17880 | 24.0–24.3 s | 21.4–21.5 ms |
| 100.79M，2,048 池 | 0.14718 | 0.14702 | 41.0–41.1 s | 41.3–43.6 ms |
| 49.65M，512 池 | 0.22194 | 0.23057 | 23.6–24.2 s | 20.8–20.9 ms |

数值取第 1,500 次更新。表内十组共 2,880,000 次位置抽样，累计 CUDA 更新墙钟 250.54 秒，峰值 CUDA 分配 2.68 GiB。首轮中断前另完成两组四分之一数据拟合，共 576,000 次抽样，工件留档。训练 (30{,}235) 个真实位置，测试 (7{,}533) 个留出位置。49.65M 的终局监督全数据相对四分之一数据，Brier 降 0.03766，95% 池配对区间 0.02372–0.05212。全数据继续从 49.65M 扩到 100.79M 时降 0.03710，区间 0.02879–0.04576。各档均在第 500 次取得比第 1,500 次更低的 Brier。模型存储约 385 MiB，M4 Pro 的实际延迟和内存仍待实机核验。 [学习曲线](benchmark_results/policy-lab/horizons-learning-curves-v1.png) [学习数据](benchmark_results/policy-lab/horizons-learning-curves-v1.json) [配对容量／数据统计](benchmark_results/policy-lab/horizons-scale-contrasts-v1.json)

同一 49.65M Preview 和 Draft 下，另抽 72 池和相同三个谱系完成 432 场对照。49.65M 终局版 **21/144**，100.79M 终局版 **17/144**，100.79M 战术版 **14/144**。100.79M 终局版相对 49.65M 终局版为 **−2.78 pp**，95% 卡池配对区间 **−9.03 至 +3.47**。前者完整 Battle 决策 P95 为 95.4–111.9 ms，后者为 46.2–47.1 ms。各组在独立开发赛完成，无非法落子、代选或银行判负。 [容量整赛预登记](benchmark_results/policy-lab/horizons-battle-capacity-design-v1.json) [容量整赛对照](benchmark_results/policy-lab/horizons-capacity-paired-v1.json)

同一公开局面上，另用先前登记的 68 个互斥卡池和 496 个候选位置检验动作价值。标准为预测备选赢面至少高四个百分点。100.79M 终局版在 61 个位置达到门槛，模拟胜负差为 +0.084 pp，95% 卡池区间 −0.227 至 +0.399。所有 100.79M 权重对两个备选的价值差误差均高于始终预测零差。纯 Battle 整赛和同局面动作排序均尚无稳定增益。下一轮应优先从同一公开局面采集实际可执行分支的配对训练监督，分离局势胜负与落子的边际作用。 [模拟迁移核验](benchmark_results/policy-lab/horizons-transfer-v1/report.json)

## 真实决选菜单的同局面动作差

用冻结搜索实际确认的 2–5 个合法动作，每回合最多纳入一次，每个阶段最多两个局面。每个公开假设最多取两个回复，并以两种续局策略运行。匹配整个菜单的回复、初始 HP 分位和新随机数。每条分支保存终局和首个完整回合后的存活数／HP 合成量。模型输入保持在落子前的玩家观测、动作索引及原搜索上下界。对手后排来自公开假设，实战隐藏后排和 RNG 没有传给模型。 [预登记](benchmark_results/policy-lab/action-effect-design-v1.json) [采集](pokemon_agent/research_policy/battle_action_effect_data.py)

用同一观测比较绝对终局监督、终局加动作差监督、再加短期战术差监督。所有动作差可通过对菜单内的预测误差做中心化计算，有效动作与填充位置严格分离。保留卡池和来源对手与训练隔离，离线选择与评分诊断也用互不重叠的随机数。独立整赛仍是胜率的依据。 [训练](pokemon_agent/research_policy/battle_action_effect_train.py) [同随机数方差分析](pokemon_agent/research_policy/battle_action_effect_audit.py) [共同随机数方法](https://business.columbia.edu/sites/default/files-efs/pubfiles/4261/glasserman_yao_guidelines.pdf) [不完全信息博弈的动作价值](https://pmc.ncbi.nlm.nih.gov/articles/PMC10651118/)

主采集在 132 个新开发卡池完成 264 场换座，得到 **1,292 个真实决选局面和 104,088 条模拟续局**。Ace 代码版和 ABRA 提供 1,006 个训练局面、66,384 条续局。公开 Quicksilver 与 Champions Lab Search 提供 286 个留出局面、37,704 条续局。1,263 个局面保留五个动作，另外 29 个保留四个。两批校准另有 19 个局面和 1,744 条续局。 [卡池、阶段及菜单核验](benchmark_results/policy-lab/action-effect-pool-coverage-v1.json)

| 参数量 | 绝对终局 | 加动作差 | 再加短期战术差 |
| --- | ---: | ---: | ---: |
| 11.95M | +0.146 pp | +0.143 pp | −0.009 pp |
| 49.65M | +0.046 pp | +0.062 pp | +0.135 pp |

以上为第 800 步的模拟终局选择差。所有 95% 卡池区间均跨零，七项同预算消融及容量对照差也均跨零。预登记的 11.95M 加战术分支达到门槛 23 次，配对差 **−0.009 pp（−0.230 至 +0.272）**。对 Quicksilver 的单对手模拟差为 **−0.265 pp**。因不满足预登记的平均改招增益，进入三对手资格赛的条件未满足。真实接入校准覆盖六场，模型和影子组都实际评分，均没有改招。 [模型对照及门槛核验](benchmark_results/policy-lab/action-effect-decision-v1.json) [训练曲线](benchmark_results/policy-lab/action-effect-learning-curves-v1.png) [接入校准](benchmark_results/policy-lab/action-effect-live-calibration-audit-v1.json)

两个宽度的六组共抽样 **307,200** 次，RTX 4090 累计更新耗时 **56.83 秒**，峰值训练张量分配约 **1.05 GiB**。Windows 单线程评分 P95 为 11.95M 的 **5.49–5.53 ms** 与 49.65M 的 **20.39–20.63 ms**。八个模型在 286 个留出局面上的 CPU／CUDA 选择完全一致。M4 Pro 已有可直接调用的 CPU／MPS 评分入口，尚待实机数据。初次短校准在统计 NumPy 返回的原生整数时触发属性错误，修正后以原校准数据、独立输出完成三个短拟合。 [形状与行动列核验](benchmark_results/policy-lab/action-effect-native-contract-v1.json) [设备实测](benchmark_results/policy-lab/action-effect-device-v1.json)

共同随机数使 Champions Lab 和公开 Quicksilver 的配对终局差抽样方差分别降 **6.87%** 和 **9.08%**。进一步仅核算处在原搜索允许范围的 401 项备选。两批独立随机数估出的差值噪声方差为 **0.00860**，可重复信号的平方尺度为 **0.00295**。前两回合的信号估计 **0.00725**，95% 配对区间 **0.00058–0.01501**，中盘区间跨零。下一批优先提高同条件下早段决策的重复精度，并用新对手和新卡池确认排序是否迁移。 [耦合方差和独立选择](benchmark_results/policy-lab/action-effect-label-audit-v1.json) [按回合分段的双半样本诊断](benchmark_results/policy-lab/action-effect-label-reliability-v1.json)

## 早段联合动作差的抽样精度

对第 1–2 回合的相同合法菜单复用首三回合，部分分支继续到终局。每局面最多保留两个落在冻结搜索上下界内的备选。只在 Ace 和 ABRA 试点池拟合同情景内三回合场面差与终局差的控制变量系数。公开 Quicksilver 和 Champions Lab 的独立新池，每个情景采 16 次完整模拟和另外 16 次三回合模拟。最后 8 次终局只用于评分，前半用于选择。不同公开情景使用各自的随机序列，匹配动作使用同一随机数与 HP 分位。比较前 2、4、8 次终局，以及 4 次终局加不同数量的短模拟。预先锁定的主要比较为 4 次终局加 8 次短模拟对 8 次终局，并实际计量场景分支耗时。 [设计](benchmark_results/policy-lab/early-precision-design-v1.json) [采集](pokemon_agent/research_policy/battle_precision_data.py) [分析](pokemon_agent/research_policy/battle_precision_audit.py) [多精度蒙特卡洛](https://dspace.mit.edu/entities/publication/f104683d-44c4-40ec-bd06-47502c5c0bfd)

模型训练另作同预算消融。两组均混合上一批的早期训练局面与本批新的试点局面，共享起点、动作菜单、样本顺序和更新次数，唯一变化为新试点标签用每情景两次或八次终局。用于评分的对手与卡池独立于训练。 [训练登记](benchmark_results/policy-lab/early-precision-transfer-design-v1.json) [训练代码](pokemon_agent/research_policy/battle_precision_transfer.py)

主采集完成 **124 场完整换座**，试点和留出共 **62 个新池**。有备选的早段局面为 130 个，试点为 46 个，留出为 84 个，后者来自 38 个留出池中的 34 个。主采集 **34,528 条终局**、**27,520 条三回合短模拟**。另有两个完整校准对局，终局与短模拟各 768 条。旧档 26 个配对时点复核首三回合的结果与整条续局一致，终局差也与原工作进程一致。 [新池核查](benchmark_results/policy-lab/early-precision-pool-audit-v1.json) [模拟路径对照](benchmark_results/policy-lab/early-precision-branch-audit-v1.json)

| 每情景抽样 | 对独立终局参考的 MSE | 模拟选择差，95% 配对区间 | 并发环境的分支 P95 |
| --- | ---: | ---: | ---: |
| 2 次终局 | 0.01201 | −0.319 pp（−1.218 至 +0.418） | 1.58 s |
| 4 次终局 | 0.00624 | +0.216 pp（−0.682 至 +0.950） | 3.20 s |
| 8 次终局 | 0.00462 | +0.395 pp（−0.156 至 +0.994） | 6.35 s |
| 4 次终局 + 8 次短模拟 | 0.00586 | +0.261 pp（−0.189 至 +0.764） | 6.12 s |

直接配对比较四次和两次终局，模拟选招差改善 **+0.535 pp**，95% 区间 **+0.108 至 +1.071**。四次的 Quicksilver 点估计为 −0.478 pp，八次为 +0.026 pp。两个独立半样本从各用两次增至八次时，估计噪声方差从 **0.00802** 降至 **0.00231**，降幅约 71%。试点相关系数为 **0.373**。短模拟方法的预登记比较未建立精度优势，逐池平均工作时间较八次终局多 **238 ms（95% 区间 134–339 ms）**。另在 12 个旧档局面串行测量含重建及 IPC 的实际时间，2 次终局 P95 **694 ms**，4 次 **1,285 ms**。 [独立模拟统计](benchmark_results/policy-lab/early-precision-audit-v1.json) [预算曲线](benchmark_results/policy-lab/early-precision-budget-curve-v1.png) [单工作进程计时](benchmark_results/policy-lab/early-precision-standalone-clock-v1.json)

两档共四组续训完成 **153,600 次抽样、29.28 秒 CUDA 更新、峰值约 1.05 GiB**。用八次相对两次标签，11.95M 在独立模拟上的选招变化为 **−0.226 pp（−0.864 至 +0.347）**，49.65M 为 **−0.112 pp（−0.335 至 0.000）**。两档 Windows 单线程评分 P95 分别为 **5.54–5.85 ms** 与 **21.04–21.32 ms**，84 个局面上四版 CPU／CUDA 决策一致。模拟器与模型均未达到预登记的整赛资格门槛。本批的精度收益可用于离线标签，直接比赛使用需继续降低续局成本或更有效转移到模型。资格脚本首次因展示字段与登记键格式不同触发断言，规范化键格式后按原数据和门槛重算。 [权重与结果](checkpoints/policy-lab/early-precision-transfer-v1/report.json) [设备核验](benchmark_results/policy-lab/early-precision-device-v1.json) [整赛资格核验](benchmark_results/policy-lab/early-precision-qualification-v1.json)

## 早段改招标签的双半样本与容量、数据量对照

冻结搜索确认过的合法动作中，每个早段局面最多保留两项备选。每项备选在多个公开假设上与原招共用模拟随机数。试点每个假设使用八次终局，分成两组各四次。只有两组的有符号动作差方向一致、且八次均值绝对值至少为四个百分点，才将该差写入监督目标。方向不稳的动作以零差入训。每个训练卡池的样本总权重相同。冻结价值网络只生成候选差，线性头学习何时应改招。主要对比固定原招、未校准网络、均值标签校准、稳定标签的纯搜索特征、稳定标签加网络。两组模拟直接改招作为额外参考。 [设计与资格门槛](benchmark_results/policy-lab/early-opportunity-design-v1.json) [训练与留出代码](pokemon_agent/research_policy/battle_opportunity_study.py) [选择性预测研究](https://proceedings.mlr.press/v97/geifman19a.html)

另外登记两档冻结网络和 16／32／64 个训练池的交叉对照。训练池在每个对手谱系内按指纹排序，逐档嵌套。全部头参数及阈值在程序读取留出轨迹前保存。在另外两个对手的相同留出卡池上，前八次模拟只供模拟改招组使用，后八次独立模拟仅用于评分。继续越过早段改招门槛以前，要求至少八次改招、平均模拟差至少 +0.3 pp、95% 卡池区间下界大于零、每个留出对手的点估计非负，以及 Windows 评分 P95 不超过 20 ms。 [容量与数据量登记](benchmark_results/policy-lab/early-opportunity-scaling-design-v1.json)

新采集 **144 场完整换座、157 个早段局面、36,768 条**终局续局，四组在 9950X 并行采集各用 **457–940 秒墙钟时间**。另复用 24 个已登记训练池，形成 64 个训练池中的 126 个有备选局面，共 180 项候选，其中 35 项方向稳定且为正，29 项方向稳定且为负，116 项写入零差。独立留出为 32 个新卡池的 77 个早段局面。这里的完整赛是冻结策略提供的来源轨迹。 [数据与来源整赛](benchmark_results/policy-lab/early-opportunity-pool-audit-v1.json)

| 架构与训练池 | 留出动作差 RMSE | 留出模拟选招差（95% 卡池配对区间） | 评分 P95 |
| --- | ---: | ---: | ---: |
| 11.95M，16 池 | 10.97 pp | +0.615 pp（−0.551 至 +2.214） | 5.90 ms |
| 11.95M，32 池 | 10.19 pp | +1.091 pp（−0.260 至 +2.796） | 5.84 ms |
| 11.95M，64 池 | 9.66 pp | +0.918 pp（−0.385 至 +2.591） | 5.98 ms |
| 49.65M，16 池 | 11.03 pp | +0.277 pp（−0.544 至 +1.118） | 21.00 ms |
| 49.65M，32 池 | 10.24 pp | +1.108 pp（−0.217 至 +2.798） | 21.17 ms |
| 49.65M，64 池 | 9.66 pp | +1.175 pp（−0.352 至 +3.029） | 21.24 ms |

每个骨干均冻结。本次新训练只拟合岭回归头，六组数据量对照共用约 **5.82 秒**单线程 CPU 拟合时间，主试验另用 **0.72 秒**。扩大训练池降低两种容量的动作差预测误差。两种骨干在六个条件下的模拟决策增益区间都跨零，49.65M 评分约为 11.95M 的 3.6 倍。当前阶段没有新增 GPU 更新。FP32 参数约占 45.6／189.4 MiB，M4 Pro 端到端延迟与峰值进程内存仍待实测。Windows 干运行曾遇到 PyTorch 与 NumPy 调用不同 OpenMP 动态库的冲突，改用同一套 PyTorch 线性代数后重跑通过。 [容量与数据量对照](checkpoints/policy-lab/early-opportunity-fit-v1/scaling-report.json) [曲线](benchmark_results/policy-lab/early-opportunity-scaling-curve-v1.png)

主候选建议改招 20 次，其中 10 次在独立模拟中为正、8 次为负、2 次持平。对于纯搜索特征，加入网络的配对模拟差 **+0.335 pp（−0.019 至 +0.795）**。直接采用两个四抽样终局均同向的筛选在 13 个局面全部得到正的独立模拟差，平均 **+2.542 pp（+1.101 至 +4.335）**。直接复核使用了实际候选尚无的额外模拟预算。主候选的 95% 下界跨过零，未获预登记的候选整赛资格。 [主要结果与时间](checkpoints/policy-lab/early-opportunity-fit-v1/report.json) [逐局面评分](checkpoints/policy-lab/early-opportunity-fit-v1/details.json) [归档](../../archive/policy-lab-20261127/battle-early-opportunity-v50.manifest.json)

### 固定抽样量的 Windows 并行成本

沿用双半筛选的八次终局，同一设置下比较串行和四进程。12 个存档局面上的终局值与三回合场面值逐项一致。两动作复核 P95 从 2,462 ms 降到 763 ms，四进程限时组为 745 ms，12 个局面均在上限内完成。Windows 对一个热身局面的四个 Node 进程测得合计常驻工作集约 737 MiB、私有工作集约 594 MiB。内存为该时点快照，M4 Pro 的时钟及进程内存待实机衡量。网络权重沿用冻结对照，本批无新增神经网络训练。 [计时和分支核验](benchmark_results/policy-lab/early-parallel-profile-v1.json) [进程内存](benchmark_results/policy-lab/early-parallel-worker-memory-v1.json) [整赛协议](POLICY_LAB_RESEARCH.md#双半终局确认的并行比赛对照)

## 从公开阵容假设学习实录联合回复

在 **832 个新开发卡池**上，Champions Lab Search、EZPE、ABRA DODUO 和 VGC-Bench BC 各自对 Joint 与 Tactical 做完整换座，共 **3,328 场**。采集阶段保存双方实际动作以重放比赛。在动作评分之前，Search85 只根据己方视角、公开事件和两套候选对手阵容重建合法菜单。真正的对手动作在假设重建和编码完成后用于生成标签，并按各候选阵容的公开后验合并可能性。没有可映射动作的位置保留为覆盖缺口。公开假设的研究参考来自不完全信息搜索及 VGC 跨队伍基准。 [方法参考](https://arxiv.org/abs/2007.13544) [VGC-Bench](https://arxiv.org/abs/2506.10326) [训练登记](benchmark_results/policy-lab/reply-public-design-v3.json)

Champions Lab 和 EZPE 共 512 个训练池、128 个内部验证池。ABRA 和 VGC-Bench 的 192 个新池整族排除在本批续训外。初始预训练曾使用 ABRA，VGC-Bench 在该预训练中也按谱系留出。四族共重放 16,022 个可评局面，其中 15,493 项有可映射动作，覆盖 2,673,568 项公开假设内合法联合选项。训练、验证和新留出分别有 9,582、2,406、3,505 项可评分回复。新留出另有 164 项落在两个假设之外。固定使用 80% 原概率与 20% 网络概率，并以 3% 均匀平滑计量实录动作的 NLL。七项回复预算保持一致。 [训练与留出记录](checkpoints/policy-lab/reply-public-adapt-v1/audit.json)

| 参数 | 留出 NLL | 七项真实回复覆盖 | CUDA 训练段墙钟 | Windows 单线程 P95 |
| --- | ---: | ---: | ---: | ---: |
| 原启发式先验 | 5.246 | 46.33% | — | — |
| 1.15M | 4.119 | 49.76% | 9.92 s | 0.53 ms |
| 11.66M | 4.047 | 50.67% | 10.73 s | 1.88 ms |
| 44.50M | 4.134 | 50.41% | 17.54 s | 9.19 ms |

三组共享采样序列、学习率和 1,600 步，共 **230,400 次训练抽样**，RTX 4090 的训练及验证墙钟合计 **38.18 秒**，峰值分配约 **1.57 GiB**。11.66M 扩至 44.50M 时复制隐层并平分输出，成对扰动保持初始输出并打破梯度对称性。44.50M 在本批数据的留出 NLL 比 11.66M 高 **0.087**（95% 卡池配对区间 **0.076–0.098**）。11.66M 与 44.50M 均在 400 步取得本批最佳验证值，后续验证收益下降。Windows P95 含两假设的向前计算和排序，排除世界重建和状态编码。Mac 实机数据待补。 [容量曲线](benchmark_results/policy-lab/reply-public-scaling-v1.png) [权重与训练曲线](checkpoints/policy-lab/reply-public-adapt-v1/training.json)

11.66M 的七项回复覆盖较原先验按池提高 **4.27 pp**（95% 区间 **2.97–5.70**）。对 ABRA 为 **+7.47 pp**（**+5.27 至 +9.71**），对 VGC-Bench 为 **+1.08 pp**（**−0.29 至 +2.46**）。相对未续训的同款先验，NLL 降幅为 **0.221**（**0.181–0.263**），七项覆盖净差 **+0.72 pp**（**−0.26 至 +1.67**）。含无法映射的 164 项在内时，候选覆盖约 48.41%，原先验约 44.26%。预登记 11.66M 通过预测门槛，并进入独立开发整赛。 [完整预测消融](checkpoints/policy-lab/reply-public-adapt-v1/audit.json)

同一批 64 个准备好的输入在 Windows CPU 与 CUDA 上逐项排序相同，三档模型的最大概率差低于 3.3×10⁻⁷。11.66M 的 FP32 参数约 **44.5 MiB**，44.50M 约 **169.7 MiB**。可移植入口支持选择 CPU、CUDA 或 MPS，设备间复制在计时段外；MPS 的排名一致性和端到端性能待实机。 [设备记录](benchmark_results/policy-lab/reply-public-device-v1.json) [可移植入口](pokemon_agent/research_policy/reply_public_device.py)

## 回复预测到战术选招的迁移

冻结上一批选定的 11.66M 第 400 步权重及 20% 混合比例。训练端复用 Champions Lab 与 EZPE 各 72 个已经登记的池，留出端另取 ABRA 与 VGC-Bench 各 48 池。576 场训练回放得到 78 个早期选招分歧，其中 77 个可标注，分布在 41 个池。384 场留出回放得到 51 个分歧，49 个可标注。每局最多收录一次分歧。两组共进行 275,784 条短模拟和 2,408 条终局续局。Windows 回放各用 280.69 秒和 225.51 秒墙钟，分别在并行负载下测得。CPU 岭回归拟合和选定阈值用 0.0095 秒，本批新增 GPU 权重更新为零。 [实验登记](benchmark_results/policy-lab/reply-leverage-design-v2.json) [拟合](checkpoints/policy-lab/reply-leverage-v1/selection.json) [独立留出](checkpoints/policy-lab/reply-leverage-v1/report.json)

| 分歧时的选招策略 | 留出采纳数 | 每场来源赛的配对续局差 | 95% 按池区间 |
| --- | ---: | ---: | ---: |
| 始终采用 20% 神经先验 | 49 | −0.36 pp | −1.97 至 +1.00 pp |
| 按搜索分差筛选 | 18 | −0.46 pp | −1.83 至 +0.52 pp |
| 按训练得到的岭回归预测筛选 | 18 | −0.55 pp | −1.90 至 +0.40 pp |

表内以全部 384 场作分母。两个无法把实录回复合法映射到公开假设的局面，在最极端结果下会使总差移动至多 0.52 pp。学习门控没有达到正收益下界或跨谱系一致性的预登记门槛。该监督池中，大量训练时间用在验证选招是否分歧，有终局标签的样本只有 77 条。扩大参数前，需要先解决真实执行器分歧的采集效率与监督稀疏度。 [训练回放](benchmark_results/policy-lab/reply-leverage-train/completed.json) [留出回放](benchmark_results/policy-lab/reply-leverage-held/completed.json)

## 真实决选的监督密度和终局信号

98 场来源赛中，训练组是 Ace Trainer 与 Champions Lab Search 的 48 场，留出组是公开 Quicksilver、Pivot Pressure 与 ABRA 的另外 48 场，另有两场接入校准。采集流程保留 476 份冻结搜索实际决选菜单及 1,817 个双边实录动作。主批至少有一个分差接近的备选且成功标注的，训练为 **134** 个、留出为 **125** 个。其终局标注共 19,440 条，训练与留出计算墙钟分别为 33.54 和 34.60 秒。接入校准另有六份标注及 400 条续局。 [完整来源赛](benchmark_results/policy-lab/live-finalist-pool-audit-v1.json) [训练样本](benchmark_results/policy-lab/live-finalist-label-train/report.json) [留出样本](benchmark_results/policy-lab/live-finalist-label-held/report.json)

| 筛选方式 | 留出改招局数 | 两种回复等权的平均续局差 | 95% 卡池区间 |
| --- | ---: | ---: | ---: |
| 仅按最接近的确认分差 | 17 | +1.76 pp | −0.52 至 +4.43 pp |
| 实录回复监督 | 2 | −0.26 pp | −0.72 至 0 pp |
| 原先验抽样监督 | 7 | +0.13 pp | −0.59 至 +1.11 pp |
| 双目标等权监督 | 4 | −0.26 pp | −0.72 至 0 pp |

三组岭回归含交叉校准共用 0.016 秒单线程 CPU 拟合，无 GPU 更新。分母包括全部 48 场独立留出来源赛及未改招的局。预选的等权监督未满足晋级门槛。独立抽样的机会分析中，从实际回复可合法映射的假设采样筛选，在第二半抽样上，原先验和实录回复两个指标等权为 **+4.69 pp**（**+0.39 至 +9.24**）。采用真实回复可合法映射的假设有可能影响结论，需要用全体公开假设再核对可运行的选招信号。 [拟合](checkpoints/policy-lab/live-finalist-value-v1/selection.json) [消融和独立抽样](checkpoints/policy-lab/live-finalist-value-v1/report.json)

随后的机制复核在同一批已登记留出局面上，从全部已经确认己方候选的公开假设重新抽种子。挑选动作只依赖原先验，产物锁定后才合并实录标签。6 进程在 **8.26 秒**内完成 **1,808 条**终局续局，15 个建议均成功对上独立评分。两指标等权为 **+2.73 pp**（**+0.20 至 +5.86**），基于实录回复单独评分为 **+2.86 pp**（**−0.13 至 +6.51**）。分对手等权点差为 Pivot Pressure **+5.99 pp**、公开 Quicksilver **−1.25 pp**、ABRA **0 pp**。结果支持在新池测定限时方案，并核查对手风格变化造成的风险。 [全部公开假设的先验复核](benchmark_results/policy-lab/live-finalist-public-redraw-v1/report.json)

## 四档价值网络在实战决选上的迁移

锁定上一代同样使用 2,048 个训练池、每档 1,500 次更新的四份终局价值权重。本批按完整动作记录重放另外 48 场实战来源赛，终局胜负全部一致。通过同一合法动作投影对 125 个独立决选菜单中的 120 个评分，包含 231 个相对原招的备选，另外五个未完成投影。把实录回复与先验回复的配对终局差等权平均作为目标，比较各容量预测的动作差。决策效果的分母保留全部 48 场。 [预登记](benchmark_results/policy-lab/public-terminal-scale-design-v1.json) [Windows CPU 对照](benchmark_results/policy-lab/public-terminal-scale-cpu-v1.json) [RTX 4090 对照](benchmark_results/policy-lab/public-terminal-scale-cuda-v1.json)

| 参数 | 动作差 MAE | 4 pp 门槛模拟增量 | Windows CPU／4090 单菜单 P95 |
| ---: | ---: | ---: | ---: |
| 11.95M | 0.07300 | +0.26 pp | 7.18／2.48 ms |
| 30.15M | 0.07377 | −0.13 pp | 15.40／4.11 ms |
| 49.65M | 0.08150 | −0.46 pp | 25.09／3.91 ms |
| 100.79M | 0.08795 | −0.26 pp | 54.25／2.39 ms |

始终预测备选与原招等值的 MAE 为 0.07304。49.65M 和 100.79M 的动作差 MAE 相对该基线分别增加 **0.00846**（**95% 0.00120–0.01473**）和 **0.01491**（**0.00796–0.02158**）。门槛下的模拟增量均未建立正的区间下界。此处时钟是共享系统负载下、输入已就绪的 120 次单菜单前向，尚缺 Mac 实机和端到端测量。本批沿用权重，下一步需要把训练目标对齐到具体动作对胜负的边际作用。 [容量曲线](benchmark_results/policy-lab/public-terminal-scale-v1.png)

120 份固定玩家观测和候选索引另存为跨平台推理包，评分入口按权重及配置 SHA-256 识别模型。包内只有评分输入和动作索引，可在其他设备直接比较前向计算。Windows CPU 与 RTX 4090 的四档共 **479/480** 个首选一致，唯一分歧出现在 30.15M。M4 Pro 实机应以同一推理包测 CPU/MPS 的延迟和排名，再验证整场内存和时限。 [输入包清单](benchmark_results/policy-lab/public-terminal-portable-menu-v1.json) [跨设备比较](benchmark_results/policy-lab/public-terminal-portable-comparison-v1.json) [可移植评分入口](pokemon_agent/research_policy/portable_finalist_profile.py)

## 训练成对动作收益的完整分布

训练相较同一原招的五档终局差，分别为 −1、−0.5、0、0.5 和 1。每个标签来自两项行动在相同公开假设和同一随机种子下的终局。网络和搜索分差是同一可见局面的输入，交换两个候选使预测分布反向。均值组和分布组拥有相同模型及辅助任务。两组都监督期望收益和已有轨迹的终局、策略，分布组另拟合五档经验频率。 [训练设计](benchmark_results/policy-lab/terminal-confirmation-distribution-design-v1.json) [模型和训练代码](pokemon_agent/research_policy/paired_terminal_distribution.py)

四档、两目标共八组分别训练 **1,200 步**。同配方输入包括来自 104 个旧开发池的 **1,006** 个动作配对菜单，以及 2,048 个旧训练池的 **30,235** 个实录决策。总抽样 **1,536,000 次**，其中成对菜单 614,400 次、轨迹状态 921,600 次。RTX 4090 的训练墙钟合计 **312.35 秒**，峰值 CUDA 张量分配约 **2.53 GiB**。另留 28 个旧动作差池。所有八份最终权重都在研究目录与独立归档中保存。 [训练与选择](checkpoints/policy-lab/paired-terminal-distribution-v1/report.json) [中间两档](checkpoints/policy-lab/paired-terminal-distribution-widths-v1/report.json) [权重清单](../../archive/policy-lab-20261127/paired-terminal-distribution-v56-models.manifest.json)

| 参数 | 动作差 MAE，均值／分布 | 真实菜单的分布组模拟增量 | 95% 卡池区间 |
| ---: | ---: | ---: | ---: |
| 11.98M | 0.13217／0.11323 | +2.73 pp | +0.72 至 +5.08 pp |
| 30.18M | 0.13438／0.11261 | −0.33 pp | −2.47 至 +1.76 pp |
| 49.69M | 0.13002／0.11252 | +2.54 pp | −0.59 至 +6.05 pp |
| 100.82M | 0.13204／0.10961 | +2.86 pp | +0.52 至 +5.53 pp |

表中误差来自 286 个与训练池隔离的模拟标签，零差基线 MAE 为 0.09557。模拟增量来自另一批已登记的 48 场实战来源赛，本批重放其中 120 个可映射的准确候选菜单。采用固定 4 pp 门槛，以全部来源赛为分母，每场最多计一次建议。100.82M 的分布目标相对同宽均值目标为 **+1.89 pp**（**+0.07 至 +3.91**）。100.82M 分布版相对 11.98M 分布版为 **+0.13 pp**（**−1.69 至 +2.28**）。容量的收益仍未得到支持，两档需要独立完整比赛确认。 [四档曲线](benchmark_results/policy-lab/terminal-confirmation-scaling-v1.png) [按对手配对结果](benchmark_results/policy-lab/terminal-confirmation-distribution-families-v1.json)

11.98M／100.82M 分布版 Windows 单线程前向 P95 为 **6.31／46.19 ms**，4090 为 **2.95／3.80 ms**，两档的 CPU／CUDA 首选在各 120 个样本上全部一致。FP32 权重约 **45.7／384.6 MiB**。实际筛选还要计入公开观测和合法候选投影，M4 Pro 的时钟、内存与整赛表现待实机验证。 [设备对照](benchmark_results/policy-lab/terminal-confirmation-distribution-portability-v1.json)

## 固定计算量下的训练池覆盖

在 ABRA 和 Ace 的训练数据内分别随机排序卡池，取嵌套的四分之一和二分之一。26、52 和 104 个卡池分别包含 242、502 和 1,006 份唯一候选菜单。保留两档原始热启动权重、每臂 1,200 次优化、相同 batch 和辅助轨迹抽样。104 池使用同配方已归档的分布模型。四份新权重合计训练 **4,800 步、768,000 次抽样**，其中配对菜单 307,200 次、辅助轨迹 460,800 次，RTX 4090 优化时间 **157.70 秒**、完整流程 **168.63 秒**、峰值 CUDA 张量占用 **2.53 GiB**。只使用此前登记的开发数据。每档每个数据量仅一次嵌套划分和训练种子。 [设计](benchmark_results/policy-lab/distribution-qualification-v57-rerun/data-scale-design.json) [训练指标](checkpoints/policy-lab/paired-terminal-distribution-data-scale-v57/report.json) [权重与校验清单](../../archive/policy-lab-20261127/paired-terminal-distribution-data-scale-v57.manifest.json)

| 参数量 | 唯一训练池 | 留出标签 MAE | 独立菜单模拟差（百分点，95% 卡池配对区间） | CUDA 优化时长 |
| ---: | ---: | ---: | ---: | ---: |
| 11.98M | 26 | 0.11220 | +2.21 [−1.37, +5.86] | 40.28 秒 |
| 11.98M | 52 | 0.11344 | +2.99 [−0.39, +6.38] | 36.73 秒 |
| 11.98M | 104 | 0.11323 | +2.73 [+0.72, +5.08] | 36.84 秒 |
| 100.82M | 26 | 0.11233 | +2.41 [−0.26, +5.34] | 41.28 秒 |
| 100.82M | 52 | 0.11020 | +1.76 [−1.04, +4.82] | 39.42 秒 |
| 100.82M | 104 | 0.10961 | +2.86 [+0.52, +5.53] | 40.76 秒 |

100.82M 的标签 MAE 随池覆盖扩大而下降，模拟改招收益呈非单调变化。小数据与全数据的四个直接配对差区间均跨零，所有最终模型的标签 MAE 高于零差基线 0.09557。当前同配方的结果支持继续扩大独立局面与对手覆盖，以实测区分数据规模和容量的影响。模拟表基于 24 个来源卡池，只有 104 池的既有两档按预登记设计进入新完整比赛。 [数据量曲线](benchmark_results/policy-lab/distribution-qualification-v57-rerun/data-scale.png)

对 28 个历史留出池的 286 个菜单，按相同搜索门槛留下 401 个替代动作。两份独立续局样本的收益相关系数为 **0.26**，公开 Quicksilver 子集为 **0.12**。401 个动作中 245 个在两份样本上均为零差，37 个的符号相反。两半分别提名后交由另一半评分，按池汇总的模拟均值从 +1.30／+2.14 pp 变为 +0.14／+0.16 pp，两种区间均跨零。后续标签采集优先安排多策略、不同实际局面及独立随机种子复核。 [成对标签复核](benchmark_results/policy-lab/distribution-qualification-v57-rerun/label-replication.json)

相同的 120 个公开观测、候选索引与搜索分差已封装。`profile` 只需 PyTorch、NumPy、研究代码、JSON/NPZ 输入和同一权重及配置文件，启动时核验哈希。M4 Pro 计时可将 `--device` 设为 `mps` 或 `cpu`。评分同步设备并记录单菜单 P50、P95、最大延迟、排行和可用的设备内存指标。整赛部署还需要另测解析、候选映射和搜索的合并时钟。

```sh
python -m pokemon_agent.research_policy.portable_distribution_profile profile \
  --device mps --bundle benchmark_results/policy-lab/distribution-qualification-v57-rerun/portable-menus.json \
  --checkpoint checkpoints/policy-lab/paired-terminal-distribution-v1/width-448-distribution/selected.pt \
  --checkpoint checkpoints/policy-lab/paired-terminal-distribution-v1/width-1328-distribution/selected.pt \
  --output paired-distribution-mps.json
```

[跨平台输入清单](benchmark_results/policy-lab/distribution-qualification-v57-rerun/portable-menus.json) [推理入口](pokemon_agent/research_policy/portable_distribution_profile.py)

复跑可携带的评分包时，两档 Windows 单线程 CPU 单菜单 P95 分别为 **6.06** 和 **44.53 ms**，4090 分别为 **3.80** 和 **4.42 ms**。各档 120 个首选在 CPU／CUDA 全部一致。当前是准备输入后的模型前向时钟，M4 Pro 尚待实测。 [本次跨设备对照](benchmark_results/policy-lab/distribution-qualification-v57-rerun/portable-parity.json)

## 固定卡池与菜单数的对手覆盖消融

11.98M 和 100.82M 各训练三组。只用 Ace、只用 ABRA 和各用一半的混合组都选 **32 个既有训练卡池**、**224 个唯一菜单**。同源卡池内先固定洗牌，再按池轮流取样，混合组每个来源给出 112 个菜单。每组保留相同的骨干初始化、1,200 步和辅助轨迹抽样。六组完成 **7,200 次更新、1,152,000 次抽样**，其中配对菜单 460,800 次，轨迹 691,200 次。RTX 4090 优化共 **299.56 秒**，整个训练流程 314.62 秒，峰值 CUDA 张量分配 **2.53 GiB**。 [数据选择](benchmark_results/policy-lab/distribution-replication-v58/family-scale-design.json) [训练与复验](checkpoints/policy-lab/terminal-family-scale-v58/report.json) [六组权重归档](../../archive/policy-lab-20261127/terminal-family-scale-v58.manifest.json)

| 参数量 | Ace 单来源模拟收益 | ABRA 单来源模拟收益 | 混合来源模拟收益 | 混合减两单来源均值，95% 卡池区间 |
| ---: | ---: | ---: | ---: | ---: |
| 11.98M | +1.63 pp | +0.07 pp | +2.15 pp | **+1.30 pp [−1.89, +4.88]** |
| 100.82M | +0.98 pp | +0.98 pp | −0.65 pp | **−1.63 pp [−3.09, −0.20]** |

测量来自历史开发集的 24 个完整来源池和 120 个可映射菜单。大模型在低数据量下混合来源出现负向模拟差，小模型的正向点差区间跨零。两档按同一次池子划分训练。公开 Quicksilver 子集仅五池，两个容量的混合来源点差区间都跨零。实战复验独立使用上一轮注册的 100.82M 全数据权重。 [分对手与容量数据](checkpoints/policy-lab/terminal-family-scale-v58/report.json)

同批 Windows 精度消融固定 100.82M 权重和 120 个菜单，在合法候选与 0.04 改招门槛之后比较结果。CPU BF16 让参数占用从 384.62 降到 192.31 MiB，同机同期负载下前向 P95 从 **115.18 降到 29.83 ms**。CUDA FP16 从 **5.11 降到 4.20 ms**。两种低精度相对各自 FP32 各出现 **1/120** 次门槛后选择差，比赛复验继续使用锁定 FP32。该数据只测已备好的模型输入，M4 Pro 实机仍待验证。 [低精度报告](benchmark_results/policy-lab/distribution-replication-v58/precision-profile.json)

随后将 Champions Lab 的 16 个新训练池、172 个新菜单加入已有的 104 池、1,006 菜单。三谱系训练共 **120 池、1,178 菜单**，两档仍固定 1,200 步及原辅助目标。历史 Champions Lab 留出不再作为未见对手，保留公开 Quicksilver 的 12 池用于离线标签检查。与原权重的直接比较使用另一批历史实战来源的 24 个池和 120 个菜单。11.98M 和 100.82M 的模拟选招差分别为 **−0.85 pp**（**−2.21 至 +0.26**）和 **−2.41 pp**（**−5.27 至 +0.33**）。两次额外训练优化 **61.53 秒**，合计新增 **384,000 次抽样**。本批八组累计 **9,600 步、1,536,000 次抽样、361.09 秒 CUDA 优化**。第三谱系的加入与数据量的扩大在这项比较中同时发生。当前候选生成优先检验标签可靠性和跨续局策略迁移。 [第三谱系设计](benchmark_results/policy-lab/distribution-replication-v58/third-family-design.json) [配对评估](benchmark_results/policy-lab/distribution-replication-v58/third-family-transfer.json) [两份新增权重](../../archive/policy-lab-20261127/terminal-third-family-v58.manifest.json)

## 学习四个续局条件下的动作收益

两档均从同一已归档分布权重起步。输出头增加四种续局条件，分别预测五档带符号终局差。每一条件内换序应使收益分布反向。等参数对照把全部样本混成一个分布并给四个头共同监督。交叉组保留四个条件各自的经验分布。两组使用相同的 108 个新训练菜单、历史辅助轨迹和优化配置。两组均在最低续局预测的固定 0.04 门槛下比较，另保留平均预测做解释。 [训练设计](benchmark_results/policy-lab/crossed-terminal-v59/training-design.json) [模型实现](pokemon_agent/research_policy/crossed_terminal_train.py) [数据生成](POLICY_LAB_RESEARCH.md#独立续局策略与随机样本)

四组共完成 **4,800 步、768,000 次抽样**，其中配对菜单 307,200 次，辅助轨迹 460,800 次。RTX 4090 优化耗时 **122.63 秒**，峰值 CUDA 张量占用 **2.53 GiB**。两个容量的同参数对照先验、训练步数和批量一致。以下为 20 个新留出池上每座最多一次提名的模拟终局差。

| 模型参数 | 混合标签 | 交叉标签 | 交叉相对混合的差，95% 卡池区间 |
| ---: | ---: | ---: | ---: |
| 11.98M | +1.09 pp | +1.23 pp | +0.13 pp [−0.66, +0.91] |
| 100.83M | +2.53 pp | +4.16 pp | +1.62 pp [+0.37, +3.32] |

100.83M 交叉模型 12 次模拟提名，绝对增益区间 **+0.98 至 +7.97 pp**。两批种子各自估计的绝对增益 **+5.48** 与 **+2.83 pp**。公开 Quicksilver 子集为 +3.53 pp（−0.92 至 +10.04），Champions Lab 子集为 +4.58 pp（+0.88 至 +9.32）。仅 100.83M 达到预登记的完整开发赛资格。 [训练、离线筛选和区间](checkpoints/policy-lab/crossed-terminal-v59/report.json) [四份权重](../../archive/policy-lab-20261127/crossed-terminal-v59-models.manifest.json)

Windows FP32 单菜单前向 P95 为 **6.84／40.83 ms**（CPU 单线程）与 **2.39／2.37 ms**（RTX 4090），各档 120 个菜单在两个设备的门槛后动作全部一致。100.83M 权重约 **384.62 MiB**。可移植入口支持用同一固定输入和权重在 MPS 上计时，M4 Pro 整局时钟与内存仍待实机验证。 [Windows 对照](benchmark_results/policy-lab/crossed-terminal-v59/profile-parity.json) [跨平台计时入口](pokemon_agent/research_policy/crossed_terminal_profile.py)

PokaiTrainer 用解算器内部节点补充价值监督，在实际发生的分支上混入真实终局结果，以控制自举偏差。作者在公开队表赛制仍观察到开局价值偏乐观。对应到课程项目，条件标签能分离本地续局策略的影响，后续可单独测量来自实际对弈的校准目标与更强续局策略的贡献。 [PokaiTrainer 训练方法](https://arxiv.org/html/2608.29197v2#S4.SS6) [价值校准限制](https://arxiv.org/html/2608.29197v2#S7)

该容量的整赛结果来自另行注册的 24 个开发池。交叉标签执行 41/48（85.42%，95% 区间 75.00%–93.75%），冻结 40/48、同算力影子 41/48。交叉组相对等参数混合组的自身影子调整结果为 +0.00 pp（95% 区间 −8.33 至 +8.33）。小宽度未通过模拟筛选，本批未在新池直接比较大小模型的完整胜率。未通过完整开发赛门槛，保留冻结冠军。 [完整整赛审计](benchmark_results/policy-lab/crossed-terminal-live-v59/audit.json)

## 实战终局与同容量蒸馏

从 11.98M 和 100.83M 的交叉模型起步。每档采用相同初始化、抽样、历史辅助轨迹与 1,000 步更新。蒸馏对照拟合同一候选上的原模型分布。实战终局组在抽到的合法备选上将原分布与实际配对终局按 65% 和 35% 混合。每组一次性使用末步权重，留出卡池以抽样概率校正的完整菜单提名效应评估。 [GPU 实现](pokemon_agent/research_policy/real_terminal_pair_train.py) [预登记](benchmark_results/policy-lab/real-terminal-pairs-v60/fit-design.json)

RTX 4090 接入校准分别更新 32 步，11.98M 和 100.83M 的优化耗时为 1.30 和 1.37 秒。校准重用六个试跑菜单，只验证训练接口和实际配对数据的投影。独立开发数据采集以 72 个新池注册，未参与该校准。 [GPU 校准证据](benchmark_results/policy-lab/real-terminal-pairs-v60/gpu-calibration.json) [终局采集与对手覆盖](POLICY_LAB_RESEARCH.md#实际策略的配对终局)

主批训练结束。两档四组优化 103.25 秒，4,000 步，配对菜单抽样 256,000 次，辅助轨迹抽样 384,000 次。真正独立的训练配对有 75 个，只有 2 个终局差非零。100.83M 的真实终局组相对原招为 +1.56 pp（95% 区间 −3.13 至 +6.25），相对同预算蒸馏 +0.00 pp（95% 区间 +0.00 至 +0.00）。两档均未晋级，保留冻结冠军。两个估计都使用 32 个登记留出池的抽样权重。 [训练留出与消融](checkpoints/policy-lab/real-terminal-pairs-v60/report.json) [完整阶段报告](RESEARCH_CHECKPOINT_V60.md)
