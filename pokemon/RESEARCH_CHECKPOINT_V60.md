# Pokémon Agent v60 阶段报告

**未发现可复现的 100M 独立收益。**两档均未通过预登记留出门槛，冻结冠军继续保留。82.23% 冻结版仍是经过最终盲测的最强版本。公开 Quicksilver 421/512，95% 卡池配对区间 78.71%–85.55%，距 85% 点估计目标 2.77 个百分点。本批最终盲测池抽取为零。 [冻结结果](../../archive/frozen-82.23/matches.json) [v60 模型报告](checkpoints/policy-lab/real-terminal-pairs-v60/report.json)

## 真实终局配对

两个试跑组先完成 24 场并单独封存。主批 **72 个新池、432 场完整 Draft、Preview、Battle 实战**，含训练 40 池与留出 32 池。每座先跑冻结策略，再从同一开局重放原招与抽中备选。抽样使用可见局面哈希伪随机化，名义概率为 1 或 1/2。三组比较共享目标回合以前的实际提交及对手在目标回合的提交。双方恢复原策略续局后由 Showdown 判定真实胜者。公开 Quicksilver 进入训练和留出两个完全不同的卡池组。Champions Lab 的历史轨迹已用作辅助监督，Pivot 与 Ace 同谱系。 [预登记](benchmark_results/policy-lab/real-terminal-pairs-v60/design.json) [逐批审计](benchmark_results/policy-lab/real-terminal-pairs-v60/audit.json)

| 对手与用途 | 来源冻结 | 原招重放 | 随机备选重放 | 可用配对 | 改善／恶化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 训练 · Ace 本地代码 | 29/32 | 29/32 | 29/32 | 29 | 1／1 |
| 训练 · ABRA DODUO | 31/32 | 31/32 | 31/32 | 32 | 0／0 |
| 训练 · 公开 Quicksilver | 12/16 | 13/16 | 14/16 | 14 | 0／0 |
| 留出 · 公开 Quicksilver | 10/16 | 9/16 | 10/16 | 14 | 3／3 |
| 留出 · Champions Lab Search | 31/32 | 31/32 | 29/32 | 32 | 0／2 |
| 留出 · Pivot Pressure | 13/16 | 13/16 | 13/16 | 14 | 1／1 |
| 合计 | 126/144 | 126/144 | 126/144 | 135 | 5／7 |

独立性审计将主批 72 池和试跑四池加入长期账本，累计 145,335 个不同卡池指纹。实际标签训练 **75** 个，留出 **60** 个。**123/135** 个原招和备选的终局得分相同。具备有效配对的场次里有 **1** 场的原招重放与来源赛胜者不同。后续策略的时限波动仍可改变部分胜负。 [卡池审计](benchmark_results/policy-lab/real-terminal-pairs-v60/pool-audit.json)

## 大模型消融

两档容量沿用 v59 同款交叉分布权重。每档两组各更新 1,000 步，共 **4,000 步、640,000 次抽样**，含 256,000 次配对标签抽样与 384,000 次辅助轨迹抽样。RTX 4090 优化 **103.25 秒**，峰值 CUDA 张量 **2.52 GiB**，含加载、保存和核验总墙钟 **107.35 秒**。实际组将抽中备选的教师分布与配对胜负按 65% 和 35% 混合。对照组用相同数据、参数和更新预算拟合原教师。 [训练注册](benchmark_results/policy-lab/real-terminal-pairs-v60/fit-design.json) [四组权重与曲线](checkpoints/policy-lab/real-terminal-pairs-v60/report.json)

以下以百分点显示 32 个登记留出卡池的离线估计与 95% 区间。只有模型提名与历史实际抽样相同的场次才直接得到该备选的终局标签，按登记抽样概率倒数校正。每个池保留两座，未提名计零。结果衡量单次变招估计，可通过候选资格门槛后再锁定整赛。

| 容量 | 起点 | 同预算蒸馏 | 真实终局 | 真实相对蒸馏 | 真实组命中实际抽样 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 11.98M | −3.13 [−9.38 至 0.00] | −3.13 [−9.38 至 0.00] | −3.13 [−9.38 至 0.00] | 0.00 [0.00 至 0.00] | 6/8 |
| 100.83M | +1.56 [−3.13 至 +6.25] | +1.56 [−3.13 至 +6.25] | +1.56 [−3.13 至 +6.25] | 0.00 [0.00 至 0.00] | 10/12 |

资格规则要求实际命中已抽样备选至少八次，且相对沿用原招及同预算蒸馏的配对区间下界均为正。100.83M 的真实组比同预算组多命中一次历史抽样。两个模型在这批留出池得到的加权终局差逐池相同，导致本批差值重采样区间退化为零，样本外效应仍待检验。真实组、蒸馏组和训练起点的留出 NLL 分别为 0.5300、0.5305 和 0.5217。两档均未通过预登记留出门槛，冻结冠军继续保留。 [末步逐项审计](checkpoints/policy-lab/real-terminal-pairs-v60/report.json)

## 二十多个小时花在哪里

目标账本的二十多个小时是线程经过时间。可复算的 v50–v60 已登记 **5,684 场完整比赛**，其中 v60 为 456 场。它们包含来源赛、换座对照和接入试跑，模拟分支单列。较早 v47 另外完成 6,148 场。v57–v59 三轮公开 Quicksilver 的完整对照单组分别为 1,202、825 和 1,266 秒，合计 **54.9 分钟**。v60 两个 Quicksilver 分组分别运行 26.45 与 24.70 分钟，二者并行。 [账本](GOALS.md) [计算核算](benchmark_results/policy-lab/real-terminal-pairs-v60/research-cost-review.json)

v56–v59 的 20 次同类模型优化合计 **797.77 秒**，加 v60 主批后 **15.0 分钟**。更早也跑过三档合计 535,733 场 Rust 自我对弈终局，以及 98.20M 模型 3,395 次更新。日志覆盖不同工具的批次墙钟、优化时间和部分 Python CPU 秒。Node CPU、运行期间公共负载、归档、分析和接入耗时缺少逐项计量，故无法把整段二十多个小时精确分成设备占比。就可核实的后续主线，Showdown 出样与完整对照的等待明显长于 GPU 更新。 [早期 PPO 曲线](benchmark_results/policy-lab/pikapro-league-capacity-v1.json) [分档与时钟](SCALING_RESEARCH.md)

## 为什么没有出现新冠军

- **模拟选招差的迁移不足。** v59 的 100.83M 模型在独立模拟中相对混合标签提升 1.62 个百分点（95% 区间 +0.37 至 +3.32），同算力整赛影子调整差为 0.00（−8.33 至 +8.33）。v58 的 100.82M 执行实胜 62/72，冻结为 64/72，Ace 三场退化都发生在实际改招。 [v59](benchmark_results/policy-lab/crossed-terminal-live-v59/audit.json) [v58](benchmark_results/policy-lab/distribution-replication-v58/audit.json)
- **评测波动具备对手特异性。** 三轮的公开 Quicksilver 零改招影子与同开局冻结组有 9/56 次胜者不同（16.07%，95% 区间 8.93%–25.00%），其中八次先变的是对手动作。其余四类统计对手为 0/176。公开源码的时间截止允许同一初始随机流完成不同数量的评估分支，历史审计记录的是自然波动，具体哪一段计时导致差异仍待隔离。 [零改招审计](benchmark_results/policy-lab/real-terminal-pairs-v60/source-shadow-drift.json) [公开 Quicksilver 搜索](https://github.com/abubakarsiddik31/quicksilver-hok/blob/main/pokemon/sim/engine.js)
- **胜负监督的有效样本量低。** v60 的 135 个可用菜单仅 12 个终局分差非零，训练端为 2/75。ABRA 32 个配对分差全部为零。高采样量能改善拟合与运算利用率，独立的关键动作标签数量仍由有差异的局面和实际对手决定。 [实战配对](benchmark_results/policy-lab/real-terminal-pairs-v60/audit.json)

## 七个 Goals

| 目标 | 已核实进度 | 剩余验收 |
| --- | --- | --- |
| 1 · 完整比赛胜率 | 冻结版公开 Quicksilver 82.23%。冻结配置为学习增强的组合选秀、阵容价值与开局推演、宽搜索和残局复核。历史独立泛化的 Ace 115/128、Pivot 118/128、Pivot Pressure 112/128、历史 70% 版 80/128。 | 新锁定策略在从未参与选择的池上逐个强对手通过 85% 及区间要求。 |
| 2 · 本地网络与 Mac | 已实训约 12M、30M、50M、100M。上一轮 100.83M FP32 约 384.62 MiB，Windows 单菜单 CPU／CUDA P95 为 40.83／2.37 ms，120 个菜单动作一致。 | M4 Pro CPU／MPS 实机端到端时钟、内存及比赛表现。 |
| 3 · Jev、DeepSeek 与搜索 | 已有等预算实测。Jev 22/24 对 22/24，Flash 21/24 对 22/24，Pro 10/16 对 13/16。公开 Quicksilver＋Jev 测到 201 个有效响应和 59 次改变该对手原选。v60 调用零、花费 USD 0。 | 当前研究进程无配置凭据，增强对手和本方组合仍需独立验证。 |
| 4 · Windows/macOS TUI | Windows 可管理 Testing、Benchmark、日志和 API 用量。Study 页已核对 v60 试跑和全部 432 场主批，180 项测试通过。 | macOS 实机和有席位时的联机流程复验。 |
| 5 · Quicksilver、VGC 与论文 | 公开版搜索架构、时限及公开重建路径已审查。v60 增加真实对局配对与时钟波动诊断。 | 原私有冠军的执行细节未能核实。对公开策略继续建立稳定复现与跨阵容研究。 |
| 6 · 外部对手 | 已接入 ABRA、Champions Lab、EZPE、VGC-Bench BC、RotomAI、Showdown Brain、Jev-Poke 等各自明确的课程适配。v60 保持不同来源，Ace/Pivot 按同谱系记录。 | 继续寻找能授权复现且足够强的独立对手。v60 新发现候选尚无新增课程适配。 |
| 7 · Scaling Research | 两档四组继续接受等预算的实际终局训练和独立留出检验。 | 当前容量收益必须过同算力整赛。增加有效决策标签的优先级高于继续增宽。 |

上表的冻结泛化与接口实际使用分别见原比赛归档与分项报告。Jev、Flash、Pro 本方历史消融的已计量费用分别约为 USD 0.001105、0.003371、0.014821。原流程给 Quicksilver 加 Jev 的已计量费用约 USD 0.012156，四项合计约 USD 0.03145，为响应计量估算。 [历史泛化](../../archive/frozen-82.23/generalization.json) [Jev 与 DeepSeek](POLICY_LAB_RESEARCH.md#jev-与-deepseek) [Windows TUI](TESTING_CONSOLE.md) [外部队列](EXTERNAL_OPPONENTS.md)

## 下一阶段的资源选择

1. 先控制公开 Quicksilver 的零改招回放波动。用少量预登记复跑校准同负荷条件下的基线差。固定计算量的变体仅做机制诊断，公开原版仍作为验收对手。
2. 优先提高每场采集的有效标签比例。按当时可见的比分潜力与候选差分抽取高分歧局面，让不同体系的强对手提供训练池。先核实非零真实配对信号和独立迁移，再给 100M 分配更大训练预算。
3. 给外部强对手接入、Mac 端计时与现有 TUI 留出独立工作量。Jev 和 DeepSeek 的候选实验沿用窄预算、同算力控制与真实动作记账。现有证据不足以支持连续扩大模型或直接开大规模最终盲测。

四份末步权重、批次日志、数据核验与复现文件保存于研究归档。冻结冠军的历史压缩包仍通过 SHA-256 校验。 [v60 复现清单](../../archive/policy-lab-20261127/real-terminal-pairs-v60.manifest.json) [权重清单](../../archive/policy-lab-20261127/real-terminal-pairs-v60-models.manifest.json)
