# Pokémon 公开搜索学习研究

## 冻结版本与长期保存

当前最强已验收候选是第一代阵容网络加公开信息 Showdown 搜索。对离线 Quicksilver 的独立盲测为 421/512（82.23%，95% 配对区间 78.71%–85.55%）。同一候选对 Ace Trainer 本地版为 115/128，对 Pivot 为 118/128。[冻结版报告](LEARNING_RESEARCH.md)

源码和新训练成果位于 `pokemon/research_local/policy-lab` 独立工作树，分支是 `codex/pokemon-policy-lab`。旧版仍可从 [冻结完整归档](../../archive/frozen-82.23/full-tested-archive.zip) 恢复。它包含候选、抽样登记、公开实验对手和当时安装的模拟依赖。完整归档 SHA-256 为 `bd9c24669d9718d608e3775ce6d199b8f763106f0f08ef03a859601b7b51ea8c`。同时保留 GitHub 发布归档、两类逐局证据和冻结记录。

[长期保存清单](../../archive/manifest.json) 验证了 852 个文件的 SHA-256，共 132.8 MiB，覆盖上一轮源码、推理权重、原始可用训练分片和逐局结果。另从完整归档提取了 Quicksilver 的 npm 运行依赖，放入本地长期对手目录。若 Python 环境被清理，可按仓库 [运行依赖](README.md#offline-research-benchmarks) 重建。实验使用 Python 3.12.7、Node.js 24.22.3、PyTorch 2.10.0 CUDA 12.8 与 RTX 4090。

## 从公开搜索学习战斗提案

预训练沿用 23,808 场先前训练对局的 363,125 个局面，按卡池切分出 326,818 个训练局面和 36,307 个留出局面。模型为 4,988,419 参数的六层注意力网络，结合四步历史和动作、局面两个长期价值输出。CUDA 执行 4,074 次优化更新，耗时 58.37 秒，峰值张量分配约 5.04 GiB。按留出目标保留第 1 轮。[预训练记录](checkpoints/policy-lab/value-population-v1/training.json)

在 192 个新池的 2,304 场换座完整资格赛中，新网络直接控制 Battle 时对 Forecast 胜 166/384（43.23%），先前较小网络为 188/384（48.96%）。对 Forecast-replies 分别为 166/384（43.23%）和 170/384（44.27%）。新网络的 Battle 推理 P95 为 11.14–11.20 毫秒，旧网络约 7.05–7.08 毫秒。[预训练资格赛](benchmark_results/policy-lab/pretrain-qualification-dev192/matches.json)

相对旧网，两个对手上的配对差分别为 −5.73 个百分点（95% 区间 −10.42 至 −1.30）及 −1.04 个百分点（−5.99 至 +3.91）。后续实验保留现有搜索裁决。

新版训练用多个公开信息搜索策略与历史局部策略做换座，记录对同一合法菜单中已评估动作的相对分数和真实终局标签。未被搜索评估的动作不进入软目标，执行阶段仅用当前玩家可见视图。把网络产出的合法行动交给原 Showdown 实战搜索，同预算对照单独衡量提名器是否提高胜率。[搜索后的策略学习](https://proceedings.mlr.press/v119/grill20a.html) [VGC-Bench](https://arxiv.org/html/2506.10326v3)

首批 1,024 个新训练池产生 2,048 场完整对局，其中 820 场两侧都采用公开搜索。采集 24,384 个战斗局面，18,139 个带有多个已评分动作，合计 185,860 个动作评分。搜索完成 4,045 次深度确认。9950X 并行采集用时 610.67 秒。4090 在 22,141 个局面继续优化 609 步，耗时 14.04 秒。2,243 个留出局面上，搜索选招 NLL 从 1.9703 降至 1.6810，终局动作价值 NLL 从 0.5728 降至 0.5123，模型推荐动作的搜索后悔值从 0.5024 小幅降至 0.5010。[训练数据记录](benchmark_results/policy-lab/public-search-selfplay-v1/completed.json) [续训练记录](checkpoints/policy-lab/recurrent-search-v1/training.json)

较深的公开搜索教师另用 192 池、384 场完成 4,644 个训练/留出局面，其中 156 场两方均用公开搜索，记录 41,709 项动作评分。采集用时 541.01 秒。冻结主体并训练动作头 528 步、22.23 秒后，较深教师留出集的搜索后悔值从 0.5382 降至 0.5193。两批共 2,432 场新对局，976 场双方公开搜索。指标说明模型适配了教师，整赛结果见下。[较深教师数据](benchmark_results/policy-lab/deep-teacher-selfplay-v1/completed.json) [动作头续训](checkpoints/policy-lab/recurrent-search-refined-v2/training.json)

### 千万参数模型与推理

在同一历史样本上训练 11,778,627 参数、8 层、宽度 352 的 Battle 模型。3,395 次优化更新，CUDA 训练 143.52 秒，端到端 158.68 秒，分配峰值 5.57 GiB。最佳留出轮次为第 1 轮。训练损失继续下降时留出价值 NLL 从 0.5117 升到 0.7629，显示现有目标和样本下出现过拟合。[训练曲线](checkpoints/policy-lab/value-large-v1/training.json)

额外 128 个新资格池上完成 1,536 场整赛。千万参数模型直接控制 Battle 时，对 Forecast 与 Forecast-replies 各胜 88/256（34.38%，95% 配对区间分别 29.69%–39.06% 和 29.30%–39.45%）。499 万模型为 113/256 和 102/256，Joint 对照为 116/256 和 129/256。大模型较 Joint 的配对差为 −10.94 和 −16.02 个百分点。[容量对照](benchmark_results/policy-lab/capacity-qualification-dev128/matches.json)

另在完全相同的公开搜索训练池上续训大模型，和小模型的搜索蒸馏结果进行留出对照。大模型第 2 轮的搜索选招 NLL 为 1.6643，小模型为 1.6810。大模型的终局动作价值 NLL 升至 0.6073，小模型为 0.5123，搜索后悔值分别为 0.5028 和 0.5010。现有数据下，增加容量主要加强了教师动作拟合，终局价值仍有明显泛化损失。[千万参数搜索续训](checkpoints/policy-lab/recurrent-search-large-v1/training.json)

| Batch 1，250 个真实公开局面 | 权重 MiB | Windows 9950X P50 / P95 | Windows RTX 4090 P50 / P95 |
| --- | ---: | ---: | ---: |
| 4,988,419 参数 | 19.06 | 4.51 / 7.06 ms | 2.75 / 4.67 ms |
| 11,778,627 参数 | 44.97 | 8.88 / 12.58 ms | 3.58 / 5.51 ms |

以上测量从已准备好的输入张量到选择动作索引，实战资格赛的千万参数模型完整 Battle 决策 P95 为 18.30–18.49 ms。模型参数以普通 PyTorch 张量保存，用 `weights_only=True` 在 CPU 加载。权重大小适配 48 GB 机器的容量，Mac CPU/MPS 延迟和端到端长局时间预算需要实机复测。[Windows CPU](benchmark_results/policy-lab/windows-cpu-inference.json) [Windows CUDA](benchmark_results/policy-lab/windows-cuda-inference.json) [PyTorch MPS 文档](https://docs.pytorch.org/docs/stable/notes/mps.html)

```sh
python -m pokemon_agent.research_policy.inference_profile --checkpoint checkpoints/policy-lab/value-large-v1 --positions benchmark_results/policy-lab/public-search-selfplay-v1/48712500.npz --device mps
```

### 固定 Battle 搜索预算的循环提名器

循环网络替换原提名器，Draft、Preview、同池同座种子与 Battle 搜索预算保持一致。下面是开发结果，区间为按卡池配对的 95% bootstrap。

| 对手 | 冻结冠军 | 循环战斗提名器 | 配对差与区间 |
| --- | ---: | ---: | ---: |
| Quicksilver 公开离线 | 24/32 | 23/32，56.25%–87.50% | −3.13 pp，−25.00 至 +15.63 |
| Ace Trainer 本地代码 | 29/32 | 28/32，75.00%–96.88% | −3.13 pp，−12.50 至 +6.25 |
| Quicksilver＋Jev | 11/16 | 12/16，50.00%–93.75% | +6.25 pp，−25.00 至 +37.50 |
| 历史冻结 70% 版 | 7/16 | 9/16，37.50%–75.00% | +12.50 pp，0.00 至 +31.25 |

模型参与 675 次提名，356 次最终动作在其提案名单内。两组记录均无非法动作或时钟判负。Ace 本地模式有意关闭模型服务，上游把执行确定性代码动作也计入 fallback。批次保存后，原聚合器因工作树新增三个 TUI 文件触发宽泛源码锁。恢复脚本重验了所有登记输入及权重，确认三个新增模块未被对局代码引用，并按原配对计算结果。该批仍属于开发对照。[离线对照及审计](benchmark_results/policy-lab/scout-offline-dev16/audited-development.json) [增强对手对照及审计](benchmark_results/policy-lab/scout-enhanced-dev8/audited-development.json)

较深教师续训后的提名器在另一组 12 个新卡池上完成 96 场完整比赛，源码锁校验通过。对 Quicksilver 公开离线版为 16/24（66.67%，配对 95% 区间 50.00%–83.33%），同池冻结版也是 16/24，配对差区间 −20.83 至 +25.00 pp。对 Pivot 为 16/24（66.67%，54.17%–79.17%），冻结版 17/24，配对差 −4.17 pp（−20.83 至 +16.67）。比赛用时 1,237.36 秒，零非法动作和时钟判负。较好的教师留出分数仍未转化为整赛增益。[续训提名器整赛](benchmark_results/policy-lab/refined-scout-dev12/matches.json)

### Jev 与 DeepSeek

| 模型与位置 | 对照 | 模型版本 | 实际影响 | 平均调用延迟 | 计量成本估算 |
| --- | ---: | ---: | --- | ---: | ---: |
| Jev，Battle 对手意图重加权 | 22/24 | 22/24 | 24 次有效响应重加权 48 个公开世界 | 0.171 s | USD 0.001105 |
| DeepSeek Flash，两回合择案 | 22/24 | 21/24 | 23 次有效响应，最终改选 1 次 | 0.682 s | USD 0.003371 |
| DeepSeek Pro，Preview 后生成长期目标 | 13/16 | 10/16 | 16 次有效响应，61 次后续复核，最终改选 2 次 | 1.400 s | USD 0.014821 |
| Quicksilver 原流程接入 Jev | — | — | 双方对照合计 201 次有效响应，改变其默认选择 59 次 | 0.108 s | USD 0.012156 |

Jev 与 Flash 的服务等待从相同 Battle 搜索预算扣除。Pro 在 Preview 增加一次受限调用，比较中仍满足同一个回合时钟。Flash 配对差 −4.17 pp（−12.50 至 0.00），Pro −18.75 pp（−37.50 至 −6.25）。目前三种接入均无正向胜率支持。本阶段新整赛日志合计 264 个带计量的调用，已返回用量按时段估算约 USD 0.03145，按全额单价约 USD 0.04965；金额是日志估算。[Jev 与 Flash 对照](benchmark_results/policy-lab/paid-intent-dev12/matches.json) [Pro 对照](benchmark_results/policy-lab/pro-strategy-dev8/matches.json) [TypeSafe 单价](https://docs.typesafe.ai/models) [DeepSeek 单价](https://api-docs.deepseek.com/quick_start/pricing/)

## 验证原则

所有开发区间由新卡池做同先选座和随机种子换座。卡池注册记录和历史指纹在选定前查重。已公开和已封存的盲测仍作为固定证据。全新候选晋升需要在锁定版本后对独立卡池和多个强对手实测。小样本同时保留按卡池的配对重采样和精确区间，前者在极端结果下可能退化。

旧工作树及原仓库的 75,517 个卡池指纹已保存到 `.venv` 之外。新一批 11 个登记中的 1,606 个卡池彼此无交集，也与历史登记无交集。把 `research_local/archive/registry` 传给 `--prior-workspace` 可重用该排除记录。[长期卡池登记](../../archive/registry/benchmark_results/prior-pools.json) [独立性核查](benchmark_results/policy-lab/pool-independence-audit.json)

## 从同局面的多种合法动作学习终局价值

768 个新训练池生成 1,536 场完整前缀对局，VGC-Bench、Forecast-replies 和 Joint 各 512 场。其中 1,505 个局面对三项合法动作分别执行六次同随机数配对续局，共 **27,090 条终局续局**。有 859 个局面的三项动作出现不同的终局胜率，生成用时 161.19 秒。续局引擎独立重种子，采集框架核对分支与原局的真实合法菜单和玩家观测，返回网络的输入不含重种子的调试行。 [终局数据](benchmark_results/policy-lab/terminal-panel-v1/completed.json)

将六次样本平分为两半，两半都分出动作胜负的 1,084 对中，880 对的比较方向一致。较小模型与千万参数模型在同一批 1,284 个分支训练局面上冻结主体并续训动作头。221 个按卡池切开的留出局面中，Brier 分数分别从 0.1369 到 0.1342、从 0.1685 到 0.1398。较小模型执行 77 次更新，耗时 1.03 秒。大模型执行 220 次更新，耗时 3.23 秒。这一阶段的主要计算量在生成终局续局。 [数据诊断](benchmark_results/policy-lab/terminal-data-diagnostics.json) [小网络续训](checkpoints/policy-lab/terminal-value-small-v1/training.json) [大网络续训](checkpoints/policy-lab/terminal-value-large-v1/training.json)

96 个另抽的开发池完成 2,880 场换座整赛。阶段控制只替换 Battle 策略。以下每格 192 局，括号为相对同容量父版本的配对胜率差。

| Battle 策略 | Forecast | Forecast-replies | Tactical |
| --- | ---: | ---: | ---: |
| Joint 对照 | 91 | 97 | 123 |
| 499 万参数父版本 | 89 | 93 | 118 |
| 499 万参数终局续训 | 97（+4.17 pp） | 100（+3.65 pp） | 120（+1.04 pp） |
| 1,178 万参数父版本 | 91 | 91 | 113 |
| 1,178 万参数终局续训 | 75（−8.33 pp） | 67（−12.50 pp） | 89（−12.50 pp） |

较小网络相对父版本的前两组配对 95% 区间分别为 +1.56 至 +7.29 pp、+0.52 至 +6.77 pp。不过相对 Joint 的总体优势很小。大模型的留出误差改善与整赛退步同时出现。小网络 Battle P95 约 6.8 ms，进入保留原搜索的强对手对照。 [资格赛原始结果](benchmark_results/policy-lab/terminal-value-qualification-dev96/matches.json)

### 同预算与 Showdown 结合

保留冻结冠军的 Draft、Preview、动作提案及首轮搜索。在已完成的深度二复核里，用模型预测的相对终局胜率对规则分做有界修正。模型菜单也须覆盖该次复核的所有动作，推理时间从原回合搜索预算扣除。12 个新池上完成 96 场完整对照，模型共推理 350 次，有效修正 220 次深度二评分，其中 31 次改变了该次评分的首选顺序。整批对照用时 506.68 秒，零非法动作和时钟判负。

| 对手 | 冻结冠军 | 终局先验 | 95% 配对胜率差 |
| --- | ---: | ---: | ---: |
| Pivot | 21/24 | 22/24（91.67%，79.17%–100%） | +4.17 pp，0 至 +12.50 pp |
| 历史冻结 70% 版 | 16/24 | 17/24（70.83%，45.83%–91.67%） | +4.17 pp，0 至 +12.50 pp |

两组结果均属探索，所用工作树与 82.23% 原候选归档独立。推理和搜索合计的 Battle P95 为 2.61 秒和 2.29 秒。此阶段新增付费 API 花费为 0 美元。 [同预算完整对局](benchmark_results/policy-lab/terminal-search-dev12/matches.json)

后续已锁定同一终局模型及冻结对照，对离线 Quicksilver 和 Ace Trainer 本地代码启动 32 个新卡池、256 场换座整赛。阶段研究新增的 1,378 个卡池指纹与 77,123 个历史及上轮指纹逐组无交集。 [扩大测试登记](benchmark_results/policy-lab/terminal-search-transfer-dev32/registration.json) [池子核验](benchmark_results/policy-lab/terminal-opponents-pool-audit.json)

### 从真实搜索落子检验相对终局价值

384 个另抽开发池生成 768 场完整比赛和 22,680 条终局续局，耗时 224.24 秒。先用原留出集注册直接改选规则，然后在新池检查。8 个百分点的门槛在原 221 个局面里无触发，在新 756 个局面只触发一次，两项动作的续局均值相同。较高门槛无触发。这个审计比较模型与 Joint 当时的动作，双方的续局采用登记的三种对手策略之一。 [新数据](benchmark_results/policy-lab/terminal-panel-transfer-dev384/completed.json) [锁定规则](benchmark_results/policy-lab/terminal-gate-audit-dev384/registration.json) [审计](benchmark_results/policy-lab/terminal-gate-audit-dev384/audit.json)

将旧、新两批分支数据中的 1,937 个局面用于相对终局价值续训，另留 324 个局面选检查点。499 万参数骨干只开放 375,810 个动作评分参数。RTX 4090 共 160 次更新、3.46 秒训练、474 MiB 峰值分配显存。按局面对动作差做损失，内部配对误差从 0.325 降至 0.306，方向正确率从 58.09% 降至 57.02%。新增权重和优化器单独保存。 [续训指标](checkpoints/policy-lab/terminal-relative-small-v1/training.json)

独立重放冻结冠军此前对 Quicksilver、Pivot 和历史 70% 版的 40 局公开开发轨迹，验证每局的真实结果。在开局、中盘和后盘共 114 个局面，从原冠军落子与最多三项其他合法动作生成 9,000 条续局，耗时 63.88 秒。原记录主要保留失败和少量定期抽取的胜局，因此这批样本用于诊断困难位置。续局通过 Joint 和 Forecast-replies 的固定策略完成，标签用同一批新随机种子做配对。 [重放来源与抽样](benchmark_results/policy-lab/terminal-replay-frozen-dev24b/registration.json) [续局数据](benchmark_results/policy-lab/terminal-replay-frozen-dev24b/completed.json)

在这批较强对手真实对局的留出局面上，配对差 RMSE 从 0.398 降到 0.311。用预先登记的相对分数门槛直接接管时，原模型对实际落子的续局差为 −5.32 pp（95% 配对区间 −8.45 至 −2.22 pp），续训模型为 −0.71 pp（−2.58 至 +0.94 pp）。推断时的改选从 60 次减至 26 次，续局证据仍不支持部署。这个门槛使用二选一的相对概率，和前面的绝对胜率差门槛分别登记。两组收益均是重放续局统计。另起 10 个新池、60 场比赛，按方案保存冻结冠军战斗阶段双方的全部合法落子。 [冻结模型审计](benchmark_results/policy-lab/terminal-replay-relative-audit/audit.json) [强对手全轨迹登记](benchmark_results/policy-lab/strong-trajectories-dev10/registration.json)

本轮没有产生新的 Jev 或 DeepSeek 付费调用。

### 85% 验收的样本精度

以一个换座卡池的平均胜负为单位，用取值在 0 至 1 的独立样本 Chernoff KL 界辅助规划。此保守方法允许两个座位相关。按多个对手同时覆盖调整置信水平时，同一卡池可以复用于不同对手。若实测 90%，达到三个对手同时 95% 区间下界约 85% 的规划量为每个对手 440 个新池、880 场整赛。若实测仅为 88%，对应每个对手约 1,279 个池、2,558 场。样本量按假设的实测胜率计算。验收采用锁定后新抽卡池的完整比赛。 [精度规划](benchmark_results/policy-lab/validation-precision-85.json) [计算实现](pokemon_agent/research_policy/validation_precision.py)

### 千万参数模型的精度对照

用同一个 11,778,627 参数循环模型和 225 个不同公开局面，在 Ryzen 9950X CPU 做批量 1 前向与排序。与 FP32 对比，两种低精度在这批局面没有改选，也没有选中非法动作。只测前向和排序，含同期运行的开发赛负载。

| 精度 | 模型参数占用 | P95 | 与 FP32 不同的首选 |
| --- | ---: | ---: | ---: |
| FP32 | 44.93 MiB | 13.22 ms | 0/225 |
| FP16 | 22.47 MiB | 48.37 ms | 0/225 |
| BF16 | 22.47 MiB | 7.62 ms | 0/225 |

原检查点仍约 44.97 MiB，加载后在运行时转换精度。Windows BF16 的收益需要在 Apple Silicon 另测。复测程序已经支持相同权重、动作排序比对和 MPS 设备。 [FP32 记录](benchmark_results/policy-lab/windows-large-parity-float32.json) [FP16 记录](benchmark_results/policy-lab/windows-large-parity-float16.json) [BF16 记录](benchmark_results/policy-lab/windows-large-parity-bfloat16.json)

```sh
python -B -m pokemon_agent.research_policy.inference_profile --checkpoint checkpoints/policy-lab/recurrent-search-large-v1 --positions benchmark_results/policy-lab/public-search-selfplay-v1/48712500.npz --device mps --dtype float32 --compare-fp32 --steps 225
```

### 采集真实强对手轨迹与多策略终局标签

首批 60 场全轨迹采集因独立工作树缺少历史 70% 版的 Node 桥退出。核对长期保存副本的六个桥接文件后，沿用原登记卡池，补锁桥接文件，再让每组换座结果独立写盘。任何单组失败会立即记录，已通过两座和三阶段核查的组可用于同配置续跑。恢复组与原采集共享卡池编号。 [恢复代码](pokemon_agent/research_policy/trajectory_batches.py) [补全运行锁](benchmark_results/policy-lab/strong-trajectories-dev10-resumed/execution.json)

另登记 576 个开发训练池，从 Joint、Forecast-replies 与 RotomAI AWR 的完整对局采集开局、中盘和残局。候选动作共享同组随机数，分别在 Joint 与 Forecast-replies 完成余下对局。每局保留原落子和不同战术类别的两项合法备选，并核对续局恢复时的观察和动作集合。全量数据用来训练相对动作分。两种续局策略对同一个动作差给出相反方向时，目标分差收缩到零。小规模 CUDA 检查已覆盖 1,178 万参数骨干的全参数反向传播。 [训练数据登记](benchmark_results/policy-lab/population-panel-train576/pools.json) [学习实现](pokemon_agent/research_policy/population_fit.py)

恢复采集最早三个完整池的 18 局均能复现原胜者，并从 50 个开局、中盘和残局局面生成 784 条配对续局。每局有真实 Draft、Preview 和双方合法动作，登记了原始对局批次的哈希。 [恢复后的回放校验](benchmark_results/policy-lab/strong-trajectory-replay-smoke.json)

恢复后的全批共完成 60 局，保留双方 1,079 次合法战斗动作，逐组核对同一卡池、先选席位、种子、三阶段动作完整和时钟。CPU 采集用时 1,381.10 秒。与大模型训练数据按池隔离，现用于实际搜索选择上的续局诊断。 [完整轨迹](benchmark_results/policy-lab/strong-trajectories-dev10-resumed/matches.json) [模型诊断登记](benchmark_results/policy-lab/population-replay-held-audit/registration.json)

全量训练集已完成 **1,152 场完整比赛、3,044 个标注局面和 73,056 条续局**，生成耗时 671.94 秒。其中开、中、后盘分别为 1,152、1,152、740 个局面。每种续局策略用四个随机种子，候选动作在同一策略内共享随机种子；两种策略之间使用不同种子。按卡池分开 2,568 个训练局面和 476 个开发留出局面。RTX 4090 连续更新两个模型的全部参数。

| 参数量 | 更新步数 | CUDA 训练墙钟时间 | 续训前后相对终局价值 RMSE | 留出局面直接改选的配对续局胜率差 |
| --- | ---: | ---: | ---: | ---: |
| 11,778,627 | 273 | 9.26 秒 | 0.296 → 0.251 | +0.41 pp（95% 区间 −0.74 至 +1.64） |
| 4,988,419 | 189 | 5.99 秒 | 0.304 → 0.255 | −0.31 pp（−0.81 至 +0.03） |

区间来自开发训练池的按池留出，供选择两种模型进入整赛的顺序。大模型挖掘动作差的误差有所降低，端到端胜率仍待实测。 [数据结果](benchmark_results/policy-lab/population-panel-train576/completed.json) [大模型](checkpoints/policy-lab/population-fit-large-v1/training.json) [小模型](checkpoints/policy-lab/population-fit-small-v1/training.json)

### 冻结冠军和旧终局先验的同预算整赛

32 个新开发池上，两个版本各对两个对手跑完 64 场，合计 **256 场完整比赛**。最终输入锁校验通过，耗时 2,886.16 秒，无非法动作或时钟事件。

| 对手 | 冻结冠军 | 旧终局先验 | 换座配对差及 95% 区间 |
| --- | ---: | ---: | ---: |
| Quicksilver 公开离线 | 50/64（78.13%） | 52/64（81.25%） | +3.13 pp（−6.25 至 +10.94） |
| Ace Trainer 本地 | 57/64（89.06%） | 56/64（87.50%） | −1.56 pp（−6.25 至 +3.13） |

模型共在 940 个决策推理，含编码平均 16.82 ms。1,379 次已完成的深度二评分里有 581 次因实际动作超出模型短名单跳过调整。有效修正 585 次，其中 74 次改变了单次复核排名。新实现用原模型特征对实际合法入围动作评分。快照在一次 78 项合法动作的实战视图上对全部动作成功评分，旧 32 项中任何同一动作的预测值变化小于 1e-6。编码和推理共用搜索原有时钟。用 12 个新池开始和冻结版分别对 Quicksilver、历史 70% 版及训练外 EZPE 的 144 场开发对照。 [旧先验整赛](benchmark_results/policy-lab/terminal-search-transfer-dev32/matches.json) [新实现](pokemon_agent/research_policy/legal_values.py) [新整赛登记](benchmark_results/policy-lab/legal-value-strong-dev12/registration.json)

### 新大模型对强策略真实轨迹的留出复核

在 10 个独立开发池上，原 60 局的胜者及 1,079 次两座动作全部复现。对 160 个有可比候选的局面生成 12,680 条续局，耗时 67.16 秒。旧菜单缺少实际选中动作的 35 个决策没有进入本次重放统计。按事先登记的 0.08 相对动作分门槛，直接交给大模型改选相对冻结实际落子的配对续局差为 **−4.07 pp**（95% 区间 −6.84 至 −1.32），父模型为 −4.86 pp（−8.39 至 −1.42）。预测配对差 RMSE 从 0.430 降至 0.365。中盘和额外引入 Protect 的诊断分组仍见损失，样本只用于定位问题。直接改选方案结束资格评估。有界修正与正式引擎的协作仍由正在运行的换座整赛测量。 [数据完成记录](benchmark_results/policy-lab/population-replay-held-dev10/completed.json) [独立轨迹审计](benchmark_results/policy-lab/population-replay-held-audit/audit.json)

同一开发重放随后用于诊断等宽候选复核。在 157 个至少有两个可比备选的局面，两组均保留原落子并只复核一个备选，反复互换两组随机种子的选择和计分角色。0.08 相对价值门槛让模型提名变化 17 次，复核后改变落子 7 个局面。对战术提名基线的终局配对差为 **−0.42 pp（95% 区间 −1.60 至 +0.65）**。此项诊断沿用已经访问过的开发轨迹，暂不扩大为整赛候选。 [复核诊断](benchmark_results/policy-lab/review-allocation-replay-dev10.json) [实现](pokemon_agent/research_policy/review_allocation_audit.py)

历史 70% 版在强对手全轨迹的 20 场开发赛中，与其他两位对手相比更常让冻结冠军先损失成员。冻结方先损失成员的 8 场只胜 2 场，先让对手损失成员的 11 场赢了 9 场。数据支持继续检查选秀和首发形成的开局差异，阶段贡献需由整赛对照区分。已实现冻结冠军的阶段消融。只替换 Draft 采用历史 champion 选卡，或让 Preview 提交原始阵容并保留相同的公开对手预测。Battle 方案和测试框架使用同一冻结配置。 [开发轨迹](benchmark_results/policy-lab/strong-trajectories-dev10-resumed/matches.json) [阶段消融实现](pokemon_agent/research_policy/setup_ablation.py)

### 覆盖实际入围动作的同预算对照

12 个新开发池共 144 场完整换座比赛，耗时 1,470.98 秒。大模型在 543 个决策完成编码，评估全部 782 轮实际入围名单，其中 311 轮含旧短名单外的候选。模型参与 711 次评分修正，改变 108 次复核内的排序首位。每个相关决策中编码与推理合计平均 21.40 ms。双方零非法动作和时钟事件，本批 API 花费为零。 [完整结果和时钟](benchmark_results/policy-lab/legal-value-strong-dev12/matches.json)

| 对手 | 冻结版 | 终局模型加入搜索 | 模型增益，95% 配对区间 |
| --- | --- | --- | --- |
| Quicksilver 公开离线版 | 18/24（75.00%） | 17/24（70.83%，54.17%–87.50%） | −4.17 pp（−25.00 至 +16.67） |
| 历史冻结 70% 版 | 15/24（62.50%） | 13/24（54.17%，37.50%–70.83%） | −8.33 pp（−20.83 至 0.00） |
| EZPE 评分课程版 | 24/24 | 24/24 | 0.00 pp，12 对中两组均全胜。按卡池的保守精确区间 73.54%–100% |

该模型方案结束资格评估。保留 82.23% 冻结冠军，转测 Draft 和 Preview 在历史强版及 Ace Trainer 对局中的整赛贡献。首批预定 96 场使用 8 个未用于先前实验的卡池。 [阶段消融登记](benchmark_results/policy-lab/setup-ablation-dev8/registration.json)

### 完整 Draft／Preview 消融

96 场完整换座比赛耗时 661.58 秒。三组共享同一批 8 个未用开发池。旧 Draft 组回到原本的 champion 选卡器。旧 Preview 组保留公开对手预测和 Battle 交接，停用两部分阵容仿真复核。整批均无非法动作、代选或时钟判负。 [完整测量](benchmark_results/policy-lab/setup-ablation-dev8/matches.json)

| 对手 | 冻结对照 | 旧 Draft | 旧 Preview |
| --- | --- | --- | --- |
| 历史冻结 70% 版 | 11/16（68.75%，95% 配对区间 43.75%–93.75%） | 10/16，配对差 −6.25 pp（−43.75 至 +37.50） | 8/16，配对差 −18.75 pp（−43.75 至 +6.25） |
| Ace Trainer 本地代码 | 14/16（87.50%，68.75%–100%） | 14/16，配对差 0.00 pp（−18.75 至 +18.75） | 13/16，配对差 −6.25 pp（−25.00 至 +12.50） |

另用固定开发阵容做诊断。Quicksilver、Ace 与历史 70% 版的 60 个整赛阵容，分别根据实录首发与三种对照算法选带四和首发。各合法选择共享新的连续战斗种子，对手带入组合使用实录或另一种公开战术提案。生成 1,956 条实际 Showdown 续局，其中包括 ABRA 作为不同来源的战斗策略。实录冻结阵容相比原始阵容选择领先 **6.94 pp**（95% 池级配对区间 +1.53 至 +14.44），相比 Tactical 领先 8.19 pp（+2.22 至 +15.97）。若直接用当前 PreviewOutcome 选首发，配对差为 −4.44 pp（−10.00 至 +0.56）。该诊断固定了 Draft，相关续局胜率只用于定位有效的阶段。 [配对续局和来源锁](benchmark_results/policy-lab/preview-transfer-audit-dev10/audit.json)

保留冻结 Draft 和 Preview 搜索。阵容训练已注册 192 个新池，使用四种 Draft 对手及 Bundle 选卡覆盖，生成独立种子的联合阵容标签。续局策略覆盖现有 Forecast、Joint 和 ABRA。先测留出候选排序，强度仍以完整换座比赛为准。 [阵容训练登记](benchmark_results/policy-lab/abra-opening-train192/pools.json)

逐局核查预览消融的实际条件。对历史 70% 版的 16 场，双方 Draft 与对手 Preview 在两组都一致。对 Ace 的 16 场有 15 场一致。余下一场用相同 Draft 配置和时限得到了不同阵容。只看条件相同的 Ace 局，按池汇总的消融差为 0.00 pp（−18.75 至 +18.75），全组仍保留在上表。 [条件一致性核查](benchmark_results/policy-lab/setup-ablation-dev8/phase-actual-equivalence.json)

### 多战术阵容模型

新训练集完成 192 个池、2,304 个敌我阵容组合、6,912 条终局战斗标签。标签构建用时 228.93 秒，含对四类 Draft 的等量分配。阵容模型保留 538,113 参数的预训练架构，在 RTX 4090 做了 28 次全参数更新，用时 0.26 秒。使用 167 个训练池和 25 个内部验证池，保留第 1 轮权重。验证 NLL 从 0.6800 降到 0.6680，直接选择改变 3 个池，续局配对差为 −0.89 pp（95% 区间 −3.56 至 +1.78）。 [训练曲线](checkpoints/policy-lab/abra-preview-population-v1/training.json) [按续局策略分组的验证](benchmark_results/policy-lab/abra-preview-internal-v1.json)

96 场新开发整赛已完成，只更换 Preview 的 7 个学习提案所用权重。两组共享卡池、换座顺序、实际战斗种子及同一冻结 Draft、对手首发预测、Showdown 筛选复核、时钟与 Battle 决策。EZPE 课程版未用于新模型数据生成。 [同预算整赛登记](benchmark_results/policy-lab/preview-shortlist-dev8/registration.json)

| 对手 | 冻结 | 新阵容提名 | 配对胜率差（95% 卡池自助区间） |
| --- | ---: | ---: | ---: |
| 公开离线 Quicksilver | 15/16 | 14/16 | −6.25 pp（−18.75 至 0.00） |
| 历史 70% 版 | 7/16 | 8/16 | +6.25 pp（−12.50 至 +25.00） |
| EZPE 课程版 | 16/16 | 16/16 | 0.00 pp（0.00 至 0.00） |
| 三对手合计 | 38/48 | 38/48 | 0.00 pp（−8.33 至 +8.33） |

新权重改变了 48 个配对场次中的 16 个己方阵容。47 场的双方 Draft 实际阵容完全一致。历史 70% 版多赢的一场是唯一 Draft 结果不同的场次，另外 15 场两组净胜场差为零。EZPE 的全胜样本也不足以提供该对手上可识别的收益。96 场均无非法动作，耗时 1,127.05 秒，Python worker 合计占用 432.31 秒，不含外部 Node 进程的 CPU 用量。保留冻结配置。 [整赛明细](benchmark_results/policy-lab/preview-shortlist-dev8/matches.json) [逐局一致性](benchmark_results/policy-lab/preview-shortlist-dev8/phase-equivalence.json)

### 公开假设下的对手回复覆盖

重放三种强对手的 60 场开发比赛，原胜者、阵容与动作全部复现。前五回合 289 个双方同时选招的局面中，282 个能把对手实录联合动作映射到公开假设的合法菜单。诊断使用普通 Battle 后验。现有首轮筛选依次覆盖 Ace 91/93、历史 70% 版 62/97、公开 Quicksilver 30/92，跨世界复核分别为 93/93、77/97、46/92。最大的漏选发生在回复提名阶段，远多于无法映射的局面。 [回复覆盖诊断](benchmark_results/policy-lab/response-coverage-dev10/coverage.json)

以固定宽度插入另一项回复的实录覆盖增量很小。等宽首轮筛选的冻结、常规预测、本地大模型、ABRA 分别覆盖 183、181、184、180 个局面，复核覆盖 216、217、217、215。ABRA 在 470 个公开假设均成功生成合法提名。本地模型使用 11,778,627 参数的循环检查点，模拟对手输入无对手私有数据，历史仅使用公开揭示。 [两种模型的实际诊断](benchmark_results/policy-lab/response-model-coverage-dev10/coverage.json)

将研究重点转到被现有菜单遗漏的反击。先通过战术模型提出能惩罚至少一项己方可能选择的联合回复，再用独立 Showdown 分支验证并替换一个原槽位。470 个可用公开假设提出 93 项回复。43 项通过第一组种子验证，其中 31 项在第二组种子下仍使至少一项己方选择的局面评分比现有最差回复低 0.10 以上。以池为单位的风险增加为 +0.696 评分单位（95% 区间 +0.391 至 +1.055），属于条件诊断。冻结 Draft、Preview 与原 Battle 时钟下，已另抽 8 个新开发池对历史 70% 版、Quicksilver 和 ABRA 跑 96 场换座整赛。 [两组抽样的报告](benchmark_results/policy-lab/response-exact-guard-dev10/coverage.json) [整赛登记](benchmark_results/policy-lab/reply-guard-dev8/registration.json)

96 场均已结束，无非法动作或时钟事件。候选在 540 次筛选中提出 85 项回复，实际插入 38 项。筛选本身平均约 2.71 ms，验证模拟累计耗时 7.32 秒。下表使用原时钟和冻结开局配置。 [完整逐局结果](benchmark_results/policy-lab/reply-guard-dev8/matches.json)

| 对手 | 冻结 | 反击筛选 | 配对差及 95% 卡池自助区间 |
| --- | ---: | ---: | ---: |
| 历史 70% 版 | 7/16 | 9/16 | +12.50 pp（0.00 至 +31.25） |
| 公开 Quicksilver | 13/16 | 14/16 | +6.25 pp（0.00 至 +18.75） |
| ABRA 课程版 | 14/16 | 15/16 | +6.25 pp（0.00 至 +18.75） |
| 合计 | 34/48 | 38/48 | +8.33 pp（+2.08 至 +16.67） |

两组的 48 项换座配对 Draft 均一致，Preview 实际选出的阵容有 10 项不同。净增的 4 场全部出现在阵容不同的配对中，另 38 项阵容完全一致的配对按对手净胜场都持平。当前证据不支持把 +8.33 pp 归因于 Battle 改动。新消融先在独立卡池各座真实执行一次 Draft 和 Preview，随后两组均用同一合法开局、同一战斗种子和相同 Battle 时钟。该消融检查 Battle 贡献，候选若通过仍需独立完整盲测。 [开局一致性核查](benchmark_results/policy-lab/reply-guard-dev8/same-setup-and-python-cost.json) [新消融登记](benchmark_results/policy-lab/reply-guard-fixed-setup-smoke/registration.json)

46 个存在多个合法动作的强制替换局面也完成了复核。原有位置启发式改选 9 次，生成 288 条配对终局续局。相对实际冻结落子，终局配对差为 −2.64 pp（95% 区间 −7.79 至 +0.47）。该规则维持停用。 [强制替换诊断](benchmark_results/policy-lab/forced-replacement-audit-dev10/audit.json)

### 同时行动的混合策略

参考 PokaiTrainer 在公开信念状态上处理同时行动的方法。课程原型重用自身已有的 Showdown 局面价值矩阵，各公开假设独立计入对手最差回复，再按假设权重整合。混合策略计算使用名义评分和保底评分，并限制预计平均评分损失。已有的模拟分支、候选宽度和时限均可复用。开发诊断交叉使用两组独立模拟种子，51 个触发决策的保底分提高 +0.153（95% 池级区间 +0.068 至 +0.245），平均分变化 −0.036（−0.066 至 −0.004）。这反映策略取舍，实际比赛贡献待验证。 [论文 v2](https://arxiv.org/html/2608.29197v2) [交叉抽样报告](benchmark_results/policy-lab/belief-matrix-audit-dev10/coverage.json)

同时行动原型以 35% 的权重考虑最差回复，单次求解至少需要 +0.12 保底分收益，允许的预测平均分损失上限为 0.035。另抽 6 个独立开发池，在原时间预算下对历史 70% 版、Ace Trainer、公开 Quicksilver 与 ABRA 测 96 场完整换座比赛。该试验与确认反击的整赛分开运行。 [冻结条件](benchmark_results/policy-lab/belief-matrix-dev6/registration.json)

96 场完整开发对局结束，两组均为 39/48。按对手，历史 70% 版均为 9/12，Ace 均为 10/12，候选对 Quicksilver 从 8/12 到 9/12（配对差 95% 区间 −16.67 至 +33.33 pp），对 ABRA 从 12/12 降到 11/12（−25.00 至 0.00 pp）。实际有 83 次混合，44 次改选；324 次候选计算累计约 444 ms，无非法动作或时钟事件。41 场开局一致的配对净胜场也持平。候选保留为研究资料。 [胜率及计时](benchmark_results/policy-lab/belief-matrix-dev6/matches.json)

反击筛选的共享开局脚手架通过独立一池、三个对手、两席共 12 场完整模拟。双方合法 Draft 和 Preview、战斗种子及席位逐一相等，两组均胜 5/6，无非法动作或时钟事件。用同一锁在 6 个新池上开始 72 场条件消融。 [脚手架实跑](benchmark_results/policy-lab/reply-guard-fixed-setup-smoke/matches.json) [新卡池与版本锁](benchmark_results/policy-lab/reply-guard-fixed-setup-dev6/registration.json)

72 场条件消融已结束。36 项跨组配对的实际 Draft、Preview、种子及席位全部相同。冻结与候选分别胜 30/36 和 31/36。公开 Quicksilver 10/12 → 11/12，历史 70% 版两组均 9/12，ABRA 两组均 11/12。合计配对差 +2.78 pp（95% 卡池自助区间 0.00 至 +8.33）。反击筛选实际插入 41 次，与同开局对照只相差一场。保留冻结冠军。 [72 场结果](benchmark_results/policy-lab/reply-guard-fixed-setup-dev6/matches.json) [开局相等检查](benchmark_results/policy-lab/reply-guard-fixed-setup-dev6/matched-setup-diagnostics.json)

### 强对手新开发赛与神经网络续局复核

冻结冠军对四位对手完成 64 场新池完整换座开发赛。下表给出按卡池计算的保守精确 95% 区间，避免全胜小样本出现 100%–100% 的自助区间。八个池与旧续局来源及长期历史登记无重合。 [整赛报告](benchmark_results/policy-lab/scaling-strong-trajectory-dev8/matches.json) [卡池核查](benchmark_results/policy-lab/search-continuation-independent-dev8/pool-audit.json)

| 对手 | 冻结冠军 | 卡池级保守精确 95% 区间 |
| --- | ---: | ---: |
| 历史 70% 版 | 10/16（62.50%） | 3.19%–100% |
| 公开 Quicksilver | 10/16（62.50%） | 8.52%–99.68% |
| Ace Trainer 本地代码 | 16/16（100%） | 63.06%–100% |
| Pivot-cycle | 15/16（93.75%） | 47.35%–100% |

再用这些对局对照同一动作在 Joint 和公开搜索续局下的终局结果。50M 直接提名在两个批次均下降。每方只增加一个候选、使用独立模拟种子筛选后，50M 续训提名相对 Joint 备选的续局增益为 +0.44 和 +1.67 pp，区间均跨零。此批冻结对照没有启用候选或付费模型。 [模型提名及实验细节](SCALING_RESEARCH.md#检验续局策略影响)

另用同一批 64 场对局复核对手回复覆盖。312 个前五回合局面中，302 个实录动作可映射到公开假设。原菜单首轮覆盖 211 个，复核覆盖 243 个。相同宽度下，小型循环网络提名覆盖 210／242 个，约 1,178 万参数版覆盖 211／243 个，ABRA 覆盖 208／241 个。两个模型各在 520 个公开假设上实际推理，含反击检查的批处理用时 15.91 秒，较大模型批处理用时 10.74 秒。 [等宽复核](benchmark_results/policy-lab/response-coverage-large-independent-dev8/cross-check.json)

对公开 Quicksilver，73 个可映射动作中有 38 个未被原复核菜单覆盖，其中 37 个也不在任何现有回复专家的分布内。现有专家的权重或菜单重排对这 37 个动作无效。反击筛选在新批次提出 134 项，54 项通过第一组种子初筛，其中 45 项在另一组种子仍增加风险评分。后续候选应扩大跨对手的联合回复覆盖，并同时检验预测、风险和完整比赛胜率。 [回复逐局结果](benchmark_results/policy-lab/response-coverage-independent-dev8/coverage.json)

随后通过五种示范策略采集 43,200 场完整换座训练或留出对局，并训练全合法菜单模型。更多数据提高动作覆盖，但候选模型在两批公开强手回放的同宽筛选中均缺乏净收益。第二批冻结冠军在八个另抽开发池对公开 Quicksilver、历史 70% 版和 Pivot-pressure 分别胜 14/16、10/16、13/16。保守卡池级精确 95% 区间分别为 34.91%–100%、3.19%–100%、24.49%–100%。此批解析式反击在相同前筛宽度的独立随机数对照中确认 26 项高风险回复，复核实录覆盖从 179/232 到 183/232。已另登记 24 个开发池，在相同 Draft、Preview 和战斗时钟下对三种对手放大复核。 [Scaling 数据与模型](SCALING_RESEARCH.md#从实录联合回复学习全合法菜单) [48 场整赛](benchmark_results/policy-lab/joint-reply-strength-trajectories-dev8/matches.json) [288 场开局控制研究](benchmark_results/policy-lab/reply-guard-fixed-setup-dev24/registration.json)

放大后的 **288 场**对照已结束，144 项跨组配对的 Draft、Preview、席位和战斗种子全部相等，比赛无时钟失败。解析式反击实际进入回复菜单 125 次，合计由冻结的 113/144 变为 112/144，配对差 −0.69 pp（95% 卡池区间 −4.17 至 +2.78）。总墙钟 2,076.90 秒。候选端 Battle P95 随对手增加 76–547 ms。保留冻结策略。 [逐局结果](benchmark_results/policy-lab/reply-guard-fixed-setup-dev24/matches.json) [一致性和配对统计](benchmark_results/policy-lab/reply-guard-fixed-setup-dev24/matched-setup-diagnostics.json)

| 对手 | 冻结 | 解析式反击 | 卡池配对差 95% 区间 |
| --- | ---: | ---: | ---: |
| 公开 Quicksilver | 40/48 | 40/48 | −12.50 至 +10.42 pp |
| 历史 70% 版 | 26/48 | 26/48 | 0.00 至 0.00 pp |
| ABRA DODUO | 47/48 | 46/48 | −6.25 至 0.00 pp |

短期风险到终局风险的配对复核，以及独立模拟终局概率监督，都没有显示当前模型可以代替真实整赛验证。留出的 228 项 VGC-Bench 局面上，较小与较大骨干的终局头都弱于解析式反击。下一项优先比较对手阵容与出招后的胜负贡献，保留固定的 Draft、Preview 和 Battle 配对边界。 [终局风险训练记录](SCALING_RESEARCH.md#同时行动的终局风险模型)

### 独立 Jev 对手的决策消融

接入 Jev-Poke 的原生 L2 决策。先用 6 个新池在离线状态核对 Draft、Preview、Battle 的合法性和换座，课内适配对 Joint 与 Tactical 分别赢 3/12 和 2/12。另用 3 个新池对 Joint 完成 12 场，Jev 组 4/6，离线规则组 3/6，按池配对差 +16.67 pp（95% 自助区间 −50.00 至 +50.00）。所有比赛完整且无非法动作或时钟事件。Jev 的 45 次调用全部响应，6 次 Preview 和 35 次 Battle 决策采用模型输出，6 次 Battle 使用课程回退。API 累计 8.14 秒，战斗决策 P95 为 213 ms，按计量器的公开价目估算 0.03452 美元。结果用于校准独立对手。 [离线校准](benchmark_results/policy-lab/jev-poke-local-dev6-r2/matches.json) [Jev 逐局和计量](benchmark_results/policy-lab/jev-poke-typesafe-dev3/matches.json)

另用两个新池让同一 Jev-Poke 适配挑战冻结冠军，冠军 4/4。按卡池计算的保守精确 95% 区间为 15.81%–100%，样本只够确认接入。31 次 API 尝试有 30 次响应，累计 5.96 秒，已知用量按价目估算 0.02341 美元。模型实际决定 4 次阵容和 25 次 Battle 行动。显示的 76 次请求和 0.05793 美元合计覆盖这两批开发实验，本阶段 DeepSeek 无新增调用。 [冠军对照与用量](benchmark_results/policy-lab/jev-poke-champion-dev2/matches.json)

从留有双边全轨迹的同一池重放两场冠军对照，两场原胜者均复现。在完全相同的可见决策点，使用修正后的离线适配复核，2 个阵容和 20 个战斗动作中的 11 个与当时实录不同。实验核对的是策略实际差异，整赛增益仍以换座对照为准。 [同局面的无 API 对照](benchmark_results/policy-lab/jev-poke-champion-dev2/same-position-offline-action-audit.json)
## 最新对照 · Preview 与 Battle 交叉替换

在 18 个未用开发卡池上完成 144 场 Showdown。每个换座场次先实际执行一遍当前冻结冠军与历史 70% 对照的 Draft。四组重放同样的双方六人名单、选卡次序和战斗种子。先分别产生正常与对调后的合法阵容，再将两档 Battle 策略独立对调。每个 Battle 策略仅收到它实际操纵的一侧阵容、该侧的公开对手预测以及普通可见战斗请求。没有 API 调用、非法动作、时钟代选或判负。墙钟 817.35 秒，Python worker 合计 279.00 CPU 秒，未计 Node worker CPU。 [实验实现](pokemon_agent/research_policy/phase_crossover.py) [输入登记](benchmark_results/policy-lab/phase-crossover-dev18/registration.json) [逐池结果](benchmark_results/policy-lab/phase-crossover-dev18/)

| Preview 分配 | Battle 分配 | 原冠军 Draft 座位胜率，95% 配对区间 |
| --- | --- | --- |
| 原分配 | 原分配 | 22/36（61.11%，47.22%–75.00%） |
| 两边对调 | 原分配 | 17/36（47.22%，30.56%–63.89%） |
| 原分配 | 两边对调 | 14/36（38.89%，25.00%–52.78%） |
| 两边对调 | 两边对调 | 16/36（44.44%，30.56%–58.33%） |

跨两种分配平均后，Preview 差 **+4.17 pp**（95% 卡池区间 −11.11 至 +20.83），Battle 差 **+12.50 pp**（−1.39 至 +26.39）。交互项为 **+19.44 pp**（0.00 至 +38.89）。四格对照说明单换阵容的效果取决于谁执行 Battle，估计仍宽。72 次阵容中 51 次改变了所带成员或两位首发的成员。四格共用实际 Draft，因此不估计选卡的独立效果。冻结冠军保留。 [胜率、效应与时钟](benchmark_results/policy-lab/phase-crossover-dev18/report.json)

## 可见招式网络的同宽战斗提名

12 个新开发池完成 144 场换座 Showdown。保持原 Draft、Preview、候选宽度和战斗时限。候选在可选行动较多且余量充足时，用 12.41M 可见招式模型的一个提名替换原菜单末位，仍由原搜索决定是否落子。 [登记](benchmark_results/policy-lab/pikapro-frozen-proposer-dev12/registration.json) [逐局结果](benchmark_results/policy-lab/pikapro-frozen-proposer-dev12/matches.json)

| 对手 | 冻结 | 网络提名 | 95% 卡池配对增量 |
| --- | ---: | ---: | ---: |
| 历史 70% 版 | 17/24 | 17/24（70.83%） | 0 pp |
| 公开 Quicksilver | 19/24 | 21/24（87.50%） | +8.33 pp（0.00 至 +20.83） |
| Pivot-pressure | 21/24 | 21/24（87.50%） | 0 pp |
| 合计 | 57/72 | 59/72（81.94%） | +2.78 pp（0.00 至 +6.94） |

双方六人名单、座位和战斗种子逐项相同，17/72 项两组实际阵容不同。55 项实际阵容也一致的赛场里，净增的两胜均来自公开 Quicksilver。模型给出 502 个可投影提名，460 个插入搜索菜单，18 个原样被选中。提名累计约 2.06 秒，完整批次墙钟 1,590.44 秒，Python worker 计 551.63 CPU 秒。继续用同开局消融确认增量，并保留冻结冠军。 [开局、时钟与动作核查](benchmark_results/policy-lab/pikapro-frozen-proposer-dev12/matched-setup-verification.json)

模型直接落子的联赛续训另有 1,024 场实测。对 Forecast-replies 的胜率从 9.77% 到 19.14%，训练与测量使用各自登记的卡池。这条路线仍需验证与冻结搜索的组合增益。上述实验无 Jev 或 DeepSeek 请求，本研究环境的相应凭据变量未配置。 [训练和成本](SCALING_RESEARCH.md#固定对手联赛的-ppo-续训)

#### 固定开局后复核 192 场

同宽复核使用 16 个新开发池。每个对手、卡池、座位先执行一次真实 Draft 与 Preview，再为另组重放合法开局。96 个跨组对局的双方六人队、带出与首发、座位和战斗种子完全一致。冻结组与可见招式单槽提名组均胜 **77/96**，总配对差 **0.00 pp**（95% 卡池自助区间 **−6.25 至 +6.25**）。两组分别对历史 70% 版 **22/32**、对 Quicksilver **24/32**、对 Pivot-pressure **31/32**。Quicksilver 的配对差为 **0.00 pp**（**−18.75 至 +18.75**），先前 19/24 到 21/24 的增量未在本批重现。 [逐局结果](benchmark_results/policy-lab/pikapro-typed-fixed-dev16-v2/matches.json)

网络给出 678 个合法可投影动作，635 个进入候选队列，28 个成为行动。提名累计 3.05 秒，全批墙钟 2,015.75 秒，Python worker 436.69 CPU 秒。零非法动作、时钟代选或判负，API 花费 USD 0。稳定胜率仍以冻结版为准。 [开局、时钟和动作审核](benchmark_results/policy-lab/pikapro-typed-fixed-dev16-v2/matched-setup-audit.json)

相同架构的监督起点与联赛权重完成 **144 场同开局开发对照**。12 个新池对两个对手交换席位，两个提名策略重放冻结组的 Draft、Preview 和战斗种子。两种模型都只替换原搜索菜单的最后一项，行动时钟保持一致。 [对照锁](benchmark_results/policy-lab/pikapro-league-search-dev12/registration.json) [逐局结果](benchmark_results/policy-lab/pikapro-league-search-dev12/matches.json)

| 对手 | 冻结 | 监督提名 | 联赛提名 | 联赛减冻结（95% 配对区间） |
| --- | ---: | ---: | ---: | --- |
| 公开 Quicksilver | 19/24 | 17/24 | 20/24 | +4.17 pp（−12.50 至 +20.83） |
| 历史 70% 版 | 20/24 | 20/24 | 20/24 | 0.00 pp（0.00 至 0.00） |

联赛候选相对监督候选在 Quicksilver 上多胜三场，配对差 +12.50 pp（95% 卡池区间 −8.33 至 +33.33）。合计相对冻结多胜一场，差值 +2.08 pp（−6.25 至 +10.42）。联赛版 352 个提名入围，10 个真正落子。368 个投影平均耗时约 4.20 ms。完整批次墙钟 2,965.13 秒。Python worker 共 254.31 CPU 秒，Node CPU 未计。两组配对核验无开局差异、时钟或非法事件，API 花费 USD 0。仍使用冻结冠军。 [联赛对冻结](benchmark_results/policy-lab/pikapro-league-search-dev12/league-v-frozen-matched.json) [联赛对监督](benchmark_results/policy-lab/pikapro-league-search-dev12/matched-setup-audit.json)

## 搜索叶节点评价消融

登记八个新开发池，并锁定 9,217 参数相对价值模型，对历史 70% 版、公开 Quicksilver、Ace 本地和 ABRA DODUO 执行 128 场配对完整比赛。两组复用各配对场次的实际 Draft、Preview、席位和战斗种子。候选仅替换 Battle 搜索内核的叶点评价。候选宽度、对手回复、预算和原有启发式价值权重继续使用冻结配置。语言模型调用为零。 [训练和留出模拟](SCALING_RESEARCH.md#从搜索实际访问的叶节点学习终局价值) [完整对局登记](benchmark_results/policy-lab/public-leaf-fixed-dev8/registration.json)

| 对手 | 冻结评价 | 新评价 | 配对差（95% 卡池区间） |
| --- | ---: | ---: | --- |
| 历史 70% 版 | 14/16 | 13/16 | −6.25 pp（−43.75 至 +31.25） |
| 公开 Quicksilver | 12/16 | 12/16 | 0.00 pp（−18.75 至 +18.75） |
| Ace Trainer 本地 | 15/16 | 16/16 | +6.25 pp（0.00 至 +18.75） |
| ABRA DODUO | 16/16 | 16/16 | 0.00 pp，双方均胜全批 |
| 合计 | 57/64 | 57/64 | 0.00 pp（−6.25 至 +7.81） |

64 项跨组配对的 Draft、Preview、席位和种子都相同，无非法动作或时钟事件。配对条件下四个对手的 Battle P95 为 2.36–4.04 秒，冻结组为 2.04–3.91 秒。整批墙钟 900.63 秒，Python worker 共 269.08 CPU 秒，未计 Node CPU。模型留出续局的点估计未转化为整赛净胜场。 [完整赛结果](benchmark_results/policy-lab/public-leaf-fixed-dev8/matches.json) [跨组开局与时钟核验](benchmark_results/policy-lab/public-leaf-fixed-dev8/matched-setup-audit.json)

## 历史版本的选秀与首个战斗回合

已重放并核实三份开发批次的全部 172 局胜者及合法动作。复用相同六人 Draft、双方 Preview 和场地起始状态，用独立共同随机数交叉替换双方第一回合。Forecast-replies 仅根据落子方自己的视图生成替代，后续用两种 Joint 与 Forecast-replies 的角色配对。共执行 4,360 次模拟续局，耗时 40.96 秒，无 API。历史 70% 版的 52 个实际回放中，前两回合我方先倒下一只的 11 局只赢 3 局，对手先倒下的 21 局赢 16 局。该观察包含阵容、选招和随机性。 [原局验证和续局诊断](benchmark_results/policy-lab/first-turn-crossover-development-v1/audit.json)

在历史 70% 版的相同起点只改我方第一回合时，52 局中有 41 局改招，模拟续局差 **−9.86 pp**（95% 卡池配对区间 −17.55 至 −2.88）。在公开 Quicksilver 上，相同替换为 −1.68 pp（−6.01 至 +2.64）。双方同时替换时，历史 70% 的交互项为 +4.57 pp（−6.01 至 +16.35）。保留首回合搜索，下一项实验只交换选秀角色，并让双方正常执行各自的 Preview 和 Battle。 [选秀角色交叉登记](benchmark_results/policy-lab/draft-crossover-baseline70-dev12/registration.json)

12 个新池的 72 场选秀角色交叉已完成，复用彼此的首选席位和战斗随机种子。冻结配置对历史 70% 为 16/24，只把我方换成旧 Draft 为 15/24，双边交换 Draft 为 11/24。相对冻结的配对差分别为 **−4.17 pp**（95% 区间 −20.83 至 +12.50）和 **−20.83 pp**（−45.83 至 +4.17）。双方至少一套六人阵容分别有 11 和 18 个场次改变。Preview 和 Battle 根据改变后的阵容正常运行，全部无时钟事件。样本支持继续保留冻结选秀，也显示简单倒用历史选秀的增益不明确。 [整赛结果](benchmark_results/policy-lab/draft-crossover-baseline70-dev12/matches.json) [分组约束核验](benchmark_results/policy-lab/draft-crossover-baseline70-dev12/draft-factor-audit.json)

原双手选秀在保留第一手时不会缓存第二手。研究候选在符合原承诺条件的下一手，通过 12 个相同投影筛选，再用最多 12 场配对 Showdown 确认。在 32 个新池、256 场完整筛选中，使用相同的 Forecast-replies 执行候选两组的 Preview 和 Battle。对旧 Draft 加 Forecast 代理为 30/64 → 29/64，差 −1.56 pp（−4.69 至 0.00）。对课程 Champions Lab Search 两组均为 51/64。55 次实际复核产生 7 个改选、628 场确认续局，Draft P95 均低于 3 秒，无计时或合法性事件。拟合下游策略与冻结冠军不同，结果用于筛除该选秀改动。 [完整筛选](benchmark_results/policy-lab/bundle-followup-screen-dev32/matches.json)

## 结构化监督模型的同宽搜索提名

同一个 11.86M 结构化监督检查点，在另外 8 个开发池和三个强对手上完成 96 场完整比赛。它只替换冻结搜索的一项候选，保留原开局、战斗种子和搜索宽度。48 项跨组开局逐项相同。两组对历史 70% 均为 11/16，对 Ace Trainer 本地均为 15/16。公开 Quicksilver 从 13/16 到 11/16，配对差 −12.50 pp（95% 区间 −31.25 至 0.00）。合计为 39/48 到 37/48，差 −4.17 pp（−10.42 至 0.00）。 [逐局结果](benchmark_results/policy-lab/pikapro-entity-search-dev8/matches.json) [配对、计时与合法性核验](benchmark_results/policy-lab/pikapro-entity-search-dev8/matched-setup-audit.json)

393 次成功投影进入 346 次候选槽替换，其中 15 次最终落子。模型推理累计 9.10 秒。整批墙钟 1,071.51 秒，Python worker 共 244.17 CPU 秒，未计 Node CPU。时钟与非法动作事件为零，Jev 和 DeepSeek 调用为零。这个监督检查点的接口选择保留为消融证据，后续融合候选要单独证明增量。 [结构化监督和 PPO 对照](SCALING_RESEARCH.md#同一观测下的按宝可梦分组表示)

## 在公开假设中预测对手的联合回复

11.86M 结构化联赛 PPO 从每个 Showdown 公开假设的对手视角预测动作分布。输入包含双方已公布的六人队、公共对局协议和独立重建的合法请求。只投影假设方合法菜单，映射概率至少 60% 才加模型。完整赛研究把它作为初始占 18% 的自适应专家，沿用原有的回复宽度、时钟与按已公开动作更新的后验。单元测试替换了实际隐藏后排和战斗种子，确认预测和投影质量均一致。 [实现](pokemon_agent/research_policy/entity_reply_prior.py) [信息边界回归](tests/test_external_opponent.py)

172 局已登记开发回放中的 816 个可映射回复用于诊断。诊断复用基本 Search85 先验与固定模型权重。1,379 个公开假设中 1,365 个接受了分布，模型推理与动作映射合计 19.20 CPU 墙钟秒，批次墙钟 21.43 秒。实录回复的平均 NLL 从 2.731 到 2.546，按池差 **−0.188**（95% 区间 **−0.258 至 −0.118**）。公开 Quicksilver 的池级差为 **−0.617**（**−0.773 至 −0.471**）。历史 70% 也改善，Ace 和两种 Pivot 变差。七项菜单的真实动作覆盖从 78.19% 到 76.84%，按池差 **−1.53 pp**（**−3.15 至 −0.09**）。该诊断只衡量预测，同预算整赛另用 8 个新开发池。 [可复现预测审核](benchmark_results/policy-lab/entity-reply-prior-calibration-v1/audit.json) [整赛版本锁](benchmark_results/policy-lab/entity-reply-prior-fixed-dev8/registration.json)

**96 场同开局整赛已完成。** 对公开 Quicksilver，冻结版 **12/16**，新回复专家 **13/16**，差 **+6.25 pp**（95% 配对区间 **−18.75 至 +31.25**）。历史 70% 版双方 **13/16**，ABRA 双方 **16/16**。合计 **41/48 → 42/48**，差 **+2.08 pp**（**−8.33 至 +12.50**）。48 组开局、席位与战斗种子均一致。全程无非法动作或时钟事件，调用 538 次、应用 536 次，推理和动作映射累计 11.09 秒。整批墙钟 1,241.52 秒，未计入节点进程的 Python worker CPU 时间为 235.78 秒。三对手 Battle P95 为 2.63–4.23 秒，冻结对照为 2.12–3.92 秒。保留冻结冠军。 [完整和配对核查](benchmark_results/policy-lab/entity-reply-prior-fixed-dev8/matched-setup-audit.json)

## 开局前筛分配

先用既有公开假设的模拟终局检查额外惩罚我方存活数量落后。四个强度在 258 个训练局面上比较，点估计最佳的权重为 0.35。在 39 个留出池的 78 个场面中，它改选 8 次，模拟终局差为 **−1.45 pp**（95% 卡池配对区间 **−3.84 至 +0.43**），因此保留原价值函数。 [人数风险诊断](benchmark_results/policy-lab/opening-material-penalty-audit-v1.json)

冻结的 49 项开局前筛会先看最可能的一个公开阵容假设和四项回复。研究组在前两回合，当第二个可行假设占两者总权重至少 20% 时，用每个假设的前两项回复；两个分数按当前公开后验合并，后续复核原样进行。在 172 个完整开发回放中，133 个开局满足条件。两组各完成 **26,068 个前筛分支**。107 个短名单改变，用不同随机数复核两个短名单后，11 个首选不同。另组全新随机数下，搜索评价差为 **+0.001**（95% 卡池区间 **−0.019 至 +0.022**），历史 70% 子组为 +0.021（0.000 至 +0.057）。这是模拟评价差。 [前筛重放与复核](benchmark_results/policy-lab/opening-world-screen-audit-v1/audit.json)

Champions Lab 的原生 Preview 和 Battle 已接入同开局消融。首次单池运行发现回放入口缺少阶段导入，失败池留在登记并继续排除。修复后另用一池完成四场完整赛，匹配开局全部相等，双假设前筛成功两次。之后 8 个新池对历史 70% 版、公开 Quicksilver 及课程 Champions Lab Search 运行固定开局对照。 [校准实跑](benchmark_results/policy-lab/opening-world-screen-smoke1-r2/matched-setup-audit.json) [整赛锁](benchmark_results/policy-lab/opening-world-screen-dev8/registration.json)

**96 场完整赛结束。** 冻结／双假设前筛合计 **37/48 → 35/48**，配对差 **−4.17 pp**（95% 卡池区间 **−10.42 至 0.00**）。历史 70% 版双方 **9/16**，Champions Lab 双方 **14/16**，公开 Quicksilver 为 **14/16 → 12/16**。48 组 Draft、Preview、战斗种子和座位一致。前筛在 35 局成功运行 62 次；开局观察到对手先倒下的对局从 **16/48 到 19/48**，新增都来自 Quicksilver，但对该对手的终局少赢两场。根据整赛结果继续保留原前筛。 [开局等值](benchmark_results/policy-lab/opening-world-screen-dev8/matched-setup-audit.json) [先倒下与终局核查](benchmark_results/policy-lab/opening-world-screen-dev8/opening-faint-audit.json)

## 固定首发的后排与冻结执行器的阵容学习

终局后排复核保留冻结冠军已选出的两个首发及其顺序。对同一公开的双方六人 Draft，枚举剩下四人中两人的所有合法选择，按冻结 Preview 已预测的不同对手四人阵容取场景。Showdown 完整续局同时覆盖三种代理战术。第一组共同随机数筛选六个后排，另一组独立种子只确认首选与原组选。整场对照共用双方实际 Draft、对手实际 Preview、座位和战斗种子。模拟器外的候选只收到本方原带四、合法菜单与冻结的公开假设，新增时间仍受原 Preview 上限约束。 [后排实现](pokemon_agent/research_policy/preview_reserves.py) [单池观测](benchmark_results/policy-lab/preview-reserves-smoke1/reserve-only-audit.json) [多对手预登记](benchmark_results/policy-lab/preview-reserves-dev8/registration.json)

独立的 GPU 试验仅更新 Preview，统一 11.86M PPO360 的 Battle 执行。11.86M、30.02M 各进行 180 批训练，两个检查点序列在另 192 个新池对 ABRA DODUO 与 Champions Lab Search 完成 2,304 场 Draft、Preview、Battle 换座。各自相对起点的续训差未出现可靠的跨对手增益。 [训练和实战曲线](SCALING_RESEARCH.md#固定战斗执行器的阵容学习)

**96 场后排开发对照完成。** 冻结组与候选组分别赢 **41/48** 和 **42/48**，卡池配对差 **+2.08 pp**（95% 区间 **−4.17 至 +8.33 pp**）。历史 70% 版为 **14/16 → 13/16**，公开 Quicksilver 为 **13/16 → 15/16**，Champions Lab Search 双方各 **14/16**。48 个跨组配对的实际 Draft、对手带四、座位、战斗种子及本方首发顺序均一致。

1,312 场模拟续局产生 10 次后排复核，最终只在对历史 70% 版的两场更换后排，这两场合计少赢一场。Quicksilver 两场额外胜利出现在阵容完全相同的复跑里，无法归因于后排复核。这一组新池保留为开发数据，继续使用冻结冠军。新增 Preview 耗时平均为 2.23 秒，P95 约 3.65 秒，整批墙钟 964.05 秒；两组均无非法动作或时钟事件，API 请求为零。 [配对结果、实际阵容与耗时](benchmark_results/policy-lab/preview-reserves-dev8/reserve-only-audit.json)

配对阵容实验在另抽卡池上用两种己方执行器与两种对手执行器生成相对终局标签。留出条件下注入独立模拟评分，可重现 +11.60 至 +13.85 pp 的模拟得分机会。蒸馏到 11.86M 重新排序器后，较大数据组在两个真实 Showdown 对照只多赢一场和三场。继续保留冻结冠军，优先研究如何在 Preview 时钟内直接复核合法候选。 [数据规模和配对留出](SCALING_RESEARCH.md#配对终局对阵容相对价值的监督) [完整对局差异](benchmark_results/policy-lab/pikapro-paired-lineup-summary-v1.json)

## 比赛时限内的配对终局复核

从冻结 Preview 的实际合法选择开始，另提名最多九套阵容。提名综合冻结的 11.86M 策略、上轮相对价值网及不同首发组合。每个分支从公开选秀重建同一组假设，用同种子比较两种己方执行器、两种对手动作策略和至多四套已预测阵容，用另一组由公开信息派生的随机数确认。所有动作经合法掩码，最终提名经真实 Preview 菜单校验。新增时间限七秒，沿用冻结 Preview 的剩余预算。正式比赛的 RNG 和尚未公开的对手选择均未传给搜索。 [研究实现](pokemon_agent/research_policy/native_preview_search.py)

八个既有开发阵容上，CUDA 的整次复核耗时 0.67–1.45 秒并完成全部首轮筛选，CPU 有三次触及七秒时限。单独比较固定菜单的 80 条配对续局时，将不同候选的模型推理合批后，Windows CPU 的中位耗时由 9.14 降到 4.89 秒，CUDA 由 1.97 降到 0.23 秒。两设备各 640 个终局与各自的串行参考一致，两设备的批处理终局也相同。该测速采用已用开发阵容，随后整赛采用另行登记的卡池和串行 CUDA 配方。 [固定菜单测速](benchmark_results/policy-lab/native-preview-batch-pilot-v1.json)

新开发卡池的 **168 场换座 Showdown 整赛**均已结束。两组逐场共享真实 Draft、对手 Preview、座位和 Battle 初始 RNG；候选只修改本方合法带四。两批均无动作非法或实战时钟事件。

| 对手 | 冻结 → CUDA 复核 | 配对差，95% 区间 |
| --- | ---: | ---: |
| 历史 70% 版 | 11/24 → 12/24 | +4.17 pp（0.00 至 +12.50） |
| ABRA DODUO | 22/24 → 23/24 | +4.17 pp（0.00 至 +12.50） |
| Champions Lab Search | 16/24 → 17/24 | +4.17 pp（−8.33 至 +16.67） |
| 公开 Quicksilver | 9/12 → 9/12 | 0.00 pp（−25.00 至 +25.00） |

前三种对手的 72 个配对整赛综合从 **49/72 到 52/72**，卡池配对差 **+4.17 pp**（−1.39 至 +11.11）。实际改阵容的 17 项配对从 10/17 到 13/17，55 项阵容未变的配对胜者全一致。Quicksilver 实际改阵容的两项双方都赢，其余十项有两项复跑胜者不同、净胜数相抵。84 次首轮筛选和 40 次独立复核共完成 8,639 个原生模拟终局。新增 Preview P95 在前一批为 4.69 秒、Quicksilver 批为 3.62 秒。两批墙钟分别为 850.71 和 822.09 秒，存在并发重叠。暂保留冻结冠军，批处理方案仍需在另抽卡池验证完整决策。 [独立开发整赛审计](benchmark_results/policy-lab/native-preview-full-audit-v1.json)

试验墙钟 **1,065.07 秒**，Python worker 合计 **209.13 CPU 秒**，未计 Node CPU。候选对三对手的 Battle P95 为 **2.54–3.69 秒**，冻结对照为 **1.98–3.78 秒**。无时钟或非法动作事件，API 花费 USD 0。 [逐局结果](benchmark_results/policy-lab/opening-world-screen-dev8/matches.json)

### 合批复核与对手首发覆盖

完整 Preview 流程已对首轮和独立确认合批。在 12 个既有开发阵容上，CUDA 串行与合批的最终决定和确认数据全部一致，中位耗时从 1.048 降至 0.237 秒。另一次按顺序轮转的完整流程测速中，Windows CPU 一、二、四线程的中位分别为 7.08、4.33、3.09 秒。单线程有 7/12 次触及七秒新增限额。二、四线程所有决定和确认数据都与同轮 CUDA 一致。四线程 P95 为 4.23 秒。本轮硬件测试在 Windows 进行。 [串行与合批](benchmark_results/policy-lab/native-preview-batched-decision-pilot-v1.json) [线程和完整决策](benchmark_results/policy-lab/native-preview-batched-threads-v1.json)

两个新开发批共完成 **176 场完整换座 Showdown**。每局共享实际 Draft、对手 Preview、座位和 Battle 种子。候选只有本方 Preview 复核改动。两个批在写汇总时因通用源码锁包含并行修改的两份 TUI 文件退出。使用上一轮归档重建 TUI 原始哈希，其余登记输入逐项匹配，并核查模拟器调用路径未导入这两个模块。全部逐局包、座位和版本校验通过后，独立脚本从已保存的结果重建开发汇总。

| 对手 | 冻结 → 合批候选 | 95% 卡池配对差 | 公开预测覆盖带四／有序首发 |
| --- | ---: | ---: | ---: |
| 历史 70% 版 | 12/24 → 14/24 | +8.33 pp（0.00 至 +20.83） | 19/24／5/24 |
| ABRA DODUO | 23/24 → 24/24 | +4.17 pp（0.00 至 +12.50） | 19/24／8/24 |
| Champions Lab Search | 20/24 → 20/24 | 0.00 pp（−12.50 至 +12.50） | 13/24／3/24 |
| 公开离线 Quicksilver | 13/16 → 13/16 | 0.00 pp（−18.75 至 +18.75） | 14/16／10/16 |

前三个对手合计 **55/72 → 58/72**，配对差 **+4.17 pp（−1.39 至 +9.72）**。实际改阵容的 14 局净赢三场，阵容未变的 58 局胜者一致。Quicksilver 的四次改阵容净少一胜，阵容相同的复跑多赢一场。该对手在两组分别有五次和三次内部回退，开发批 81.25% 的卡池配对区间为 62.50%–93.75%。每个预测最多放入四个不同的对手带四，各选一组有序首发。覆盖率在比赛后比对真实落子。

两批合计 9,295 个原生终局，88 次成功筛选、47 次复核、18 次改选。新增 Preview P95 为 1.47／1.75 秒，未发现实战时钟或非法动作事件。Python worker 合计 496.94 CPU 秒，另有未计时的 Node CPU，API 使用零。Quicksilver 四次改选的模拟确认平均高出 21.88 pp，真实整赛净少一胜。后续将优先在留出对手上校验搜索执行器和首发覆盖，再比较扩宽搜索及网络容量的收益。 [整赛与赛后覆盖](benchmark_results/policy-lab/native-preview-batched-full-audit-v1.json) [源码与逐局重新审计](pokemon_agent/research_policy/native_preview_recover.py)

### 用独立 Showdown 续局复核原生提案

候选经过原有原生模拟筛选与确认后，使用同一组公开对手阵容假设另跑两轮完整 Showdown。每个假设的原阵容与新阵容共享起始随机数和对方动作策略。己方快速策略为 Joint，对方轮换 Ace 代码版、Joint 和 Pivot，三种真实对手之外也采用同一轮换安排。复核的种子由公开 Preview 产生，仍使用原有七秒新增预算。所有成对续局完成且新阵容净增至少一个胜场时才改选。实际对手的提交阵容、Battle 种子与赛果只用于赛后核查。 [复核实现](pokemon_agent/research_policy/preview_cross_check.py)

在上批已发生改阵容的 18 个开发案例中，**144 对、288 条 Showdown 续局**全数完成。每案中位耗时 **0.66 秒**，P95 **0.96 秒**。七个候选会被保留，历史对局中对应一个转胜和一个转负。被挡下的 11 个对应三个转胜和一个转负。该结果表明快速判定与实际冻结 Battle 的收益可能脱节。随后另抽卡池，使用冻结、原生候选、原生加 Showdown 复核三个版本，固定 Draft、对手 Preview、座位和战斗种子做整赛比较。 [回放数据](benchmark_results/policy-lab/native-preview-cross-replay-v1.json) [池登记与去重](benchmark_results/policy-lab/native-preview-cross-pool-audit-v1.json)

为定位差异，每个历史对手取最早的两个改阵容记录，共八个案例。每案比较前两组公开假设，以相同假设、种子和对手执行器，重跑冻结冠军的完整 Battle，合计 **32 条续局**。本方快策略改为冻结搜索之后，阵容差值只有 **7/16** 对一致，另有一对从少一胜变成多一胜。以终局直接比较，Joint 的平均配对差为 −12.50 pp，冻结搜索为 0.00 pp。中位每案 66.58 秒，四 worker 墙钟 143.63 秒。本方 Battle 决策的累计墙钟 383.79 秒。旧记录缺少选秀风格匹配计数，复跑统一使用冻结搜索的默认先验。该测试只诊断执行器对标签的影响。 [逐案复核](benchmark_results/policy-lab/preview-own-executor-transfer-v1.json) [离线执行入口](pokemon_agent/research_policy/preview_frozen_continuations.py)

另核查从阵容预测的公开候选中分配续局计算的方法。保留四套不同带四，再补两个最高优先级的有序阵容后，前三种风格的带四覆盖维持 **51/72**，同时带四和有序首发命中的对局从 **16/72 到 29/72**。公开 Quicksilver 的对应变化为 **10/16 到 11/16**。这是已登记开发局上的赛后覆盖，候选六项最多增加约一半的模拟分支。它可以与训练标签的执行器偏差分开核验。 [预测覆盖分配](benchmark_results/policy-lab/preview-forecast-allocation-dev-v1.json)

固定十项合法己方菜单，在 12 个已登记阵容上对四、六个对手假设分别执行首筛和双候选复核。每案完成终局从 128 到 192。所有设备组合均跑完 12 个案例。RTX 4090 的两档 P95 分别为 0.69 和 0.60 秒，在共享计算负载下量级相近。Windows CPU 四线程的两档 P95 分别为 3.90 和 6.40 秒，六假设版有一例实耗约 7.05 秒。此测速固定菜单，覆盖两轮续局。 [四与六假设的时限数据](benchmark_results/policy-lab/preview-forecast-world-budget-v1.json)

#### 三组完整比赛对照

三个主批共完成 **252 场完整换座**，另有 ABRA 的 18 场接入校准。三个版本共用 Draft、对手 Preview、座位和战斗开始种子。下表区间按卡池配对复抽。

| 对手 | 冻结 | 原生 | 原生加 Showdown 复核 | 复核减原生，95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| 历史 70% 版 | 10/16 | 10/16 | 9/16 | −6.25 pp（−25.00 至 +12.50） |
| ABRA DODUO | 15/16 | 15/16 | 15/16 | 0.00 pp（0.00 至 0.00） |
| Champions Lab Search | 14/16 | 14/16 | 14/16 | 0.00 pp（0.00 至 0.00） |
| Ace Trainer 代码版 | 11/12 | 11/12 | 11/12 | 0.00 pp（0.00 至 0.00） |
| Pivot Pressure | 11/12 | 12/12 | 11/12 | −8.33 pp（−25.00 至 0.00） |
| 公开离线 Quicksilver | 9/12 | 8/12 | 10/12 | +16.67 pp（0.00 至 +33.33） |

三个版本合计均为 **70/84**。复核组 16 次尝试全部完成，共 128 对续局，实际保留 4 次改阵容。Quicksilver 的两次否决都未改变胜负，复核组比原生多出的两胜发生在两次阵容相同的复跑中。与冻结组相比，复核组的 12 套阵容全部相同，净胜差来自一次复跑胜负变化。追加复核的收益仍未建立。主批无实战超时、非法动作和 API 调用，Python worker 共 603.13 CPU 秒，另有未计的 Node 开销。三个并行批墙钟分别为 835.85、848.12、1,270.65 秒。 [三组配对审计](benchmark_results/policy-lab/native-preview-cross-full-audit-v1.json)

四到六个假设在新开发批的赛后同时命中率为 **52/84 → 58/84**，原带四覆盖均为 **70/84**。其中三个主要对照风格从 **21/48 到 27/48**，Ace、Pivot Pressure 和公开 Quicksilver 本批都持平。六假设当前已有覆盖和时钟数据，完整比赛使用其独立消融验证。 [完整赛后覆盖](benchmark_results/policy-lab/preview-forecast-allocation-fresh-v1.json)

### 六个公开假设的实际整赛

在原生四假设的基础上加入最多两个尚未评估的有序首发，保持原四项的执行器、模拟座位及随机流。新增假设独立运行，和已有假设共同参与原有筛选与二次确认。两组沿用同一七秒新增限额、相同合法阵容菜单和替换阈值。先从上一轮归档选取 12 个阵容，对现行四假设和原始四假设逐条复放，合法选择与确认数据全部一致。 [配对决策校验](benchmark_results/policy-lab/native-preview-v40-four-parity-v1.json)

开发整赛使用冻结版、四假设和六假设三个版本，共用实际 Draft、对手 Preview、座位和战斗种子。原生 Preview 仿真只读取公开阵容预测，另抽的搜索随机数与对局 RNG 分开。 [对局入口](pokemon_agent/research_policy/reply_guard_fixed_setup.py) [卡池登记与核验](benchmark_results/policy-lab/frozen-preview-transfer-pool-audit-v2.json)

首批主试验 246 场，加上 ABRA 的 12 场接入测试。六对手合计从冻结 **66/82** 到四假设 **68/82**、六假设 **70/82**。六假设较四假设为 **+2.44 pp**（95% 分层卡池区间 −3.66 至 +8.54），较冻结版为 **+4.88 pp**（−1.22 至 +10.98）。样本如下。 [分层统计](benchmark_results/policy-lab/native-preview-six-overall-audit-v1.json) [逐局配对](benchmark_results/policy-lab/native-preview-six-full-audit-v1.json)

| 对手 | 冻结 | 四假设 | 六假设 |
| --- | ---: | ---: | ---: |
| 历史 70% 版 | 10/16 | 11/16 | 11/16 |
| ABRA DODUO | 16/16 | 16/16 | 16/16 |
| Champions Lab Search | 13/16 | 13/16 | 13/16 |
| Ace Trainer 代码版 | 9/12 | 9/12 | 10/12 |
| Pivot Pressure | 10/12 | 10/12 | 12/12 |
| 公开离线 Quicksilver | 8/10 | 9/10 | 8/10 |

六假设与四假设有 12 次不同阵容，对应三场净胜，增量来自 Ace 与 Pivot Pressure。Quicksilver 的一场净负发生在相同阵容的复跑。六假设在这批完成 12,357 条原生模拟终局，额外 Preview P95 比四假设高 0.74–0.86 秒。所有主批无实战超时或非法动作，合计约 656.39 Python worker CPU 秒，另有未计的 Node 开销。观察到 Ace 与 Pivot Pressure 的正向结果后，保留同一配置并另抽 12 个新开发卡池做预先锁定的复现。

独立复跑完成 **144 场完整换座**。区间按同一池保留两个席位。Ace 与 Pivot Pressure 来自同一谱系。

| 对手 | 冻结 | 四假设 | 六假设（95% 卡池区间） | 六减四，95% 卡池配对区间 |
| --- | ---: | ---: | ---: | ---: |
| Ace Trainer 代码版 | 20/24 | 19/24 | 20/24（70.83%–95.83%） | +4.17 pp（0.00 至 +12.50） |
| Pivot Pressure | 20/24 | 18/24 | 18/24（62.50%–87.50%） | 0.00 pp（−12.50 至 +12.50） |

六假设较四假设合计 **38/48 对 37/48**，多出的净胜来自六次确实有变化的阵容。42 个相同阵容的胜者全部一致。六减四为 **+2.08 pp（−4.17 至 +8.33）**，六减冻结为 **−4.17 pp（−12.50 至 +4.17）**。六假设新增的 96 组首发在此批未增加同时命中数，仍为 45/48。六减四的 Preview 耗时差 P95 为 0.53 秒，六减冻结为 1.04 秒。实战时钟及非法动作事件为零，墙钟 773.94 秒，Python worker 269.25 CPU 秒。六假设在首批跨对手的点估计未获得足够复现，继续保留冻结冠军。 [复跑逐局审计](benchmark_results/policy-lab/native-preview-six-replica-audit-v1.json) [卡池核验](benchmark_results/policy-lab/frozen-preview-transfer-pool-audit-v4.json)

## 冻结 Battle 实际决选菜单的终局监督

在冻结配置的完整比赛内记录真正完成二层确认的动作。只有原搜索所选动作与完成各分支的候选菜单一致时才采样。早期、中期、后期各接受首个符合条件且能完整映射到原生玩家请求的局面。每个局面保留原动作作锚点，采集当时合法联合招式、确认分数和公开观察。

标注在源游戏结束后执行。Showdown 通过当时公开历史和搜索本身的阵容假设重建局面。每个假设取当时概率最高的三个回复，以共同的另抽随机数比较候选。两种全局续局控制器共用各自分支的种子，使用普通动作评分，或加入双边交互。训练记录保持两种终局目标，游戏真实胜负只用于源局核查。 [采样实现](pokemon_agent/research_policy/battle_finalist_data.py) [公开重建标注器](pokemon_agent/research_policy/battle_finalist_worker.cjs)

整赛候选只在原搜索的二层菜单内重排，沿用己方合法请求。附加推理从原搜索时钟预留 80 ms，两个屏障继续限制候选与原动作的平均和最差确认差。五组共用实际选秀、双方部署、先手、座位和战斗种子。冻结、等预算保留原动作、原始 PPO、11.86M 续训、30.02M 续训在训练前登记。 [整赛预登记](benchmark_results/policy-lab/battle-finalist-full-design-v1.json)

在真实 Showdown 生成的两份玩家请求中替换对手的隐藏后排及实际 RNG，同时固定当前公开局面。模型输入及五个合法联合动作编号逐项相同。ABRA 的一池六场接入试跑核对了启动、合规和配对边界，原始 PPO 的两场共四次实际改招。主试验增加了推理权重预热，保留原配置 80 ms 扣除。 [玩家信息边界测试](tests/test_external_opponent.py) [接入实跑](benchmark_results/policy-lab/battle-finalist-eval-smoke1/matches.json)

四个对手的 **320 场新池完整换座比赛**均结束。每个单元格 16 场。表内 95% 区间是续训相对等预算对照的卡池配对差。

| 对手 | 冻结 | 等预算 | 原始 PPO | 11.86M 续训 | 30.02M 续训 | 两档续训较等预算，95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 公开 Quicksilver | 14 | 13 | 12 | 14 | 10 | +6.25 pp（0.00 至 +18.75）／−18.75 pp（−50.00 至 +6.25） |
| Champions Lab Search | 16 | 16 | 14 | 15 | 16 | −6.25 pp（−18.75 至 0.00）／0.00 pp（0.00 至 0.00） |
| Ace Trainer 代码版 | 14 | 14 | 14 | 13 | 12 | −6.25 pp（−18.75 至 0.00）／−12.50 pp（−25.00 至 0.00） |
| 历史 70% 版 | 11 | 11 | 10 | 10 | 11 | −6.25 pp（−18.75 至 0.00）／0.00 pp（−18.75 至 +18.75） |
| 合计 | 55/64 | 54/64 | 50/64 | 52/64 | 49/64 | −3.13 pp（−9.38 至 +3.13）／−7.81 pp（−17.19 至 +1.56） |

11.86M 和 30.02M 在完整比赛中分别实际改招 **114 和 134 次**。相较等预算组，两档的净胜差均发生在确有改招的对局。两档合计相对冻结为 **−4.69 pp（−9.38 至 0.00）** 和 **−9.38 pp（−18.75 至 −1.56）**。对 Quicksilver，11.86M 与冻结同为 14/16，95% 卡池配对区间为 68.75%–100%。Champions Lab 的 16/16 在八池条件下的保守精确区间为 63.06%–100%。结果属于开发对照，冻结冠军继续作为验收基准。 [整赛审计及保守区间](benchmark_results/policy-lab/battle-finalist-results-v1.json)

开局和双方种子核查通过，完整比赛的计时判负、自动代选和非法动作均为零。两批并行墙钟为 **1,759.17、843.29 秒**，Python worker 共 386.58 CPU 秒，另有未计的 Node 开销。两档 Windows Battle P95 分别约 2.19–3.72 秒和 2.18–3.58 秒。两个模型的累计推理约 2.09 和 4.34 秒，均在输入映射后单独计时。API 花费为零。

## 按真实搜索决选动作分开估计对手回复

对每个入围动作，记录原定搜索假设、该假设内概率最高的三个同时回复，并交叉普通动作评分和双边交互续局策略，由双方独立使用其中一种。每个组合共用四个另抽的模拟随机分支。执行首回合后，若马上触发强制替换，沿用当前分支重放的默认替换，再进入相应续局控制器。公开历史重建、合法投影和完整模拟在独立工作进程完成。用于目标值的是从合法入围动作沿各公开假设重放得到的终局，当前比赛的真正后排、随机流和胜者都不参与选招或目标值。 [交叉标注器](pokemon_agent/research_policy/battle_finalist_matrix_worker.cjs) [数据与复算](benchmark_results/policy-lab/battle-finalist-cross-audit-v1/report.json)

包括一池采集校准共完成 **94 场源整赛与 96,656 条终局续局**。正文四组分别从 ABRA 32 局、Ace Trainer 32 局、Champions Lab Search 16 局和公开 Quicksilver 12 局采集。前两组训练，后两组留出。用两个模拟分支选招，其余两个计分，交换用途复算，区间按卡池配对。14 个留出池的 80 个局面中，55 个存在满足原搜索门槛的替代动作。

| 选招规则 | 留出新分支续局差 | 95% 卡池配对区间 | 两次复算的改招数 |
| --- | --- | --- | --- |
| 按原搜索分差选择最接近的备选 | +2.27 pp | +0.39 至 +4.84 pp | 110/160 |
| 按续局加权均值选择 | +2.98 pp | +0.95 至 +5.51 pp | 37/160 |
| 四组控制器均无负向估计 | +2.74 pp | +0.71 至 +5.29 pp | 29/160 |
| 各假设的每个回复均无负向估计 | +2.61 pp | +0.79 至 +4.87 pp | 32/160 |

在 29 次按四组控制器复核的改招里，25 次在独立分支收益为正，三次持平，一次下降。所有规则以相同的公开搜索候选为范围。模拟续局的收益需要独立完整比赛验证。四批采集墙钟为 426.78–692.87 秒，另有 92.15 秒的单池校准。 [续局检验](benchmark_results/policy-lab/battle-finalist-cross-audit-v1/report.json)

离线复算在独立工作树的 `pokemon` 目录运行。相同四个源批次也可直接交给 `battle_finalist_matrix_fit`，指定新的 `--output` 用既有 4090 环境复算模型。数据采集选项为 `battle_finalist_data --crossed-replies`，完整对照选项为 `reply_guard_fixed_setup --finalist-matrix-heads POOLED CONDITIONED`。两项使用登记中的原生观察器及固定外部运行时。

```powershell
python -B -m pokemon_agent.research_policy.battle_finalist_matrix_audit `
  --panel benchmark_results/policy-lab/battle-finalist-cross-train-abra16 `
  --panel benchmark_results/policy-lab/battle-finalist-cross-train-ace16 `
  --panel benchmark_results/policy-lab/battle-finalist-cross-held-champions8 `
  --panel benchmark_results/policy-lab/battle-finalist-cross-held-quicksilver6 `
  --output benchmark_results/policy-lab/battle-finalist-cross-reproduced
```

四组主对照在另一批新卡池进行了 **128 场完整换座比赛**。各组共用实际 Draft、双方 Preview、座位和对局种子。三个试验组都从搜索原有时钟内预留 80 ms，并用同一合法动作投影。等预算组执行条件头且保留原搜索动作。其余两组分别让平均或条件头改变合格动作。

| 对手 | 冻结 | 等预算 | 平均头 | 条件头 |
| --- | ---: | ---: | ---: | ---: |
| Ace Trainer 代码版 | 7/8 | 7/8 | 7/8 | 7/8 |
| ABRA DODUO | 8/8 | 8/8 | 8/8 | 8/8 |
| Champions Lab Search | 7/8 | 7/8 | 6/8 | 7/8 |
| 公开 Quicksilver | 5/8 | 6/8 | 6/8 | 7/8 |
| 合计 | 27/32 | 28/32 | 27/32 | 29/32 |

条件头相对等预算对照为 **+3.13 pp（95% 卡池配对区间 0.00 至 +9.38）**，相对冻结为 **+6.25 pp（0.00 至 +12.50）**。条件头实际改变 46 个 Battle 决策，涉及 27 场。相对等预算多出的一胜出现在有改招的公开 Quicksilver 对局。四池下 Quicksilver 的 7/8 具有很宽的保守精确区间 19.41%–100%。这些场次用于开发对照，冻结版仍是独立盲测冠军。 [四组逐局审计](benchmark_results/policy-lab/battle-finalist-cross-live-audit-v1.json)

两池最初接入校准因输入字段与记录器错误退出，继续保留已用池登记。修复后的另一池完成八场校准，条件头实际改变四次动作。权重、动作门槛和主试验池在接入修复前已登记。主试验和修复校准都通过了开局与计时审计，零非法动作和时钟事件。主试验墙钟 925.37 秒，Python worker 合计 138.62 CPU 秒，另有未计的 Node 开销。条件头四对手 Battle P95 为 1.89–3.38 秒。API 花费为零。 [预登记及修复](benchmark_results/policy-lab/battle-finalist-cross-design-v3.json) [独立复核设计](benchmark_results/policy-lab/battle-finalist-cross-replica-design-v1.json)

### 条件头的独立开发复核

同一对权重和同一 80 ms 预算在另外八个从未使用的卡池完成 **128 场完整换座**。保持四组对照，继续测试公开 Quicksilver，并增加同谱系的 Ace Trainer 压力变体 Pivot Pressure。实际运行的两个头均匹配原评测的 SHA-256。 [锁定设计](benchmark_results/policy-lab/battle-finalist-cross-replica-design-v1.json) [独立卡池](benchmark_results/policy-lab/battle-finalist-cross-replica-pool-audit-v1.json)

| 对手 | 冻结 | 等预算 | 平均头 | 条件头 | 条件头胜率的 95% 卡池区间 |
| --- | ---: | ---: | ---: | ---: | --- |
| 公开 Quicksilver | 11/16 | 13/16 | 13/16 | 12/16 | 50.00%–93.75% |
| Pivot Pressure | 15/16 | 15/16 | 14/16 | 15/16 | 81.25%–100% |
| 合计 | 26/32 | 28/32 | 27/32 | 27/32 | |

条件头相对等预算为 **−3.13 pp（95% 卡池配对区间 −18.75 至 +12.50）**，相对冻结为 **+3.13 pp（−9.38 至 +15.63）**。公开 Quicksilver 较等预算少一胜，Pivot Pressure 点估计持平。两个阶段合计，条件头和等预算各 **56/64**，公开 Quicksilver 分别同为 **19/24**。数据继续支持保留冻结冠军。小样本的保守精确胜率区间见逐局审计。 [复核结果及区间](benchmark_results/policy-lab/battle-finalist-cross-replica-audit-v1.json)

条件头在复核中实际改招 51 次，整场 Battle P95 对两个对手分别为 3.66 和 2.13 秒。开局配对、动作合法及实战时钟检查通过。复核墙钟 1,265.79 秒，Python worker 合计 149.88 CPU 秒，另有未计的 Node 开销。Jev 和 DeepSeek 调用为零。 [逐场原始结果](benchmark_results/policy-lab/battle-finalist-cross-replica-dev8/matches.json)

## 实际比赛时钟内的配对终局复核

每个通过筛选的局面只复核一个备选。取已确认菜单中平均两层搜索分最高的备选，并要求它的平均分、最差分分别至多落后原动作 0.20、0.40。每种场景包含一个搜索已确认的公开阵容假设、该假设下一个高概率对手回复和两种续局控制器之一。原动作和备选使用同一场景、模拟种子和 HP 抽样。递交改招前重新校验合法动作。受时钟限制而未完成任一场景时保留原动作。

完整开发对照包含冻结版、等预算影子和允许改招的终局复核。两个复核组都从现有 Battle 预算预留 800 ms，运行同一程序。只有加权模拟终局差达到 0.125，且每个公开阵容假设和每种控制器的加权差均非负时，改招组才采用备选。随机源从可见历史单独派生，状态重建与实际比赛位于不同工作进程。首回合产生的强制换人仍沿用现有分支重放的默认替换。 [预登记](benchmark_results/policy-lab/battle-paired-probe-design-v2.json) [实际评测入口](pokemon_agent/research_policy/reply_guard_fixed_setup.py)

为测量监督可靠性，新采集每局在开局、中盘和残局各最多保留两个不同回合的近似备选局面。保留公开重建输入和每种场景的六组配对终局差，使训练设计可以将选招抽样与计分抽样隔离。均衡与按估计方差分配的规则都先评估一次所有场景，再以相同的配对次数追加样本。阈值、模拟组分割和对照规则在读取主批标签前锁定。 [采集程序](pokemon_agent/research_policy/battle_finalist_data.py) [预算复算程序](pokemon_agent/research_policy/battle_finalist_probe_audit.py)

两个候选共用随机数是配对差估计的方差缩减方法，收益依赖两条轨迹的实际相关性。追加抽样按概率质量和估计方差分配，本实验用独立种子检验该启发式的选招迁移，单独记录模拟调用次数和耗时。 [共同随机数方法](https://business.columbia.edu/sites/default/files-efs/pubfiles/4261/glasserman_yao_guidelines.pdf) [自适应分层抽样](https://www.jmlr.org/papers/volume16/carpentier15a/carpentier15a.pdf)

### 同开局完整比赛

八个新开发池上完成 **192 场** Draft、Preview 和 Battle 换座。实际比赛使用每场景抽样一次的版本。等预算影子运行相同终局复核后保留原搜索动作。

| 对手 | 冻结 | 等预算影子 | 终局复核 | 终局复核胜率的 95% 卡池配对区间 |
| --- | ---: | ---: | ---: | --- |
| 历史 70% 版 | 10/16 | 10/16 | 10/16 | 37.50%–81.25% |
| Pivot Pressure | 13/16 | 13/16 | 11/16 | 43.75%–93.75% |
| 公开 Quicksilver | 13/16 | 11/16 | 12/16 | 50.00%–93.75% |
| Champions Lab Search | 15/16 | 15/16 | 15/16 | 81.25%–100% |
| 合计 | 51/64 | 49/64 | 48/64 | |

终局复核相对等预算影子 **−1.56 pp（95% 卡池配对区间 −6.25 至 +3.13）**，相对冻结 **−4.69 pp（−9.38 至 −1.56）**。主试验实际改招 18 次，涉及 15 场。从每场景一次晋升至直接改招没有得到跨对手支持。本批冻结版的胜率保留作同池参照。 [主试验逐局统计](benchmark_results/policy-lab/battle-paired-probe-live-audit-v1.json)

两支等预算组共尝试 669 次复核，完成 667 次，另外两次到达复核期限后保留原动作。合计完成 3,782 个配对，使用 7,564 条独立模拟续局。四个采集局面的零预算测试均未返回结果，随后同一工作进程复现对应配对。主试验通过合法动作、开局与时钟核查，候选 Battle P95 为 2.50–3.70 秒。主试验墙钟 **1,617.87 秒**，Python worker 合计 320.66 CPU 秒，另有未计的 Node 开销。 [期限复现](benchmark_results/policy-lab/battle-paired-probe-deadline-v1.json) [完整比赛原始记录](benchmark_results/policy-lab/battle-paired-probe-live-dev8/matches.json)

首个 ABRA 校准和最终 Ace 校准各完成六场。中间一个校准运行期间并行修改了控制台的两份源码，收尾检查检测到指纹改变并拒收该池。两个文件恢复原字节后完成采集与程序锁定的主评测。新的控制台代码在独立加载路径验证，试验完成后按其已验证指纹写入研究工作树。控制台首次运行因父程序已提前登记同一池，被子程序的去重校验拒绝。新四池复跑通过，两个排除批均留在登记。没有使用付费模型。 [排除与独立池](benchmark_results/policy-lab/battle-paired-probe-pool-audit-v1.json)

## 执行动作的终局预测与备选动作的排序

新采集牵涉两支独立外部策略、5,120 场完整比赛和 37,768 个正常战斗位置。从同一玩家的可见轨迹提取第 1／3 回合 HP 与击倒标签。十组端到端续训以独立卡池衡量已执行动作终局的拟合。同宽辅助监督和容量扩大都用新的三对手、同 Draft 和 Preview 的完整换座复核，共 1,008 场。 [训练设计](benchmark_results/policy-lab/horizons-design-v1.json) [战术消融](benchmark_results/policy-lab/horizons-battle-paired-v1.json) [容量整赛](benchmark_results/policy-lab/horizons-capacity-paired-v1.json)

100.79M 的终局预测更准，四档的动作价值在冻结搜索近似备选的独立模拟面板上没有稳定改招收益。源轨迹中的每个局面只观测到教师实际采取的一个动作，估计受教师策略和局势分布影响。下一轮将用同公开局面、同样本对手回复下的合法分支作为监督，再用新卡池和与冻结一致的时钟验证。 [模拟排序](benchmark_results/policy-lab/horizons-transfer-v1/report.json) [Scaling 数据及计算](SCALING_RESEARCH.md#同一真实轨迹上的短期战术与长期价值)

随后在 132 个新开发池交叉生成完整决选菜单的同公开局面动作差。两种宽度和三种目标均完成训练，预测动作差的 MAE 为 0.0977–0.1045，始终预测零差的 MAE 为 0.0956。预登记的模型在 Quicksilver 的独立模拟留出上损失 0.265 pp，当前证据不支持让它接管冻结搜索末端。实际整赛只测了接入链路，冻结冠军继续保留。 [决策门槛](benchmark_results/policy-lab/action-effect-decision-v1.json) [完整接入校准](benchmark_results/policy-lab/action-effect-live-calibration-audit-v1.json)

下一批以新对手留出池复核早段重复性。四次终局相对两次提升模拟选招，优势主要反映基准两次估计高噪声。四次终局的独立留出上的相对冻结动作收益区间仍跨零，增加短控制变量未补足优势。用更高精度的标签继续训练两档模型，配对选招收益没有增加。下一轮可用这些精度较高的标签评估提名或置信度，并用固定整赛预算衡量是否能改善真正的完整比赛。 [分支与模型证据](SCALING_RESEARCH.md#早段联合动作差的抽样精度)

## 两个终局子样本的改招证据

四个对手的完整换座来源赛提供早段合法候选。将训练和留出对手完全分开后，持相同搜索与 11.95M 骨干的双半子样本标签使留出模拟点估计提高到 **+0.918 pp**，区间仍跨零。直接使用不参与评分的模拟子样本触发可在模拟中提高 **+2.542 pp**，适合做离线监督。最强已盲测策略依然是冻结的 Draft、阵容网络和公开信息 Showdown 搜索。 [课题记录](SCALING_RESEARCH.md#早段改招标签的双半样本与容量数据量对照) [新来源单独报告](benchmark_results/policy-lab/early-opportunity-pool-audit-v1.json)

## 双半终局确认的并行比赛对照

按上一批锁定的动作筛选，只在第 1–2 回合检查冻结搜索确认的原招和最多两项合法备选。对同一公开假设、对手回复及续局策略，从同一模拟随机数开始比较各动作。每个情景保留八次完整终局抽样，以每半四次的方向一致性和至少 4 pp 的总动作差作为改招条件。实际比赛仍由原 Showdown 进程推进。共同随机数可在特定建模前提下降低动作差方差，课程玩法的收益以本地配对数据衡量。 [Rollout 共同随机数论文](https://arxiv.org/abs/2605.04732) [研究设计](benchmark_results/policy-lab/early-parallel-design-v2.json)

四个独立的 Showdown 进程分摊终局分支，收齐后按原试验顺序合并；任何未完成或超过截止时间的组都保留原招。原有搜索保留自己的时钟，复核额外上限 1.45 秒，且还受课程单回合和剩余时间银行限制。影子组运行同样的复核并保留原招；每场开发赛独立创建进程组。使用旧开发回放中 12 个两动作局面对完全相同的试验做串并复跑，逐分支结果相等，Windows P95 从 2,462 ms 降到 763 ms，12 个限时调用均完成。回放预检发现 Quicksilver 只有八个旧池，在读取试验结果前将两组各十个的计划修正为各六个。 [串并复跑](benchmark_results/policy-lab/early-parallel-profile-v1.json) [隔离与截止时间实现](pokemon_agent/research_policy/battle_parallel_precision.py)

| 对手 | 原冻结对照 | 同计算影子 | 并行复核执行 |
| --- | ---: | ---: | ---: |
| 公开 Quicksilver | 7/8 | 8/8 | 7/8 |
| Pivot Pressure | 5/8 | 5/8 | 6/8 |
| Champions Lab Search | 8/8 | 8/8 | 8/8 |
| ABRA DODUO | 8/8 | 8/8 | 8/8 |
| 合计 | 28/32 | 29/32 | 29/32 |

主批 16 个新池中，每个对手各四池，三组共 96 场完整 Draft、Preview 和 Battle。裁判逐局核对双方的合法阶段、开局和时钟，无比赛超时或时间银行判负。独立的六场接入校准各组胜 2/2。主批相对影子的配对净差为 **0.00 pp（95% −6.25 至 +6.25）**。候选本身四对手合计为 **90.63%**，95% 配对区间 **81.25%–100%**，保守卡池区间 **54.35%–100%**。Quicksilver 组相对影子少一胜，差值出现在未改招的一场。Pivot Pressure 多一胜，差值出现在改招局。这样的局面计数说明实际作用范围，因果比较仍用预先登记的整组配对。 [逐对手整赛](benchmark_results/policy-lab/early-parallel-full-audit-v1.json) [池核验](benchmark_results/policy-lab/early-parallel-pool-audit-v1.json)

主批执行组 37 次复核完成 35 次，七次触发实际改招，两个内部到期保留原招。影子组完成 36/38 次。两组共完成 **10,368 条**纳入选择计算的终局路径，另有校准的 1,024 条。主批平均每次运行约 0.85 秒，真实 Battle 决策 P95 随对手约在 2.11–3.99 秒。结果未达改招次数、收益、区间和单对手回归的预登记门槛，冻结版本继续作为验收基线。首版审计输出遇到 NumPy 布尔值序列化错误，转换为原生数值后以同一逐局输入重新通过。 [运行记录](benchmark_results/policy-lab/early-parallel-full-audit-v1.json) [复现归档](../../archive/policy-lab-20261127/battle-early-parallel-v51.manifest.json)

## 从公开假设按实录对手回复优化搜索先验

新训练对方可能的两套阵容都由己方公开可见记录重建。每一组候选动作保留完整合法联合菜单，实录只能通过标签进入训练。预登记模型对七项覆盖和概率损失达到门槛后，在完整冻结搜索中将 20% 网络概率与 80% 原先验合并；模拟宽度与原实现一致，后验更新继续使用原始专家分布。影子组完成相同的状态编码、模型和合并步骤后沿用原始回复。 [训练与设备](SCALING_RESEARCH.md#从公开阵容假设学习实录联合回复) [在线隔离代码](pokemon_agent/research_policy/reply_public_runtime.py)

| 对手 | 冻结对照 | 同计算影子 | 执行新回复分布 |
| --- | ---: | ---: | ---: |
| ABRA DODUO | 4/4 | 4/4 | 4/4 |
| Champions Lab Search | 4/4 | 4/4 | 4/4 |
| Pivot Pressure | 4/4 | 4/4 | 4/4 |
| 公开 Quicksilver | 2/2 | 2/2 | 2/2 |
| 合计 | 14/14 | 14/14 | 14/14 |

七个新池共 42 场完整换座，三组的实际 Draft、Preview、开局种子和席位逐场配对，所有对局合法且无比赛时钟或时间银行失败。候选在 117 个公开假设实际应用，75 个假设改变了纳入模拟的回复集合。含局面编码的运行共约 521 ms，单次最高 9.09 ms。整个 Battle 决策 P95 随对手为 1.79–3.17 秒。各组胜率一致，因样本全胜，保守卡池区间 **59.04%–100%** 更能体现样本局限。 [完全配对审计](benchmark_results/policy-lab/reply-public-live-audit-v1.json)

八组具有可比完整日志的同座对局中，五组动作一致，两组最早是己方落子不同，一组最早是对手落子不同。其余六组按既有日志保存规则缺少完整并排轨迹。模型确实改变了部分真实落子，本批未测出胜率变化。后续学习指标需要优先衡量高价值回复对己方动作排序的影响。 [动作差异](benchmark_results/policy-lab/reply-public-live-audit-v1.json) [复现归档](../../archive/policy-lab-20261127/public-reply-training-and-transfer-v52.manifest.json)

### 回复先验改变选招后的实录对照

本批从同一公开观测重建阵容假设，为原搜索先验和 20% 神经混合先验分别保留四项对手回复。两组在回复并集上共享我方四个候选、每分支三份随机种子和相同短局评价。若首三回合中出现选招分歧，先存下两组选择，再将实录对手动作与预测时已存在的合法回复匹配，随后用新种子及两套续局策略比较终局。实际对手动作在选招固定后才进入标注。这个设计借鉴按下游决策衡量预测的研究思想。 [预登记](benchmark_results/policy-lab/reply-leverage-design-v2.json) [Smart “Predict, then Optimize”](https://arxiv.org/abs/1710.08005)

96 个外部留出池提供 384 场 ABRA 与 VGC-Bench 来源赛，产生 51 个早段分歧，其中 49 个能完成公开续局评分。仅在发生分歧的位置，原先验的四项回复覆盖了 21 个实录回复，神经混合先验覆盖 20 个。训练门控在两个留出谱系的续局差点估计均低于零。下一次决策数据采集应优先核对比赛执行器真实候选和实际改招，再标注对应公开分支。 [续局消融](checkpoints/policy-lab/reply-leverage-v1/report.json) [独立留出原始分片](benchmark_results/policy-lab/reply-leverage-held/completed.json)

另取八个新开发池，对同一个已锁定的 11.66M 混合先验完成 48 场完整 Draft、Preview 和 Battle。学习门控停留在回放分析。实际三组按卡池和座位共享 Draft、Preview 和开局种子。 [比赛预登记](benchmark_results/policy-lab/reply-leverage-live-design-v1.json) [逐局审核](benchmark_results/policy-lab/reply-leverage-live-audit-v1.json)

| 对手 | 冻结对照 | 同计算影子 | 执行新回复分布 | 执行组保守 95% 卡池区间 |
| --- | ---: | ---: | ---: | ---: |
| 公开 Quicksilver | 7/8 | 5/8 | 4/8 | 0.63%–99.37% |
| Ace Trainer 本地代码 | 8/8 | 8/8 | 7/8 | 19.41%–100% |
| 合计 | 15/16 | 13/16 | 11/16 | 15.70%–99.68% |

跨两对手的执行组比同计算影子少两胜，配对点差为 −12.50 pp。执行组在 135 个公开假设应用模型，其中 96 个改变模拟回复集合。六组有完整双轨迹，一组一致，两组首个分歧为己方，三组首个分歧为对手，另十组缺少双轨迹。这个采样限制使输局原因无法逐场归因。模型及准备开销合计 658 ms，单次最高 9.02 ms。执行组完整 Battle P95 在公开 Quicksilver 上为 3.35 秒，在 Ace Trainer 上为 1.99 秒。本批不晋级，保持盲测冻结版本。 [整赛分布](benchmark_results/policy-lab/reply-leverage-live-audit-v1.json) [复现归档](../../archive/policy-lab-20261127/reply-decision-leverage-v53.manifest.json)

## 冻结搜索真实决选的同预算回复监督

新采集器从冻结搜索的实际确认阶段捕获己方合法候选和逐假设相对分，并逐场验证第一项就是向 Showdown 提交的动作。源赛完整保留双方的行动记录。按 Showdown 同次请求的批次编号配对，避免把同回合的强制换人错配成同时回复。只在整场结束后将对手实录接到已保存的候选上。源赛先执行完整 Draft、Preview 和 Battle，采集器不改选招。 [采集源码](pokemon_agent/research_policy/live_finalist_capture.py) [新池设计](benchmark_results/policy-lab/live-finalist-design-v2.json)

每个合法匹配的公开假设抽取同一组随机种子，比较真实回复和原搜索分布采样的回复。从同一假设出发，用两种固定续局策略为同一菜单的各个近分备选做终局对照。主要模型对真实回复值和原先验期望值等权训练。门槛只用训练谱系交叉校准，并在进入留出前冻结。另把每个假设及续局策略的四组结果平分，用前两组挑动作、后两组检验其续局收益。该诊断只衡量标签的可重复性。 [标注源码](pokemon_agent/research_policy/live_finalist_labels.py) [独立抽样协议](benchmark_results/policy-lab/live-finalist-signal-design-v1.json)

48 场留出来源赛采用 24 池并覆盖三个不同对手。全假设复核先在菜单内独立重抽并锁定 15 个改招，其中 Pivot Pressure 12 场、公开 Quicksilver 三场。再读取实录和原先验终局标签做配对评分。公开 Quicksilver 的负点差与此前回复覆盖的转移问题一致，下一轮资格赛须逐对手考察收益，保留完整比赛计时和等计算影子。 [详细对照](SCALING_RESEARCH.md#真实决选的监督密度和终局信号) [复现归档](../../archive/policy-lab-20261127/live-finalist-and-reply-supervision-v54.manifest.json)

## 原先验终局复核的限时完整对局

沿用冻结搜索的实际确认候选，在普通行动第 1–5 回合检查分差接近的合法备选。每个参与确认的公开假设，从原回复分布为两种续局策略各抽两次。按共同随机数比较所有备选及原招。终局概率差达到 0.10 才改招，每局最多一次。方案对所有对手使用同一参数。两条隔离的 Showdown 进程并行工作，追加时钟最多 1.45 秒，并为课程回合及 Battle 银行保留安全余量。整批续局完整返回才可执行。 [预登记](benchmark_results/policy-lab/public-terminal-live-design-v1.json) [限时实现](pokemon_agent/research_policy/live_finalist_prior.py)

三组共用每个卡池、席位的 Draft、Preview、起始种子和合法动作校验。影子组运行相同续局，首次支持改招后停止复核并保持原招。完整的双方动作日志记录所有胜负局，便于比较首次分歧发生在哪一边。ABRA 接入校准六场均完成，执行和影子各八次全部在预算内返回，双方都保留原招。 [接入校准](benchmark_results/policy-lab/public-terminal-live-calibration/matches.json)

| 168 场新池主批 | 冻结版 | 等计算影子 | 执行复核 | 执行版保守 95% 卡池区间 |
| --- | ---: | ---: | ---: | ---: |
| 公开 Quicksilver | 11/12 | 8/12 | 11/12 | 35.88%–100% |
| Pivot Pressure | 14/16 | 14/16 | 16/16 | 63.06%–100% |
| Ace Trainer 本地代码 | 15/16 | 15/16 | 16/16 | 63.06%–100% |
| Champions Lab Search | 12/12 | 12/12 | 11/12 | 35.88%–100% |
| 合计 | 52/56 | 49/56 | 54/56 | — |

执行版相对影子的卡池配对增量为 **+8.93 pp**（**0 至 +17.86**），对冻结版为 **+3.57 pp**（**−3.57 至 +10.71**）。Champions Lab 相对影子为 −8.33 pp，低于预登记的 −6.25 pp 单对手下限。合并区间的下界也未超过零。冻结冠军继续作为验收版本。公开 Quicksilver 对照中影子少三胜，但三场真实改招合计只净增一胜，日志也有先从对手行动分歧的场次。 [逐组配对和首个行动分歧](benchmark_results/policy-lab/public-terminal-live-audit-v1.json)

执行版 121 次复核全部完成，2,288 条续局，记录 24 场改招。28 个主批换座池内，整场无回合超时或时间银行判负。每次复核平均 259 ms、最高 730 ms，完整 Battle P95 随对手为 2.08–3.79 秒。方案对所有对手使用同一参数，后续关注跨对手的改招可靠性。 [比赛预算审计](benchmark_results/policy-lab/public-terminal-live-audit-v1.json) [复现归档](../../archive/policy-lab-20261127/public-terminal-qualification-and-scale-v55.manifest.json)

## 对提名动作进行独立终局确认

把原来每个世界、每个续局策略的两次终局拆开。第一次对所有近分候选评分并提名一个备选。第二次只对原招与该备选评分，要求独立比较为正，合计平均至少提高 0.10。两轮共享原有 1.45 秒总上限。限时影子执行同样计算，首个通过的提名触发停止，继续执行冻结落子。 [预登记](benchmark_results/policy-lab/terminal-confirmation-live-design-v1.json) [二阶段实现](pokemon_agent/research_policy/live_finalist_stability.py)

先在 48 场已登记的真实决选来源赛上用两套种子比较。原一次评分的两次重抽分别改 15 和 21 场，二阶段改 7 和 5 场。任一重抽改招的对局中，两套种子选同一时点和动作的分别为 3/26 与 1/10。二阶段的等形状分支预算由 4,840 降至 2,820，节省 **41.7%**。二阶段同一个动作的第二批支持更严格，改变模拟种子后仍存在明显选招波动。 [回放方法与数据](benchmark_results/policy-lab/terminal-confirmation-replay-v1/report.json)

| 156 场新池开发赛 | 二次确认 | 等计算影子 | 冻结版 | 二次确认保守 95% 卡池区间 |
| --- | ---: | ---: | ---: | ---: |
| 公开 Quicksilver | 2/8 | 4/8 | 4/8 | 0%–93.24% |
| Pivot Pressure | 15/16 | 15/16 | 15/16 | 47.35%–100% |
| Ace Trainer 本地代码 | 12/12 | 12/12 | 12/12 | 54.07%–100% |
| Champions Lab Search | 11/16 | 12/16 | 12/16 | 15.70%–99.68% |
| 合计 | 40/52 | 43/52 | 43/52 | — |

四个对手一起计算的三组完整比赛中，执行版对等计算影子 −5.77 pp，95% 卡池配对区间 −13.46 至 0。相对冻结版同为 −5.77 pp，区间 −11.54 至 −1.92。各组逐局匹配 Draft、Preview 和开局种子，实际选招与回放均有日志。公开 Quicksilver 没有触发改招，输赢差伴随原策略轨迹分歧。Champions Lab 的两场改招有一场相对影子丢胜。 [逐局对比](benchmark_results/policy-lab/terminal-confirmation-live-audit-v1.json)

主批 130 次复核全部完成，消耗 1,452 条整局续局，平均追加 **195 ms**，最高 **791 ms**。17 次提名有 10 次在第二批未通过，真实改招七次。全部组在合法和课程时钟核验通过。独立资格赛的收益、改招数和对手下限均未通过，冻结冠军继续承担正式验收。 [资格审计](benchmark_results/policy-lab/terminal-confirmation-live-audit-v1.json)

另以一个新 Pivot Pressure 池完成六场接入校准。11.98M 分布模型在冻结决选中按固定 4 pp 期望增益门槛选招。执行组、模型影子和冻结各为 1/2，执行组有一场实际合法改招，影子组一次建议保持原招。执行和影子各有两次合法菜单无法唯一投影，均由冻结动作接管。六场完整合法并通过时钟核验。后续资格赛需要扩大对手覆盖、计算匹配控制和样本量。 [模型接入审计](benchmark_results/policy-lab/terminal-confirmation-model-calibration-audit-v1.json) [复现归档](../../archive/policy-lab-20261127/terminal-confirmation-and-distribution-v56.manifest.json)

## 对两档分布模型做完整比赛消融

为 11.98M 和 100.82M 分别设置执行组及同模型同预算影子。固定原搜索时长，普通回合 1–5 完成深度二确认后可用 220 ms 做合法动作投影及网络重估。候选的平均和最差搜索分差分别至少为 −0.20 和 −0.40。只有模型预计增益达到 0.04、重验合法并且时钟充足，执行组才可改一次落子。影子在相同条件通过后提交原招并停止后续重估。每个卡池、对手和座次先由参照策略实打 Draft 和 Preview，四个模型条件回放同一合法开局，以相同战斗种子打完 Battle。两档与执行顺序在每四个池间轮换。 [设计与门槛](benchmark_results/policy-lab/distribution-qualification-v57-rerun/design.json) [研究入口](pokemon_agent/research_policy/paired_terminal_distribution_qualification.py)

首次运行用字符串类型的池标识传入模拟器，三组在写出任何有效对局前终止。重跑显式传入整数种子，重新登记 16 个新卡池。已启动的旧登记随运行证据留档，用于排除后续复用。 [作废设计](benchmark_results/policy-lab/distribution-qualification-v57/design.json)

| 对手 | 冻结 | 11.98M 影子 | 11.98M 执行 | 100.82M 影子 | 100.82M 执行 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 公开 Quicksilver | 8/8 | 7/8 | 7/8 | 8/8 | 8/8 |
| Ace Trainer 本地代码版 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| Pivot Pressure | 6/8 | 6/8 | 6/8 | 6/8 | 7/8 |
| Champions Lab Search 课程适配 | 7/8 | 7/8 | 8/8 | 7/8 | 8/8 |
| 合计 | 29/32 | 28/32 | 29/32 | 29/32 | 31/32 |

历史冠军盲测与本轮固定开局的开发资格赛各自用独立卡池。100.82M 执行组的两场净胜出现在 Pivot Pressure 和 Champions Lab，均确实执行了模型替代动作。对同算力影子和冻结的收益各为 **+6.25 pp**，对手分层的卡池配对 95% 区间均为 **0.00 至 +15.63 pp**。按预登记规则，区间下界须严格大于零。11.98M 对影子为 +3.13 pp（−6.25 至 +12.50），对冻结为 0 pp（−6.25 至 +6.25），对公开 Quicksilver 少一胜。100.82M 与 11.98M 的执行点差为 +6.25 pp，分别扣除各自影子走势后为 +3.13 pp（−6.25 至 +12.50）。保留冻结冠军，100.82M 进入更大新池复验的优先候选。 [完整胜率、区间及追踪](benchmark_results/policy-lab/distribution-qualification-v57-rerun/audit.json)

执行组分别实际改招 14 和 11 场，分别推理 80 和 74 次。两档各有四次推理超过模型时限并沿用原招。100.82M 执行组按对手的整段 Battle 决策 P95 为 2.23–3.50 秒。160 场均完成模型合法性和课程时钟核验。最长的公开 Quicksilver 组墙钟 1,202.28 秒。API 调用为零。 [逐局原始结果](benchmark_results/policy-lab/distribution-qualification-v57-rerun/audit.json) [复现归档](../../archive/policy-lab-20261127/paired-terminal-distribution-qualification-v57.manifest.json)

## 锁定 100.82M 的跨对手复验

复验保持上一批的 FP32 权重、候选筛选、最多改招一次及额外 220 ms 时限。四个原有对手继续保留，另外注册 ABRA DODUO 课程版。按对手预分配 36 个独立卡池。每池两座打完各自的冻结、同模型影子、模型执行三个条件，共预登记 216 场。配对分析按对手分层抽取完整卡池，将每池两座放在一起，先前试点单独保留。通过条件包括相对冻结与影子的 95% 增益下界均高于零、每个对手点差至少为 −10 pp、至少八场实际改招。ABRA 与候选训练数据共享算法来源，复验使用独立阵容与种子。 [预登记](benchmark_results/policy-lab/distribution-replication-v58/design.json) [比赛运行入口](pokemon_agent/research_policy/paired_terminal_replication.py)

历史独立两批续局另按换人、防护、只改目标和其他改招分类。沿用原搜索上下界后共有 401 个备选。防护的 74 个备选在两批续局之间的差值噪声为 0.00949，平均信号交叉积约 0.00006，95% 卡池区间跨零。其他改招的 206 个备选平均噪声为 0.00416，信号交叉积 0.00278（95% 区间 0.00043–0.00512）。换人与只改目标的样本较少，区间较宽。这个探索分析可用于规划标签复核深度，相关动作类别的实战收益仍需另测。 [逐类数据及复算代码](benchmark_results/policy-lab/distribution-replication-v58/action-class-reliability.json)

| 对手 | 冻结 | 100.82M 影子 | 100.82M 执行 |
| --- | ---: | ---: | ---: |
| 公开 Quicksilver | 14/16 | 13/16 | 14/16 |
| Ace Trainer 本地代码版 | 11/12 | 11/12 | 8/12 |
| Pivot Pressure | 13/16 | 13/16 | 14/16 |
| Champions Lab Search 课程适配 | 14/16 | 14/16 | 14/16 |
| ABRA DODUO 课程适配 | 12/12 | 12/12 | 12/12 |
| 合计 | 64/72 | 63/72 | 62/72 |

执行组相对冻结 **−2.78 pp**（对手分层卡池配对 95% 区间 **−8.33 至 +2.78**），相对影子 **−1.39 pp**（**−8.33 至 +5.56**）。Ace 的三场胜负差来自两个池，三场都实际改招，第一次动作分歧都是我方。分别改变了 **Dire Claw** 的目标、用 **Icicle Crash** 替换 **Sucker Punch**，以及用 **Hurricane** 替换 **Weather Ball**。Pivot 的净胜也发生在实际改招局。公开 Quicksilver 的三场胜负分歧均发生在执行组未改招的局里，整组相对冻结持平。16 局中有 12 局最先分歧来自对手行动。公开源码的搜索按实时时限提前返回，固定模拟器种子仍容许算力与时钟影响策略分歧。 [完整配对结果](benchmark_results/policy-lab/distribution-replication-v58/audit.json) [胜负变化明细](benchmark_results/policy-lab/distribution-replication-v58/swing-cases.json)

模型执行组推理 163 次，完成实际改招 23 场。16 次推理超过模型时限，沿用原招。216 场都通过合法动作和课程时钟核验。预登记规则中的配对下界与单对手回退门槛均未通过，冻结冠军继续用于验收。 [实战计时与晋级审计](benchmark_results/policy-lab/distribution-replication-v58/audit.json)

另收集 Champions Lab Search 课程适配的 **16 个新训练池、32 场完整源赛**，得到 **172 个真实决选菜单**及 **11,624 条配对模拟续局**。6 个决选因无法唯一投影被排除，完整采集用时 210.81 秒。这 16 池与 36 个复验池及之前账本互斥，作为第三谱系训练数据单独登记。 [采集设计](benchmark_results/policy-lab/distribution-replication-v58/new-label-design.json) [采集结果](benchmark_results/policy-lab/distribution-replication-v58/new-labels/report.json)

## 独立续局策略与随机样本

旧的成对终局标签使用两种组合，双方同时采用基础续局，或同时采用交互续局。新采集把双方续局各自设为独立因素，保留四个交叉组合。每个公开假设及初始对手备选使用四个模拟种子，同一场景里的原招和备选共用种子。前两次用于模拟提名，后两次独立评分。仅采前五回合，每局至多四个菜单，冻结招之外每个菜单最多纳入两个达到原搜索分差要求的合法动作。 [预登记](benchmark_results/policy-lab/crossed-terminal-v59/design.json) [采集实现](pokemon_agent/research_policy/crossed_terminal_labels.py)

| 对手 | 配对标签用途 | 新卡池 | 换座源赛 | 菜单 | 完整模拟续局 |
| --- | --- | ---: | ---: | ---: | ---: |
| ABRA DODUO 课程适配 | 训练 | 12 | 24 | 61 | 8,256 |
| Ace Trainer 本地代码版 | 训练 | 12 | 24 | 47 | 6,368 |
| 公开 Quicksilver | 留出 | 8 | 16 | 36 | 5,248 |
| Champions Lab Search 课程适配 | 留出 | 12 | 24 | 55 | 7,456 |
| 合计 |  | 44 | 88 | 199 | 27,328 |

四组完整源赛均由冻结策略完成。108 个训练菜单与 91 个新留出菜单在卡池和配对标签来源上分开。模型继续使用登记的历史辅助轨迹，其中包括 Champions Lab 和 EZPE，因此此处检验新卡池与配对监督迁移。 [原始数据和卡池审计](benchmark_results/policy-lab/crossed-terminal-v59/pool-audit.json)

100.83M 的两份权重在筛选结束后锁定。完整开发赛另预登记 24 个卡池，在四个对手下分别比较冻结版、混合标签执行与影子、交叉标签执行与影子。原搜索预算保持原样，读完同一确认菜单后最多增加 220 ms。两份网络都按训练时的规则筛到原搜索支持的前两个替代动作，再用四种续局的最低预测和 0.04 门槛做一次合法替换。共享开局、换座及同算力影子来自已验证的完整比赛运行器。 [整赛设计](benchmark_results/policy-lab/crossed-terminal-live-v59/design.json) [比赛选招入口](pokemon_agent/research_policy/crossed_terminal_matches.py)

Champions Lab 首次保存总表时因旧指纹覆盖整个 Python 顶层包，捕捉到无关的 TUI 源码更新并拒绝汇总。六个完整批次当时已写入。恢复 v50 归档中的确切 TUI 文件并暂存新增页面后，重新核对了注册快照全部哈希，以及每局双方席位、开局、合法完整流程与时钟。随后从原批次重建总表，保留按注册至最后一个批次文件时间差估算的墙钟。新 TUI 文件在所有整赛完成后放回独立工作树。 [恢复脚本](benchmark_results/policy-lab/crossed-terminal-live-v59/recover-champions-report.py) [恢复记录及比赛](benchmark_results/policy-lab/crossed-terminal-live-v59/champions/matches.json)

### 四对手完整开发赛

| 对手 | 冻结 | 混合影子 | 混合执行 | 交叉影子 | 交叉执行 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 公开 Quicksilver | 8/12 | 8/12 | 8/12 | 9/12 | 8/12 |
| Ace Trainer 本地代码版 | 11/12 | 11/12 | 10/12 | 11/12 | 11/12 |
| Pivot Pressure | 10/12 | 10/12 | 11/12 | 10/12 | 11/12 |
| Champions Lab Search 课程适配 | 11/12 | 11/12 | 11/12 | 11/12 | 11/12 |
| 合计 | 40/48 | 40/48 | 40/48 | 41/48 | 41/48 |

交叉标签执行 41/48（85.42%，95% 区间 75.00%–93.75%），冻结 40/48、同算力影子 41/48。对手分层且按完整卡池重抽样后，相对冻结 +2.08 pp（95% 区间 −6.25 至 +10.42），相对自身影子 +0.00 pp（95% 区间 −10.42 至 +10.42），交叉相对混合的各自影子调整差 +0.00 pp（95% 区间 −8.33 至 +8.33）。对冻结及影子的两个配对区间下界未通过，各对手退化上限通过，至少八场实际改招通过。未通过完整开发赛门槛，保留冻结冠军。 [完整整赛审计](benchmark_results/policy-lab/crossed-terminal-live-v59/audit.json)

交叉组推理 100 次，在 15 场实际替换招式，4 次超模型时限时沿用原招。在这些场次，相对影子净胜差为 +1 场。公开 Quicksilver 的三场胜负变化均出现在交叉组未改招的场次。完整对局中冻结开局、换座和种子逐局核验，全部 240 场通过课程时钟检查。交叉组全 Battle 决策 P95 按对手为 2216–3480 ms。API 调用零，最终盲测池抽取为零。 [完整整赛审计](benchmark_results/policy-lab/crossed-terminal-live-v59/audit.json)

## 实际策略的配对终局

从冻结冠军执行的真实完整对局读取前五回合中第一个合格的搜索确认菜单。从最多两项合法备选中做均匀抽样。登记抽样概率和完整候选菜单。从同一池与同一开局种子完整重放两次，固定双方 Draft、Preview、变招之前的提交和该回合对手的同时提交。原招组执行原招，备选组只替换我方的一个动作。双方策略在各自视图上执行前段以更新自身状态，变招之后继续实战至终局。训练特征只用我方决策时的原观测、合法候选和公开搜索分，轨迹指纹用于核验重放。 [采集器](pokemon_agent/research_policy/real_terminal_pairs.py) [卡池与预算](benchmark_results/policy-lab/real-terminal-pairs-v60/design.json)

Ace 与 Champions Lab 两个试跑组各跑两个新池、12 场。八个菜单的原招重放胜者与来源赛一致。备选在 Ace 改变一场胜负，另七场胜者相同。两种重放保留了变招回合的双方请求指纹和对手动作。试跑四池从训练和留出剔除并单独封存。 [试跑审计](benchmark_results/policy-lab/real-terminal-pairs-v60-smoke/audit.json) [试跑复现包](../../archive/policy-lab-20261127/real-terminal-pairs-v60-smoke.manifest.json)

正式开发采集另有 72 个预登记池，上限 432 场完整比赛。训练组含 Ace、ABRA 与公开 Quicksilver，留出组含另外的公开 Quicksilver 卡池以及 Champions Lab 与 Pivot。Champions Lab 的历史辅助轨迹已进起点模型，Pivot 与 Ace 同谱系。模型留出中按完整菜单计算提名，只有恰好抽到该备选的对局按抽样概率倒数计入。区间按对手分层和完整换座卡池重抽样。估计适用于登记菜单的一次变招，晋级仍需另开完整对照。 [训练预登记](benchmark_results/policy-lab/real-terminal-pairs-v60/fit-design.json) [离线策略评估参考](https://proceedings.mlr.press/v48/jiang16.html)

前三轮的零改招影子对照另行复核。公开 Quicksilver 的 18 个池上，56 次同开局比较有 **9 次胜者变化**，比例 **16.07%**，分层卡池重采样区间 **8.93%–25.00%**。这九次中八次首先出现对手动作差。Ace、Pivot、Champions Lab 和 ABRA 的 176 次对应比较没有观察到胜者变化，逐招轨迹一致。这个诊断记录现有运行间的自然差异，时间限制是公开 Quicksilver 实现里的一个可验证机制，比较没有单独操纵时限。 [历史对照审计](benchmark_results/policy-lab/real-terminal-pairs-v60/source-shadow-drift.json) [公开搜索实现](https://github.com/abubakarsiddik31/quicksilver-hok/blob/main/pokemon/sim/engine.js)

主批 72 个新池、432 场完成验证。原招和备选合计各胜 **126/144**，池配对差 +0.00 pp（95% 区间 −4.86 至 +4.86）。135 个可用配对里 **12** 个终局分差非零，训练端为 **2/75**。模型消融、计算记录与保存清单见[完整阶段报告](RESEARCH_CHECKPOINT_V60.md)。 [终局配对审计](benchmark_results/policy-lab/real-terminal-pairs-v60/audit.json)
