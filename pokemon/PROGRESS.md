# STAT 161 Pokémon 进度

## Windows 独立研究工作树

- 82.23% 冻结版仍是验收基准，规模研究继续暂停。已有证据、当前优先级和本地恢复方法见 [研发审计](RESEARCH_AUDIT.md)、[七项目标](GOALS.md) 和 [本地研究资产](LOCAL_RESEARCH_ASSETS.md)。
- v60 完成 456 场完整换座，用 75 个训练与 60 个留出真实配对评估 11.98M 和 100.83M 的同预算终局学习。100.83M 相对蒸馏的离线配对估计 +0.00 pp（95% 区间 +0.00 至 +0.00）。保留 82.23% 冻结冠军。Windows Study 核对全部 432 场主批，180 项测试通过。 [完整阶段报告](RESEARCH_CHECKPOINT_V60.md) [复现清单](../../archive/policy-lab-20261127/real-terminal-pairs-v60.manifest.json)
- 68 个新卡池完成 88 场来源赛和 240 场四对手整赛。交叉标签执行 41/48（85.42%，95% 区间 75.00%–93.75%），冻结 40/48、同算力影子 41/48。相对自身影子 +0.00 pp（95% 区间 −10.42 至 +10.42），未通过完整开发赛门槛，保留冻结冠军。两档交叉续局模型完成 4,800 步，100.83M 获得正向的独立模拟增益。Windows Study 页核对了全部 240 场。 [完整整赛审计](benchmark_results/policy-lab/crossed-terminal-live-v59/audit.json) [Scaling](SCALING_RESEARCH.md#学习四个续局条件下的动作收益) [复现归档](../../archive/policy-lab-20261127/crossed-terminal-continuations-v59.manifest.json)
- 36 个新池完成 216 场完整换座复验。100.82M 执行组 62/72，冻结 64/72，影子 63/72。Ace 的三场实际改招胜负反转使候选触发回退。另有 16 个训练池、32 场源赛生成 172 个可用菜单，八次 CUDA 拟合累计 9,600 步。Windows 100.82M 低精度各有一处分歧，当前保留 FP32。171 项测试通过。 [实战](benchmark_results/policy-lab/distribution-replication-v58/audit.json) [Scaling](SCALING_RESEARCH.md#固定卡池与菜单数的对手覆盖消融) [归档](../../archive/policy-lab-20261127/paired-terminal-distribution-replication-v58.manifest.json)
- 16 个新池完成 160 场换座开发赛。100.82M 执行组胜 31/32，冻结版和同算力影子各胜 29/32。+6.25 pp 的配对区间为 0.00 至 +15.63，未晋级。11.98M 执行组 29/32。两档新增数据量对照共 4,800 步，76.8 万次抽样。Windows 120 个菜单完成 CPU/CUDA 核验，外部发现补扫 24 条公开项目，169 项测试通过。 [整赛](benchmark_results/policy-lab/distribution-qualification-v57-rerun/audit.json) [Scaling](SCALING_RESEARCH.md#固定计算量下的训练池覆盖) [归档](../../archive/policy-lab-20261127/paired-terminal-distribution-qualification-v57.manifest.json)
- 本批完成 168 场完整换座。二阶段复核对四对手 40/52，冻结和影子各 43/52。四档两目标各跑 1,200 步，共 153.6 万次抽样。100.82M 分布监督比同宽均值目标在真实菜单的独立续局评分提升 1.89 pp（+0.07 至 +3.91），相对 11.98M 分布版仍未建立容量收益。11.98M 在六场接入校准中实际改招一场。 [整赛](benchmark_results/policy-lab/terminal-confirmation-live-audit-v1.json) [Scaling](SCALING_RESEARCH.md#训练成对动作收益的完整分布) [接入](benchmark_results/policy-lab/terminal-confirmation-model-calibration-audit-v1.json) [归档](../../archive/policy-lab-20261127/terminal-confirmation-and-distribution-v56.manifest.json)
- 本批完成 174 场完整换座。四对手执行组 54/56，冻结版 52/56，等计算影子 49/56。执行对 Ace 与 Pivot 均 16/16，对公开 Quicksilver 11/12、冻结同为 11/12。Champions Lab 少一胜，预登记晋级门槛未通过。四档价值网络完成真实决选迁移，已打包跨设备固定输入。外部发现器实测归并六个 pkmn.ai VGC 项目。 [完整整赛](benchmark_results/policy-lab/public-terminal-live-audit-v1.json) [Scaling](SCALING_RESEARCH.md#四档价值网络在实战决选上的迁移) [归档](../../archive/policy-lab-20261127/public-terminal-qualification-and-scale-v55.manifest.json)
- 本批完成 98 场完整换座，保存 476 份实战决选和 1,817 个双方动作。134 个训练局面和 125 个留出局面成功标注。三种学习目标均未晋级。直接用全部公开假设挑选后以独立续局评分，等权模拟收益 +2.73 pp（+0.20 至 +5.86），主要来自 Pivot Pressure，公开 Quicksilver 的点差为 −1.25 pp。这批实际整赛由冻结版完成。 [源赛](benchmark_results/policy-lab/live-finalist-pool-audit-v1.json) [复核](benchmark_results/policy-lab/live-finalist-public-redraw-v1/report.json) [归档](../../archive/policy-lab-20261127/live-finalist-and-reply-supervision-v54.manifest.json)
- 本批完成 432 场完整换座。11.66M 回复模型对公开 Quicksilver 为 4/8，冻结对照 7/8。对 Ace Trainer 为 7/8，冻结对照 8/8。两对手同计算影子分别为 5/8、8/8。来自动作分歧的 77 条终局训练标签未在 ABRA 和 VGC-Bench 的 96 个留出池取得稳定增益。保留冻结冠军，未开最终盲测。 [整赛](benchmark_results/policy-lab/reply-leverage-live-audit-v1.json) [Scaling](SCALING_RESEARCH.md#回复预测到战术选招的迁移) [归档](../../archive/policy-lab-20261127/reply-decision-leverage-v53.manifest.json)
- 本批完成 3,370 场完整换座，包含 3,328 场来源赛和 42 场独立校准。新 11.66M 网络在 192 个留出池使七项回复覆盖 +4.27 pp（+2.97 至 +5.70），44.50M 同函数扩宽没有改善留出 NLL。模型在实战应用 117 次，三组各赢 14/14。 [Scaling 与训练](SCALING_RESEARCH.md#从公开阵容假设学习实录联合回复) [整赛](benchmark_results/policy-lab/reply-public-live-audit-v1.json) [归档](../../archive/policy-lab-20261127/public-reply-training-and-transfer-v52.manifest.json)
- 本批完成 102 场完整换座。双半确认对 12 个存档局面逐分支保持一致，四进程把 Windows P95 从 2,462 ms 降至 763 ms。四对手开发整赛中，复核执行和同计算影子各 29/32，差为 0.00 pp（−6.25 至 +6.25），冻结冠军保留。已核实 PokéChamp v1.2.0 的 Reg I 双打实现。 [整赛](benchmark_results/policy-lab/early-parallel-full-audit-v1.json) [研究](benchmark_results/policy-lab/external-pokechamp-vgc-review-v1.json) [归档](../../archive/policy-lab-20261127/battle-early-parallel-v51.manifest.json)
- 本批完成 148 场完整比赛，144 场为四个谱系的冻结策略来源赛，另有四场 TUI 回归。早段 36,768 条终局续局中，双半一致筛选在独立模拟上为 +2.542 pp；11.95M 校准模型为 +0.918 pp（−0.385 至 +2.591），未获得候选整赛资格。两档冻结骨干和 16／32／64 训练卡池的对照已完成。 [Scaling 与决策](SCALING_RESEARCH.md#早段改招标签的双半样本与容量数据量对照) [复现归档](../../archive/policy-lab-20261127/battle-early-opportunity-v50.manifest.json)
- 本批完成 126 场完整对局。主批 130 个早段局面产生 34,528 条终局及 27,520 条短模拟；四次相对两次终局的配对选招差 +0.535 pp（+0.108 至 +1.071），属于独立模拟。匹配续训中每情景八次标签未提高选招，保留冻结版。 [预算与训练](SCALING_RESEARCH.md#早段联合动作差的抽样精度) [核验归档](../../archive/policy-lab-20261127/battle-early-precision-v49.manifest.json)
- 本批完成 274 场完整对局，主采集在 1,292 个真实决选局面完成 104,088 条续局。11.95M 与 49.65M 在相同预算比较绝对终局、配对动作差及短期战术差。预登记候选 23 次模拟提议，配对差 −0.009 pp，未通过开发整赛晋级门槛。双半样本发现早段动作信号较明确，保持冻结版本。 [配对研究](SCALING_RESEARCH.md#真实决选菜单的同局面动作差) [核验归档](../../archive/policy-lab-20261127/battle-matched-action-effects-v48.manifest.json)
- 本批完成 6,148 场完整比赛，在 37,768 个新局面上比较 11.95M–100.79M、不同数据量和战术辅助任务。100.79M 的已执行动作终局 Brier 优于 49.65M，另外 432 场容量整赛未取得增益。同宽战术监督的 576 场消融亦未提升整赛。 [学习与算力](SCALING_RESEARCH.md#同一真实轨迹上的短期战术与长期价值) [整赛容量比较](benchmark_results/policy-lab/horizons-capacity-paired-v1.json) [复现归档](../../archive/policy-lab-20261127/battle-horizon-scaling-v47.manifest.json)
- 本批完成 350 场完整比赛和 37,152 条离线配对终局续局。新四对手实验终局复核 48/64、同预算 49/64、冻结 51/64。新采集取得 496 个实际搜索局面，独立模拟中一次抽样几乎持平，均衡两次优于同调用次数的自适应补抽。Windows TUI 通过八场实时计数与双任务复核。 [整赛](benchmark_results/policy-lab/battle-paired-probe-live-audit-v1.json) [预算](SCALING_RESEARCH.md#配对终局标注的预算曲线) [复现归档](../../archive/policy-lab-20261127/paired-terminal-budget-v46.manifest.json)
- 同一条件头另在八个新卡池完成 128 场复核。对公开 Quicksilver 为 12/16，等预算 13/16。对 Pivot Pressure 两组均为 15/16。两批合计 56/64 持平，保留冻结冠军。外部发现器新增谱系汇总，两个同源仓库已实际合并登记。 [复核证据](benchmark_results/policy-lab/battle-finalist-cross-replica-audit-v1.json) [复现归档](../../archive/policy-lab-20261127/conditioned-finalist-replica-v45.manifest.json)
- 本批完成 230 场完整比赛与 96,656 条公开假设终局续局。条件头四对手独立开发对照 29/32，较等预算组多一胜。净增来自公开 Quicksilver。两档骨干的训练、留出和 Windows 延迟已比较。 [整赛证据](benchmark_results/policy-lab/battle-finalist-cross-live-audit-v1.json) [Scaling](SCALING_RESEARCH.md#对手回复条件化与容量) [复现归档](../../archive/policy-lab-20261127/crossed-finalist-replies-v44.manifest.json)
- 本批完成 320 场四对手同开局决选整赛，冻结与等预算合计各为 55/64 和 54/64，两档续训为 52/64 和 49/64。模型直接影响了真实决策，跨对手未建立胜率增益。Windows TUI 双任务运行通过 64 场实跑，停止离线 Testing 测试进程树时 Benchmark 继续。 [决选与整赛](POLICY_LAB_RESEARCH.md#冻结-battle-实际决选菜单的终局监督) [TUI 证据](benchmark_results/policy-lab/console-dual-job-dev32/report.json) [复现归档](../../archive/policy-lab-20261127/frozen-search-finalist-learning-v43.manifest.json)
- 本批完成 3,168 场新池完整换座及 9,408 条续局。11.86M 在完整菜单上用同款 PPO 教师，对 ABRA 多赢九场，对 Champions Lab 和 EZPE 没有同样收益。固定对手后，新 RNG 复跑保留阵容价值，跨对手配置的迁移仍弱。 [Scaling 与整赛](SCALING_RESEARCH.md#训练菜单覆盖与实际-battle-执行器) [本批归档](../../archive/policy-lab-20261127/showdown-menu-and-executor-alignment-v42.manifest.json)
- 本批完成 1,746 场新池完整换座。六假设首批 70/82，冻结 66/82。Ace 与 Pivot Pressure 独立复跑为 38/48，冻结 40/48。两档网络完成 24／48 池、两教师的训练以及 1,344 场外部对照，未建立稳定迁移增益。 [完整整赛](POLICY_LAB_RESEARCH.md#六个公开假设的实际整赛) [Scaling 结果](SCALING_RESEARCH.md#蒸馏冻结-battle-的配对阵容评价) [复现清单](../../archive/policy-lab-20261127/six-worlds-and-frozen-distillation-v41.manifest.json)
- 本批完成 270 场新池换座，对六对手的三组主对照各为 70/84。Showdown 复核的 Quicksilver 净胜出现在相同阵容复跑。冻结执行器与快速执行器的 16 个配对差仅 7 个一致。四至六假设额外覆盖已在新池复核，CPU 与 CUDA 时钟完成实测。 [整赛与执行器比较](POLICY_LAB_RESEARCH.md#用独立-showdown-续局复核原生提案) [本批归档](../../archive/policy-lab-20261127/preview-confirmation-transfer-v40.manifest.json)
- 本批完成 1,732 场完整 Showdown。合批 Preview 在历史 70%、ABRA 和 Champions Lab 的开发配对从 55/72 到 58/72，Quicksilver 各 13/16。相近容量网络结构完成 1,536 场同预算对照。新增 Windows TUI 入口完成实跑。 [合批评测](POLICY_LAB_RESEARCH.md#合批复核与对手首发覆盖) [模型结构](SCALING_RESEARCH.md#相近容量下的阵容角色结构) [本批归档](../../archive/policy-lab-20261127/batched-preview-and-role-scaling-v39.manifest.json)
- 实际 Preview 时钟内的原生配对复核完成 168 场换座 Showdown，三个独立开发对照合计 49/72 → 52/72，公开 Quicksilver 样本持平。另完成 1,536 场四档容量对照和八个归档阵容的 CPU/CUDA 合批终局一致性实测。 [配对结果](POLICY_LAB_RESEARCH.md#比赛时限内的配对终局复核) [四档容量](SCALING_RESEARCH.md#相同配对终局标签的四档宽度) [复现清单](../../archive/policy-lab-20261127/native-preview-and-capacity-v38.manifest.json)
- 同种子配对阵容计划收集 343,954 个原生终局，控制 384 与 1,536 池的监督数据量，两组与锚点完成 1,152 场独立开发整赛。Windows Benchmark TUI 完成胜率和保守区间的实跑验证。 [模型证据](SCALING_RESEARCH.md#配对终局对阵容相对价值的监督) [TUI 实跑](benchmark_results/policy-lab/console-benchmark-evidence-v2.json) [复现清单](../../archive/policy-lab-20261127/paired-lineup-evidence-and-console-v37.manifest.json)
- 固定首发后排复核完成 96 场整赛。两档只更新 Preview 的 11.86M／30.02M 模型合计完成 207,294 场 Rust 终局训练和 2,304 场独立开发整赛，未观察到可靠的跨对手续训收益。两阶段推理完成 64 场 CPU/CUDA 整赛，32 对轨迹一致。 [后排与整赛](POLICY_LAB_RESEARCH.md#固定首发的后排与冻结执行器的阵容学习) [容量曲线](SCALING_RESEARCH.md#固定战斗执行器的阵容学习) [复现清单](../../archive/policy-lab-20261127/preview-reserves-and-neural-scaling-v36.manifest.json)
- 双公开假设前筛完成 96 场同开局对照。相近容量的稠密和双槽分解头完成 4,800 场监督、PPO 和阶段拆分对照。 [开局结果](POLICY_LAB_RESEARCH.md#开局前筛分配) [训练和整赛](SCALING_RESEARCH.md#固定容量下的双槽联合动作头) [复现清单](../../archive/policy-lab-20261127/opening-worlds-and-joint-heads-v35.manifest.json)
- 对手回复先验完成 96 场固定开局整赛。实际外部轨迹采集完成 6,912 场，适配权重另完成四种对手的 3,072 场开发评测。 [回复先验](POLICY_LAB_RESEARCH.md#在公开假设中预测对手的联合回复) [外部交互数据](SCALING_RESEARCH.md#外部策略实际落子与终局加权) [复现清单](../../archive/policy-lab-20261127/entity-opponent-and-external-interactions-v34.manifest.json)
- 11.86M 与平坦网完成 2,880 场续训开发对照。四档容量随后完成 2,304 场整赛，11.86M 与 30.02M 等采样 PPO 完成另外 1,536 场。 [训练和统计](SCALING_RESEARCH.md#同一观测下的按宝可梦分组表示) [结构化归档](../../archive/policy-lab-20261127/entity-policy-and-opening-evidence-v32.manifest.json) [宽度规模归档](../../archive/policy-lab-20261127/entity-width-scaling-v33.manifest.json)


## Windows 70% 目标 · 公开信息战斗搜索

- 一回合 Showdown 搜索在 32 个开发卡池上完成 128 场整赛。对 Ace Trainer 本地代码版 32/64（50.0%，95% 配对区间 35.9%–64.1%），对 Pivot 34/64（53.1%，42.2%–65.6%）。冻结冠军同池分别为 19/64 和 23/64。配对差 +20.3 pp（+4.7 至 +35.9）和 +17.2 pp（+1.6 至 +32.8）。卡池已用于开发，不计入最终盲测。
- 搜索根据公开六人名单和截至当前回合的公开记录构造替补假设，重建后校验己方整个合法联合动作集合。独立模拟种子来自可见记录，研究 worker 与真实对局分进程。更换真实隐藏替补和实际 RNG 的回归测试通过。
- 第一组 128 场搜索对局用时 458.5 秒，Battle P95 为 1.12 秒与 1.09 秒，零非法动作、计时自动代选及银行判负。两回合固定部署试点为 10/16 与 11/16，对照为 6/16 与 8/16。
- 从旧开发卡池重放采集 2,941 条合法对手动作。在 4090 上训练 52,129 参数回复模型用时 2.36 秒，数据生成 15.06 秒。独立卡池验证 Top-8 为 80.2%，战术排序为 68.2%。API 花费 0 美元。
- 同批整赛中，两回合精简版分别为 31/64、30/64。回复模型、两阶段战斗复核和新版 Preview 的组合对 Ace Trainer 为 26/64，对 Pivot 为 41/64（64.1%，95% 配对区间 54.7%–73.4%），分别距 70% 为 29.4 和 5.9 个百分点。组合版对冻结冠军的另一批 24 个新卡池为 34/48（70.8%，60.4%–81.3%），Battle P95 为 1.90 秒。
- 固定选秀和对手阵容后，单独更换 Preview 对 Ace Trainer 从 10/32 到 6/32，对 Pivot 从 15/32 到 8/32。保留冻结 Preview 并在公开假设世界上独立运行对手回复模型的方案分别为 18/32、22/32。每个对手 32 局，结果用于开发选择。
- 公开回复模型的完整比赛在首批开发池为 40/64 和 46/64，在另一批 32 个新池为 40/64 和 47/64。新一批 95% 配对区间为 50.0%–75.0% 和 60.9%–84.4%。Battle P95 为 2.08 秒和 1.83 秒，两批零非法动作和比赛超时。对冻结冠军额外完成 48 局，为 30/48（62.5%，95% 配对区间 47.9%–77.1%）。
- 加入替补后验、按公开已执行动作更新的回复权重、学习到的局面价值。40 个新开发卡池、240 场整赛，对 Ace Trainer 63/80（78.8%，95% 配对区间 70.0%–86.3%），对 Pivot 61/80（76.3%，67.5%–85.0%），对冻结冠军 65/80（81.3%，72.5%–88.8%）。前两组 Battle P95 为 1.85 秒和 1.50 秒。此版锁定后开始抽取 256 个独立卡池进行验收。
- 第一轮封存盲测完成了 1,536 场整赛。Ace Trainer 和 Pivot 都是 349/512（68.2%，95% 配对区间 64.1%–72.1%），各距目标 1.8 pp。冻结冠军为 380/512（74.2%，70.7%–77.7%）。两项目标仍待验证。逐局盲测记录保存在 `benchmark_results/planning-blind-v1/`，后续研究只使用开发池。
- 第二轮候选让本地策略提出合法动作，用 Showdown 筛选，再用独立种子和续局模型复核入围动作。同组开发对照为 67/80 和 63/80，另 64 个新开发池为 98/128 和 97/128。同批对冻结冠军 96/128，对上一代公开一回合搜索 76/128。Battle P95 分别为 2.44、2.41、2.40、2.37 秒。验收版采用冻结选秀及原强制换人策略，锁定后另抽取 256 个盲测卡池。
- 第二轮独立盲测 1,536 局全部完成。Ace Trainer 本地代码版 385/512（75.20%，95% 配对区间 70.70%–79.10%），Pivot 359/512（70.12%，66.21%–74.02%），冻结冠军 409/512（79.88%，76.76%–83.01%）。两项达到 70% 的实测门槛，Pivot 的区间跨过 70%。结果、测试池和锁定指纹保存在 `benchmark_results/planning-blind-v2/`。
- 盲测耗时 66.2 分钟，API 花费 0 美元。对两个目标的 Battle P95 为 2.37 秒和 2.38 秒，搜索分别回退 63/4,390 次和 76/4,486 次，零非法动作、计时自动代选和时间银行判负。53 项单元测试、1,551 条回放和 52 场模拟一致性检查通过。

更新于 2026-11-24。工作目录是 `/Users/ethan/Documents/CourseMaterial/stats 161/final/pokemon`。用户已自行推送现有代码。[GitHub 仓库](https://github.com/Cumuifreer/stats161-finalProject)

## 当前状态

- Python 3.12 的 `.venv`、官方 AltruAgent Starter 和 Node.js 下的 Showdown 0.11.11 已在 Mac 上装好。Official Agent Key 由 Starter 从 `.env` 读取。
- 官方检查已通过，确认认证、分配查询和 Agent 加载都可用。Testing 由仪表板建局，Starter 自动接收并运行。最近的 Testing 采集进程已停止。
- LLM 入口 `pokemon_agent.live:create_llm_agent` 已用 DeepSeek V4 Flash 通过三场官方双席自对弈。阵容预览与战斗均使用战术排序生成候选和本地回退。

## Windows 最新混合策略官方 Testing

- 使用固定 Starter `d94be8c` 和单独的 `pokemon_agent.testing_live` 入口完成 5 场双席自对弈。展开版权重哈希以 `a458a2456836` 开头，60 次 Draft 使用学习型单卡分，79 次 Battle 使用 Joint。10 次 Preview 中 9 次完成阵容搜索，另一次因对手种名只有 `urshifu` 而回退。
- 平台接受全部 149 条动作，`replay` 与五场 `parity` 均通过。最大 MCP 回执时间分别为 Draft 78 ms、Preview 1,672 ms、Battle 125 ms。平台决策时钟显示 Draft 约剩 54 秒、Preview 85 秒、Battle 50 秒，观察到的战斗银行一直是 420 秒。首场的 Windows 子进程因未继承控制端地址连接失败，补齐后重连同局并跑完。
- 官方终局 `returns` 和 Showdown 胜利事件确认玩家 1 胜一场、玩家 2 胜四场。首场原始回放的顶层 winner 索引与终局座位不一致，汇总采用终局。正式 DeepSeek 入口未更改，本批 Testing 未调用任何模型 API。双方动作、回执、运行日志和官方回放保存在 `captures/official-testing-roster-v1/` 与 `captures/official-testing-roster-v1-batch/`。

## Windows 强对手 Draft 反事实训练

- 两边均用冻结强选秀，从同一公开状态对照两个合法选卡。扩充训练用 24,594 局，独立验证用 1,598 局。保留原阵容搜索 Preview 和 Joint Battle。
- 4,672 参数的卡对模型在两个完整盲测上对原最强混合基线分别赢 177/320 和 142/256。合计 319/576，95% 配对区间 52.08%–58.68%，Draft P99 不高于 4.14 ms。
- Attention 提案加 Showdown 复核，对原最强基线赢 151/256，对冻结线性补全赢 147/256。与卡对模型直接交手为 132/256，区间覆盖 50%。原最强基线、正式入口和 DeepSeek 配置保留。 [实验记录](ARCHITECTURE.md#强选秀对抗与反事实训练) · [复现命令](README.md#strong-draft-opponents)

## Windows 强对手预测与 Draft 复核

- 用五种冻结策略收集 2,304 局训练和 544 局验证。比较普通 Attention 和先预测偏离原首选的模型，真实比赛 Benchmark 固定阵容搜索 Preview 与 Joint Battle。
- 当前验证最强的本地候选为 `draft_matchups --method hybrid`。对冻结 `league-pairwise` 的两批独立盲测分别为 145/256 和 158/256，合计 303/512，95% 配对区间 55.08%–63.28%。对旧 Attention + Search 为 161/256，对原学习单卡分为 139/192。
- 新预测器 22,801 参数，95.6 KiB，4090 拟合 3.99 秒。两批 `league-pairwise` 盲测中的 Draft P99 分别为 1.36 和 1.21 秒。预测器对同预算单卡分补全消融为 98/192，下一轮优先学习经复核的改选收益。 [实验记录](ARCHITECTURE.md#强对手选卡预测与整段选秀复核) · [复现命令](README.md#forecasting-strong-draft-opponents)

## Windows 完整 Preview 反事实选卡

- 同池审计了 32 个局面的所有合法牌。两种 Preview 的首选相差 14 次。保留随机数下，完整 Preview 选出的牌在 32 个审计局面上平均高 18.36 个百分点。扩大至四张以外的候选缺乏整体收益证据。
- 在 208 个公开局面上完成 16,196 局完整 Preview 标签和 5,648 局 Tactical 对照。训练了终局胜率模型及 12,161 参数的配对排序模型。首轮排序两批对冻结 `hybrid` 为 274/576，补齐第 2 手后的模型为 313/640。
- 简单扩充为 96/192。缩减复核为 91/192，同场内部模拟减少 53.0%。继续保留冻结 `hybrid`。下一步优先检查最终两手的完整阵容复核。 [实验记录](ARCHITECTURE.md#完整-preview-反事实标签与候选覆盖) · [复现命令](README.md#distilling-counterfactual-draft-outcomes)

## Windows 第 12 手完整 Preview

- 当前最强本地候选为冻结 `hybrid` 加第 12 手完整 Preview 复核。多对手盲测 155/240 对冻结版 147/240，纯 `hybrid` 独立复验 205/384 对 192/384。合计配对增益 +3.37 个百分点，95% 区间 +1.92 至 +4.97。
- 只有拿到第 12 手的席位能被改选。两批 45/312 次改选，保留种子的条件收益 +46.39 个百分点。纯 `hybrid` 复验的 Draft P95/P99 为 3.16/4.38 秒，第 12 手 P95/P99 为 4.72/5.21 秒。
- 4090 训练终局胜率网络及配对排序网络，训练和验证合计 20,336 局完整标签。模型提案复核和纯完整复核的逐场胜负一致。固定 Tactical 的加量对照未取得收益。 [实验记录](ARCHITECTURE.md#第-12-手终局复核与全候选学习) · [复现命令](README.md#final-pick-review-and-learned-proposals)
- 第 11 手另做了 40 个新卡池的离线审计。两种确实会在第 12 手分歧的对手策略，在 16 个局面上给出 5 次不同回应。下一轮重点是基于实际四人阵容学习对候选和对手续选的价值。 [第 11 手试点](ARCHITECTURE.md#第-11-手的对手续选试点)

## Windows 末手候选覆盖与多回应复核

- 当前最强本地策略仍是冻结 `hybrid` 加第 12 手两候选完整 Preview。同一预算上限下，240 局盲测中冠军 137 胜，四张和全合法均 132 胜，模型辅助四张 133 胜，模型直接改选 122 胜。
- 保留冠军的复核深度，只让模型提名一张备选。对冠军的另 256 局换座盲测为 127 胜，配对差 −0.39 个百分点，95% 区间 −2.73 至 +1.95。两个策略实际使用的复核模拟数相同。
- 第 11 手的 192 局盲测中，冠军 105 胜、纯搜索 107 胜、模型辅助搜索 105 胜。新增完整终局标签 18,996 局，计入内层发起 94,862 局。RTX 4090 训练了 25,153 和 12,161 参数的配对排序模型。 [实验记录](ARCHITECTURE.md#同预算末手候选覆盖与第-11-手模型) · [复现命令](README.md#late-draft-candidate-coverage-under-a-fixed-budget)

## Windows 固定卡池组合枚举与 Preview

- 枚举 1,098 个合法双卡组和 15,946 个合法三卡组。已有选秀记录覆盖了全部 48 张卡和所有合法双卡、三卡组。实际上场的四卡组覆盖为 28,729/165,240，合法首发仍缺 232 对。
- 288 个训练卡池和 96 个验证卡池共生成 28,256 局完整标签。两份 26,690 参数的 RTX 4090 模型使用均匀和分层采样，保持每场五候选 Preview 复核。分层补到更多稀有组合，盲测未超过均匀版。
- 均匀版在两批独立盲测分别赢 191/320 和 200/384，冻结冠军分别为 187/320 和 192/384。单独复验的 95% 区间含零。三个定向复核组合亦无正向终局结果。冻结冠军继续保留，均匀版作为后续 Preview 学习候选。 [实验记录](ARCHITECTURE.md#固定卡池的组合枚举与阵容监督) · [复现命令](README.md#fixed-card-combination-coverage-and-preview-learning)

## Windows Preview 主动采样

- 新训练和验证合计 31,828 局完整终局。主动和均匀训练各用 15,840 局，网络均为 72,579 参数。两组采用不同的第五项候选采样方式，权重在 RTX 4090 拟合并通过 CPU/CUDA 重载。
- 两批共 608 局独立换座盲测，冻结冠军 331 胜、冻结旧均匀 331 胜、简单 Tactical 332 胜、同网络新均匀 337 胜、主动版 338 胜。主动对冠军 +1.15 个百分点，95% 区间 −0.66 至 +2.96，对同网络均匀 +0.16 个百分点。
- 主动模型提名 462 次，41 个新提案成为最终阵容，实际改选 68 次。另用六组种子复核全部改选，整体条件收益 +4.17 个百分点，区间包含零。停止本路线的 Preview 调参，继续保留冠军和旧均匀研究候选。 [实验记录](ARCHITECTURE.md#第五个-preview-候选的主动采样) · [复现命令](README.md#active-sampling-for-the-fifth-preview-candidate)
- 前中期 Draft 转向试点用 32 个新卡池比较两种强对手续选，完成 2,560 局反事实终局。跨对手选卡在保留种子上的终局差为 +11.72 个百分点，95% 区间 +3.91 至 +20.70。按对手类型定制选卡尚无额外增益。 [实验记录](ARCHITECTURE.md#前中期-draft-转向试点)

## Windows 混合强对手的中段 Draft 价值

- 60 个新审计卡池覆盖第 1–10 手及三种强前缀。第 5–10 手在保留种子上的局部收益 +26.16 个百分点，完全留出的第三种续选中为 +20.14 个百分点。第 1–4 手接近零。训练和验证覆盖第 1–10 手，连同审计合计 25,920 局完整终局。
- 42,753 参数的 Attention 排序模型在两批独立盲测为 157/240 和 122/240，冻结冠军为 151/240 和 120/240。合计配对增益 +1.67 个百分点，95% 区间 −1.04 至 +4.38。相对相同复核预算的纯搜索为 +1.25 个百分点，仍未确认独立收益。
- 冻结冠军继续保留。诊断发现原两条预测在 106/120 个中段局面给出同一组对手余选。将两条路径改为不同冻结策略的合法逐手补全后，相同余选降到 19/120，下一轮用新配对对局检验完整收益。 [实验记录](ARCHITECTURE.md#强对手混合下的前中期-draft-长期价值) · [复现命令](README.md#mid-draft-value-against-a-mixed-league)

## Windows 逐手续选、终局校准与 Battle 开局

- 逐手续选的两个冻结对手补全减少了重复。首批 160 局对冠军对照 91 胜，逐手加冻结提案 100 胜，逐手加旧神经提案 99 胜。第二批 200 局分别为 119、118、116。补足旧补全随机数的相近消耗组为 120/200。逐手版本尚未稳定超过冠军。
- 6,564 局终局供 RTX 4090 学习补全后价值残差。零新增模拟时，冻结卡对 122/200，新价值 117/200。模拟通过后用新价值否决从 116/200 到 118/200，区间包含零。保留权重作复现，停止扩大该路线。
- 冻结阵容的两批 Battle 审计用 120 个局面、5,760 局终局，保留种子上的局部增益 +5.42 个百分点。用这些标签训练 15,297 参数的首回合模型。两批完整对照为 100/160 和 118/200，冻结冠军为 96/160 和 119/200。模型共改招 27 次，合计 +0.83 个百分点，95% 区间 −0.83 至 +2.50。保持冠军，优先补采跨对手风格的高价值开局分歧。 [实验记录](ARCHITECTURE.md#逐手续选复核与终局价值校准) · [复现命令](README.md#legal-continuation-replay-and-terminal-value-calibration)

## Windows Battle 首回合主动采样

- 240 个新卡池筛选并得到 8,316 局终局标签。主动采样增加了旧模型与 Joint 分歧的开局。RTX 4090 等标签预算拟合两个 15,297 参数模型，每份权重 63.6 KiB，通过 CPU 重载。
- 两批换座盲测共 384 局。冻结冠军与主动组均为 214 胜，均匀组与旧首回合网络均为 213 胜。主动组只改招七次，与冠军的净差为 0.00 pp，95% 区间 −0.78 至 +0.78。保留冠军，结束这轮重训。下一项优先验证首回合换人的局部价值。 [实验记录](ARCHITECTURE.md#battle-首回合主动采样) · [复现命令](README.md#active-sampling-for-battle-openings)

## Windows 全回合 Battle Policy 与终局价值

- 1,200 个独立训练卡池、9,147 次多选决策、58,788 个终局分支。第二轮包括 273 场冻结快照双边自对弈。4090 训练 17,955 参数池化模型、646,275 参数注意力模型和 818,435 参数历史模型。完整 Battle 推理沿用合法联合候选。
- 两批共 384 局换座盲测。冠军 214 胜，首批大网 208 胜，扩量大网和扩量历史大网各 207 胜，纯 Q 为 157 胜。扩量改善了开发集价值校准，混合对手整局收益尚未超过冠军。
- 扩充候选的局部审计在等候选数和种子预算下，对保留种子增益 +3.13 pp，对留出 Tactical 增益 +3.99 pp。优先验证更具多样性的联合动作菜单，并学习各动作相对原首选的长期优势。 [实验记录](ARCHITECTURE.md#全回合-battle-policy-与终局价值) · [复现命令](README.md#full-battle-policy-and-value-learning)

## Windows 冻结冠军实力基准

- 512 个新卡池，1,472 场完整换座对局。随机 573/576，保守单侧 95% 胜率下界 97.33%。简单规则 247/256，Tactical 239/256。
- 对 Ace Trainer `b74574a` 本地代码、防守换人变体 Pivot 分别为 70/192 和 73/192。固定选秀和阵容，只换对方 Battle 为 Joint 后升至 106/192、103/192。Battle 是本批相对外部强对手最大的差距。
- 官方 Testing 页面仍支持开放 Pokémon 席位，查看时无可加入的 Pokémon 对局。 [实验记录](ARCHITECTURE.md#冻结冠军完整实力基准) · [复现命令](README.md#frozen-champion-strength-benchmark)

## Windows 选秀与全流程学习

- 当前最佳离线配置为扩展单卡分选秀 + 冻结阵容回放 + Joint。五类对手的独立配对盲测为 561/640，旧混合策略为 388/640，提升 +27.03 个百分点。直接对旧混合策略为 113/128，在 52 个公开 Testing 选秀池上本地复核为 84/104。
- 共生成 25,344 局训练和验证数据。扩展模型为 44,929 参数，权重与 CPU/CUDA 验证样本保存在 `checkpoints/roster-v1/expanded/`。神经规划版本也超过旧对照，直接与单卡分交手的差异尚不可靠。 [复现命令](README.md#learning-draft-and-preview-values) · [完整记录](ARCHITECTURE.md#draftpreviewbattle-联合实验)
- DeepSeek 教师的 12 个公开难局与 960 局答案验证已在本地生成。正式 Joint + DeepSeek 保留，未调用 API。

## Windows 自主研发实验的原阵容基线

- 新的最佳离线策略在公开阵容预览运行 Showdown 回放，战斗使用 Joint。两组独立配对盲测相对原 Joint 的平均收益分别为 +4.43 和 +3.91 个百分点，各自的 95% 区间都在零以上。直接对 Joint 合计 146/256。 [复现命令](README.md#bounded-research-experiments)
- 站位评分在开发集领先，在 `170001` 盲测未复现。终局改选网络完成 1,920 局数据采集和 CUDA 拟合，保留集验证未达到进入扩大训练的要求。 [实验记录](ARCHITECTURE.md#自主研发实验)
- 本轮正式入口保持 Joint + DeepSeek。离线报告位于 `benchmark_results/lineup-v1.json` 和 `benchmark_results/lineup-v1-confirmation.json`。

## Windows PPO v2

- 统一 BC 和 PPO 的 Tactical 候选支持。独立诊断的同权重 `history-hard` 对 Joint 从 41/128 到 53/128。BC v1 在 1,006 个非强制诊断局面中从未将候选外动作排首位，限制候选后仍为 50/128。
- 两种对手池各完成 256 局和四轮 CUDA 更新。盲测中 BC 为 325/768，递增历史组第 4 轮为 326/768，常量历史组第 4 轮为 335/768。相对 BC 的配对区间都跨零。本轮停在短训练，正式入口继续使用 Joint + DeepSeek。 [实验记录](ARCHITECTURE.md#ppo-v2-短训练与盲测)
- 模型在 `checkpoints/ppo-v2/`。详细诊断与盲测在 `benchmark_results/ppo-v2-action-audit.json` 和 `benchmark_results/ppo-v2.json`。预留的 `170001–170064` 后来用于站位评分盲测。

## Windows Search v2 与 PPO v1

- Search v2 可从公开事件恢复 Tailwind、Trick Room 和天气计时。保留集覆盖率为 12.55%。对 Joint 直接交手为 64/128，五种对手的平均得分差为 +1.09 个百分点，95% 区间跨零。Search 实验冻结，Joint 继续作为基线。
- PPO v1 完成六轮 CUDA 更新、576 局并行采样和 checkpoint 恢复。保留集对 Joint 为 34/128，五对手合计 206/640。当前 Windows CPU 与 CUDA 的便携输出验证通过，正式比赛继续使用 Joint + DeepSeek。 [训练结果](ARCHITECTURE.md#policyvalue-ppo-v1) · [复现命令](README.md#battle-ppo)
- 本轮回归覆盖 28 项测试、1,551 条动作回放及 52 局对照，无差异。最终权重在 `checkpoints/ppo-v1/step-0006/`。配对明细在 `benchmark_results/search-v2.json` 和 `benchmark_results/ppo-v1.json`。

## Windows Battle BC v1

RTX 4090 已通过 PyTorch 2.10.0 + CUDA 12.8 的实际矩阵乘法和训练。Showdown
单进程 Joint 对 Tactical 跑完 200 局，吞吐 34.34 局／秒。训练用 160 个池与
320 个完整对局。保留 100 个不同池与 200 个完整对局。两边的种子和卡池交集均为零。
只取 Joint 的战斗动作作为标签。2,656 个非强制训练决策跑完 12 轮用时 1.123 秒，
约 28,387 决策／秒。保留集 1,760 个非强制决策的 Top‑1 为 53.98%，Top‑3 为 88.01%。

同一保留种子从 92001 起，每个对手跑 100 个换位对。BC 和 Joint 分别打每一组。

| 对手 | BC 胜场 | Joint 对照胜场 | BC 战斗决策 Windows CPU P95 |
| --- | ---: | ---: | ---: |
| Joint | 76/200 | 100/200 | 1.90 ms |
| Tactical | 89/200 | 120/200 | 1.93 ms |
| Pivot | 74/200 | 93/200 | 1.96 ms |
| Pivot-base | 70/200 | 88/200 | 1.96 ms |

BC 的 7,517 次基准战斗决策零非法动作。823 个官方战斗快照的离线推理也均合法。
26,049 个参数的 CPU 权重文件为 107,639 字节。模型、配置、测试样本和报告在
`checkpoints/bc-v1/`。6 个样本在 Windows CPU 和 CUDA 重载后选招一致，CUDA 最大
logit 误差为 3.82e-6。Mac CPU／MPS 和 BC 的线上实战胜率待实测。暂缓 PPO，先补齐
Joint 会用到的公开队伍与回合历史特征，再做同池同种子的监督对照。

## Windows Battle BC v2

三组小规模 CUDA 消融与一组 v1 同权重候选限制已完成。冻结套件从 96001 起用
64 个独立选秀池，打 Joint、Tactical、Pivot、Pivot-base 与此前未参与训练的
Tactical-calibrated。六组策略总计 3,840 局。v1 和 v1 候选限制均为 277/640，
历史硬标签 283/640，排序蒸馏 284/640，Joint 为 329/640。蒸馏相对 v1 的改善区间跨零，
对 Pivot 有较大劣势。Joint 和原 LLM 入口继续作为比赛候选。

Showdown 32 局、401 个中盘恢复检查点通过。两种后排不同的测试赛在第二回合出现同一个
己方观察和不同的对手合法换人。这限定了真实对局的搜索必须依赖公开信息构造多个假设世界。
代码对比、消融、复跑命令及下一个原型见 [ARCHITECTURE.md](ARCHITECTURE.md)。

## Windows Showdown Search v1

使用本局公开协议事件与己方请求在独立 Showdown 进程重建后盘，在己方合法联合动作
完全一致后，比较最高 36 个一回合分支。冻结的 64 个池与五个对手各跑 128 局，
Joint 对照为 329/640，加入 Search 为 333/640。配对差 +0.63 个百分点，95% 区间
−0.16 至 +1.88。6 局转胜、2 局转负。搜索覆盖 331/6,041 次战斗决策，89 次改选。
暂无切换正式策略或扩大训练的实战依据。详见 [ARCHITECTURE.md](ARCHITECTURE.md#showdown-一回合搜索实测)。

## Ace Trainer 战斗基准

本地 `bench --right pivot --ace-trainer CHECKOUT --battle-only` 接入 Ace Trainer
`b74574a` 的原版战斗策略。选秀与预览固定，对局按同池、同种子换边。
95% 区间以完整的换边对为单位做 bootstrap。

| 卡池与种子 | tactical 对 pivot | 胜率（95% 区间） | 战斗决策 P95（tactical / pivot） |
| --- | ---: | ---: | ---: |
| 52 个 Testing 池，49001 起 | 33–71 | 31.7%（24.0%–39.4%） | 0.19 / 4.14 ms |
| 已核对 48 卡表抽样，52001 起 | 231–369 | 38.5%（35.0%–42.0%） | 0.17 / 3.91 ms |

704 场均完成，零执行错误、计时自动代选和判负。两组中 `pivot` 分别用了
1 次和 6 次合法默认动作。首组同种子的 `tactical` 自对弈为 52–52。
耗时为本地决策，未经过 MCP 或模型 API。复跑命令见 [README.md](README.md#ace-trainer-benchmark-opponent)。

## 消融、败局复盘与伤害校准

`pivot-base` 保留 Ace Trainer 同一套战斗计算、记忆和默认候选选择，关闭风格
对基础动作的改写。基础策略仍可选换人或 Protect。下表用相同池、种子和席位
比较当前 `tactical` 的结果。区间以同种子的完整换边对为单位重采样。

| 样本 | 对 pivot | 对 pivot-base | 胜率差（95% 区间，百分点） |
| --- | ---: | ---: | ---: |
| 52 个实测池，49001 起 | 33/104 | 39/104 | +5.8（−2.9 至 +14.4） |
| 卡表抽样，52001 起 | 231/600 | 233/600 | +0.3（−3.5 至 +4.0） |

从 56001 起的败局每场取一个回合，按对手主动换人、实际使用 Protect、
我方出手前被击倒各取 12 个。固定本回合对手实际提交的动作，后续双方用
`tactical` 打完。每回合比较旧前六和若干额外合法动作，先用 4 组共同随机种子
挑候选，再用独立的 12 组共同种子确认。11/36 个回合里，前六内的替代动作比
实走多赢至少 3 次。2/36 个回合里，抽测的前六外动作比实走及前六内受测最佳动作
都多赢至少 3 次。两项计数有 1 个回合重合。这一结果取决于所选回合、对手首步
和后续续局策略。

`tactical-calibrated` 直接使用 Showdown 计算固定卡的未加成能力值，在同一
动作评分中加上部分天气、墙和道具伤害修正。48 张卡和一张自定义等级、IV
组合均与实际 Showdown 宝可梦数值一致。新旧策略使用同一批对局对照。

| 保留对照，64001 起 | 旧 tactical | 校准版 | 胜率差（95% 区间，百分点） |
| --- | ---: | ---: | ---: |
| 对 pivot | 256/600 | 254/600 | −0.3（−3.7 至 +2.8） |
| 对冻结 tactical | 300/600 | 315/600 | +2.5（0.0 至 +5.0） |

在校准版上增加出手前击倒风险降权，种子 66001 起对 `pivot` 从 252/600 到
254/600（+0.3 个百分点，95% 区间 −2.8 至 +3.3），对冻结 `tactical` 从
304/600 到 311/600（+1.2 个百分点，区间 −2.0 至 +4.2）。该降权属于
离线试验。各组无执行错误、超时代选或判负，左侧本地战斗决策 P95 在
0.18–0.20 ms。强对手的本地胜率增益仍待确认，付费 LLM 对照未启动。

## 固定六个候选的联合动作重排

`joint` 保留现有战斗候选，以公开预览、当前已揭示状态和固定卡资料推测
最高威胁的双槽攻击、可用 Protect，以及一名可能带入且尚未露面的换入者。
预测考虑先手击倒后招式无法执行、Protect、换人和控速的联动。使用粗略的
伤害均值，重复 Protect 近似为三分之一的挡伤概率。后排的实际选择只由
Showdown 持有。该策略是离线 Benchmark 模式。

在种子 73001 起的 24 个新败局回合，选招发生变化后分别取对手攻击、
Protect 和主动换人各 8 回合。复现局面并固定对手当回合的实际提交，逐个
测试原有候选，使用 8 个共同随机种子，后续双方固定用 `tactical`。新旧首选
分别赢 70/192 和 57/192 次续局。按抽样续局的胜率比较候选对，新排序
120/218 对方向一致，旧排序为 108/218。24 个回合中，新首选占优 11 个，
持平 7 个，落后 6 个。这个诊断专门抽取已改选的败局回合。

| 固定对手，种子 76001 起 | 旧 tactical | joint | 胜率差（95% 配对区间，百分点） |
| --- | ---: | ---: | ---: |
| pivot | 259/600 | 284/600 | +4.2（+0.3 至 +8.3） |
| pivot-base | 244/600 | 286/600 | +7.0（+2.7 至 +11.3） |
| 冻结 tactical | 300/600 | 351/600 | +8.5（+5.2 至 +12.0） |

以上六组无执行错误、超时代选或判负。重排战斗决策 P95 约 0.62 ms，
旧策略约 0.20 ms。两种本地策略均无回退。`pivot` 在旧策略组和重排组
分别用 11 次和 6 次合法默认动作，`pivot-base` 分别用 2 次和 16 次。
52 个本届实测池配种子 77001 起，打 `pivot` 从
41/104 到 49/104（+7.7 个百分点，95% 配对区间 −4.8 至 +19.2）。

DeepSeek V4 Flash 的威胁摘要 A/B 用种子 79001 起，分别对同一 `pivot`
打 12 局。两组对同一个局面使用相同的候选 ID、顺序和回退，摘要组额外收到
预测的出手顺序、击倒风险和最危险的受测回复。

| A/B 组 | 胜–负 | 模型选择 | 回退 | 本地战斗决策 P95 |
| --- | ---: | ---: | ---: | ---: |
| 原提示 | 2–10 | 88 | 1 | 1.31 s |
| 带威胁摘要 | 5–7 | 100 | 0 | 1.33 s |

两组零执行错误、超时代选或判负。在相同的 12 个对局配置上，本地 `joint` 为 7–5。
摘要结果来自六个换边对，仍需更大样本以及官方 Testing 才能用于实战评估。
全部 16 项单元测试、1,551 条决策 `replay` 和 52 场开局 `parity` 通过。
复跑命令见 [README.md](README.md#ace-trainer-benchmark-opponent)。

## 阵容预览和替补视图

- 固定选秀和战斗策略。只改「带 4、首发 2」后，保留种子 42101 起为 383–217（63.8%），51 个实测池和种子 43101 起为 65–37（63.7%）。新预览决策 P95 为 1.45–1.47 ms，两组错误、超时和判负均为 0。
- 线上自对弈的 16 条战斗决策中，11 条带有合法替补详情，确认 HP 和招式可用。状态仅在 API 有值时带入。两席首回合的替补信息均与本地一致。该场 30 个动作含 28 个模型决策、1 个强制动作和 1 个预览回退。[官方回放](https://platform.altruagent-game.com/replay/0ba9cb01-1598-4dc6-bc4b-bd31d9dd9b8d)
- DeepSeek 配对对照用种子 44101–44106。同模型、同候选，收到替补信息的一方为 7–5，观察到 0 次回退，对照方回退 5 次。49 个败局分支固定这一回合的对手动作，后续双方都用战术排序。改成本地首选有 6 个翻盘，保留模型动作有 3 个更好，40 个胜负相同。6 个局部翻盘中 4 个遇到对手换人。
- 一回合搜索原型根据公开预览及战斗揭示生成换人与 Protect 假设。保守版在种子 47001–47120 对两种对手的胜场都与本地首选相同。在种子 48001–48160，提高较差分支的权重后，对战术首选对手从 160/320 升到 166/320，对偶尔选其他战术候选的对手从 173/320 降到 170/320。两版搜索均为离线实验。

## 战斗排序和 LLM

新排序用 Showdown 的公开图鉴数据估算伤害与出手顺序，在最多六个候选里保留可用的 Protect、换人和控速。对照实验固定双方选秀和阵容策略，使用同池同种子换边。

| 本地对照 | 新方案战绩 |
| --- | ---: |
| 新排序首选对旧启发式，49 个实测池，种子 28201 起 | 70–28 |
| 新排序首选对旧启发式，300 个保留种子，种子 31001 起 | 442–158 |
| DeepSeek 选新候选对同模型选旧候选，种子 28101 起 | 9–1 |
| DeepSeek 选新候选对新排序首选，同一组种子 | 4–6 |

上述基准的执行错误、回退和超时均为 0。两场官方 Testing 共 57 个动作，53 个由模型选出、3 个为唯一合法动作、1 个选秀动作回退。26 个模型战斗动作有 18 个不同于本地首选。SDK 确认收到全部 57 个动作。从决策回调开始到 MCP 回执，战斗 P95 为 1.42 秒，单席单场累计 5.20–7.69 秒。Testing 的时间银行字段始终显示 420 秒，正式比赛的实际扣减待验证。[第一场回放](https://platform.altruagent-game.com/replay/ddba2a30-4fb6-4f40-b1d3-43da6eaac7ac) · [第二场回放](https://platform.altruagent-game.com/replay/0feb6360-bbe8-490b-a3ee-220e16cb2df6)

全部 52 场的 1,551 条决策通过 `replay`，52 场首回合前的状态和动作通过 `parity`，13 项单元测试通过。

## 历史卡池验证

首批 49 场双席自对弈覆盖 49 个不同的 18 卡选秀池。每张历史卡至少出现一次。`catalog` 核对了全部 48 张的物种、道具、特性、性格、等级、EV、IV 和招式。

最后补齐的 Talonflame 在最后一批 20 场中出现了 3 次，均为 Sharp Beak、Gale Wings，招式为 Tailwind、Brave Bird、Taunt、Protect。[Talonflame 实战样本](captures/0f30c8314e0b4feeb0214ecd1ddcde55.jsonl)

| 验证 | 结果 |
| --- | --- |
| [JSONL 回放](captures/) | 98 份，1,464 条决策通过 `replay`，含 588 次选秀、98 次阵容选择、778 次战斗决策 |
| 本地与官方对照 | `parity` 通过全部 49 场，覆盖 588 次选秀、98 次阵容选择、98 次首回合决定，相关状态、合法动作集合和招式元数据一致 |
| 本地单元测试 | 8 项通过 |
| 实测选秀池配对基准 | 49 个池各跑一对，同种子换边，启发式对随机 93 胜 5 负，胜率 94.9%，启发式决策 P95 为 0.54 ms |
| 历史卡表配对基准 | 500 对、1,000 局，启发式对随机 885 胜 115 负，胜率 88.5%，启发式决策 P95 为 0.50 ms |

两组基准均无运行错误、自动代选或时间银行判负。基准耗时不含 MCP，完整的随机战斗过程没有逐回合对照。详情和复现命令见 [README.md](README.md)。

## 后续工作

1. 用更多对手评估 LLM 选择，尤其是对手换人时的候选和对手动作预测。
2. 用保留池子验证更好的对手预测能否提升浅层搜索，再用更强策略的动作尝试 BC 和 PPO。实验与设备分工见 [DECISIONS.md](DECISIONS.md)。
