# Pokémon Agent 研发目标

当前研究在 Windows 独立工作树运行。验收基线为 82.23% 冻结冠军。 [冠军归档](../../archive/frozen-82.23/full-tested-archive.zip) [保存清单](../../archive/manifest.json) [研究记录](POLICY_LAB_RESEARCH.md)

## 状态与验收

2026-11-28 审计后，优先并行推进目标 1、6、5 的独立验收和目标 3 的 API 协作，目标 2、4 同步做跨平台验证。目标 7 的扩大训练待有效标签、等预算归因及完整比赛门槛通过。已核对冻结冠军、近期权重、可恢复工作副本和磁盘盘点。 [研发审计与门槛](RESEARCH_AUDIT.md)

v60 已完成，计算去向、当前强度和下一阶段的资源建议见[完整阶段报告](RESEARCH_CHECKPOINT_V60.md)。

| Goal | 状态 | 已交付的证据 | 验收与下一步 |
| --- | --- | --- | --- |
| 1 · 完整比赛胜率 | 两档均未晋级，保留冻结冠军 | 冻结版的公开 Quicksilver 盲测 421/512（82.23%，95% 卡池配对区间 78.71%–85.55%）。v60 真实终局主批 432 场，原招和抽样备选均为 126/144，配对差 +0.00 pp（95% 区间 −4.86 至 +4.86）。 [终局配对审计](benchmark_results/policy-lab/real-terminal-pairs-v60/audit.json) [历史泛化](../../archive/frozen-82.23/generalization.json) | 距 85% 还有 2.77 pp。下一批计划待阶段报告后决定。 |
| 2 · 千万参数网络与 Mac 推理 | 已比较约 12M、30M、50M、100M，M4 Pro 待测 | Windows 的 100.83M FP32 权重约 384.62 MiB，120 个菜单 CPU／CUDA 动作一致，前向 P95 40.83／2.37 ms。v60 新权重及配置已另存。 [Windows 设备对照](benchmark_results/policy-lab/crossed-terminal-v59/profile-parity.json) | M4 Pro 需测 CPU／MPS、整赛时钟与内存。 |
| 3 · Jev、DeepSeek、网络与 Showdown | 既有 API 全链路已实测，v60 隔离本地贡献 | 历史相同对照分别为 Jev 22/24 对 22/24、Flash 21/24 对 22/24、Pro 10/16 对 13/16。v60 不含 API，成本 0 美元。 [历史实际使用](POLICY_LAB_RESEARCH.md#jev-与-deepseek) | 增强对手和本方组合均待更充分验证。 |
| 4 · 跨平台 Testing TUI | Windows 日常本地流程与六组研究显示核验 | 现有流程覆盖 Agent 选择、Testing 与 Benchmark、状态、日志、模型及 API 用量。Study 页核对 v60 的 432 场，180 项测试通过。 [用法](TESTING_CONSOLE.md) [最终界面](benchmark_results/policy-lab/real-terminal-pairs-v60/console-study-final.json) | macOS 和分配到真实 Testing 席位后的联机复验待做。 |
| 5 · Quicksilver 与 VGC 技术研究 | 量化了公开 Quicksilver 的自然波动 | 三轮零改招影子对照有 9/56 次胜者变化，其余四类对手 0/176。v60 通过固定双方早期提交、检查实时请求和读取配对真终局缩小混杂；原招重放与来源赛在 1 个已标注菜单的胜者不同。 [波动证据](benchmark_results/policy-lab/real-terminal-pairs-v60/source-shadow-drift.json) | 隔离时间敏感搜索的影响，原私有冠军细节仍无公开复现。 |
| 6 · 外部对手与泛化 | 新池跨五个策略，持续管理谱系和来源 | v60 有 Ace、ABRA、公开 Quicksilver、Champions Lab 与 Pivot Pressure；Pivot 与 Ace 同谱系。新发现的源码继续做许可与可运行性登记。 [终局配对审计](benchmark_results/policy-lab/real-terminal-pairs-v60/audit.json) [外部目录](EXTERNAL_OPPONENTS.md) | 优先接入可以复现且与现有谱系独立的强对手。 |
| 7 · Neural Scaling Laws | 实际终局同预算消融完成 | 真实训练 75 个配对，其中 2 个终局不同。两档四组共 4,000 步、64 万次抽样、RTX 4090 优化 103.25 秒。100.83M 相对蒸馏估计 +0.00 pp（95% 区间 +0.00 至 +0.00）。 [训练留出与消融](checkpoints/policy-lab/real-terminal-pairs-v60/report.json) | 下一轮规模预算重点考虑有效差分标签数量与相同预算整赛。 |

## 数据和算力分配

v60 完成 **456 场完整换座**，主批 432 场、接入试跑 24 场。76 个新卡池均已登记，累计 **145,335** 个不同指纹。整赛产生 75 个训练与 60 个留出实际配对，共 12 个非零终局差。最终盲测卡池抽取为零，API 用量与费用均为零。 [终局配对审计](benchmark_results/policy-lab/real-terminal-pairs-v60/audit.json) [卡池账本](benchmark_results/policy-lab/real-terminal-pairs-v60/pool-audit.json) [复现清单](../../archive/policy-lab-20261127/real-terminal-pairs-v60.manifest.json)

本批完成 **88 场来源赛和 240 场完整换座开发赛**。44 个采集池和 24 个实战池互斥，与此前 145,191 个长期卡池指纹也无重合，累计 **145,259** 个。另单列 27,328 条模拟续局。公开 Quicksilver 开发赛墙钟 1265.60 秒。API 费用 0 美元，最终盲测池抽取为零。 [采集池审计](benchmark_results/policy-lab/crossed-terminal-v59/pool-audit.json) [实战池审计](benchmark_results/policy-lab/crossed-terminal-live-v59/pool-audit.json) [复现归档](../../archive/policy-lab-20261127/crossed-terminal-continuations-v59.manifest.json)

本批完成 **216 场换座复验**和 **32 场新增训练来源赛**。36 个复验池、16 个训练池与此前 145,139 个不同指纹互斥，累计 145,191 个。训练采集完成 172 个可映射菜单、11,624 条模拟续局。公开 Quicksilver 复验墙钟为 825 秒。最终盲测未抽池，商业 API 费用 0 美元。 [卡池审计](benchmark_results/policy-lab/distribution-replication-v58/pool-audit.json) [运行与归档](../../archive/policy-lab-20261127/paired-terminal-distribution-replication-v58.manifest.json)

本批完成 **160 场**完整换座开发赛，使用 **16 个新池**。首次启动三组在计分前作废，保留 12 池登记并排除复用。28 个登记与此前的 145,111 个长期指纹互斥，累计 145,139 个。最长分组为公开 Quicksilver，墙钟 1,202.28 秒。最终验收池抽取为零，商业 API 费用 0 美元。 [卡池审计](benchmark_results/policy-lab/distribution-qualification-v57-rerun/pool-audit.json) [复现归档](../../archive/policy-lab-20261127/paired-terminal-distribution-qualification-v57.manifest.json)

本批完成 **168 场完整换座**，包括四对手二阶段复核 156 场、ABRA 校准六场、分布模型接入校准六场。28 个新池与 145,083 个长期指纹互斥，合计 145,111 个。旧的动作差池、训练轨迹及真实菜单用于训练或离线核验，未重复计入本批整赛。最终验收池抽取为零，商业 API 费用 0 美元。 [新池核验](benchmark_results/policy-lab/terminal-confirmation-pool-audit-v1.json) [复现归档](../../archive/policy-lab-20261127/terminal-confirmation-and-distribution-v56.manifest.json)

本批完成 **174 场完整换座**，其中四组正式开发比较 168 场、ABRA 接入校准六场。29 个新池和已有 145,054 个指纹互斥，累计 145,083 个。另重放此前 48 场来源赛做容量迁移，未重复计入新比赛。最终验收池抽取为零，商业 API 费用 0 美元。 [卡池审计](benchmark_results/policy-lab/public-terminal-pool-audit-v1.json) [复现归档](../../archive/policy-lab-20261127/public-terminal-qualification-and-scale-v55.manifest.json)

本批完成 **98 场完整换座**，含 48 场训练、48 场独立留出及两场接入校准。49 池和此前 145,005 个长期指纹互斥，登记累计 145,054 个。最终验收池抽取为零，API 费用 0 美元。 [卡池和来源赛](benchmark_results/policy-lab/live-finalist-pool-audit-v1.json) [复现归档](../../archive/policy-lab-20261127/live-finalist-and-reply-supervision-v54.manifest.json)

本批完成 **432 场完整换座**，包括 **384 场**外部来源赛和 **48 场**独立开发对照。另复用已登记的 576 场训练轨迹。104 个新池与此前 144,901 个不同指纹互斥，累计 145,005 个。最终验收池抽取为零，API 费用 0 美元。 [池核验](benchmark_results/policy-lab/reply-leverage-pool-audit-v1.json) [复现归档](../../archive/policy-lab-20261127/reply-decision-leverage-v53.manifest.json)

本批完成 **3,370 场完整换座**，包括 **3,328 场**四个谱系的采集和 **42 场**独立开发整赛。839 个卡池与此前 144,062 个不同指纹及组间互斥，累计 144,901。最终验收池抽取为零，API 费用 0 美元。 [池核验](benchmark_results/policy-lab/reply-public-pool-audit-v1.json) [归档](../../archive/policy-lab-20261127/public-reply-training-and-transfer-v52.manifest.json)

本批完成 **102 场完整换座**，含 96 场四对手主批及六场接入校准。17 个新池与此前 144,045 个池互斥，登记累计 144,062 个。主批各组同 Draft、Preview 和开局种子，双方无比赛超时或时间银行判负。最终验收池抽取为零，API 费用 0 美元。 [池核验](benchmark_results/policy-lab/early-parallel-pool-audit-v1.json) [本批归档](../../archive/policy-lab-20261127/battle-early-parallel-v51.manifest.json)

本批完成 **148 场完整换座**，包括 144 场新标注来源赛及四场 Windows TUI 校准。产生 **36,768 条**公开假设下的终局续局。74 个开发池与之前 143,971 个指纹互斥，累计 144,045 个。共四个来源对手，最终验收池本批抽取为零，API 费用 0 美元。 [卡池核验](benchmark_results/policy-lab/early-opportunity-pool-audit-v1.json) [归档清单](../../archive/policy-lab-20261127/battle-early-opportunity-v50.manifest.json)

本批完成 **126 场完整对局**，其中 124 场主采集、两场采集校准。63 个新卡池与此前 143,908 个指纹互斥，累计 143,971 个。最终验收抽取为零，API 花费 0 美元。 [池核验](benchmark_results/policy-lab/early-precision-pool-audit-v1.json) [复现归档](../../archive/policy-lab-20261127/battle-early-precision-v49.manifest.json)

本批完成 **274 场完整比赛**，其中 264 场主采集、四场采集校准、六场同开局接入。主采集 **104,088 条**模拟续局，另有 1,744 条校准续局。135 个卡池与此前 143,773 个长期指纹互斥，累计 143,908 个。最终验收抽取为零，API 花费 0 美元。 [池核验](benchmark_results/policy-lab/action-effect-pool-coverage-v1.json) [复现归档](../../archive/policy-lab-20261127/battle-matched-action-effects-v48.manifest.json)

本批 **6,148 场完整比赛**包括 5,120 场源局、1,008 场固定阵容整赛对照和 20 场接入校准。2,736 个新登记卡池与此前 141,037 个长期指纹互斥，累计 143,773 个。最终验收池抽取为零，API 花费 0 美元。 [主批池核验](benchmark_results/policy-lab/horizons-pool-audit-v1.json) [容量池核验](benchmark_results/policy-lab/horizons-capacity-pool-audit-v1.json) [复现归档](../../archive/policy-lab-20261127/battle-horizon-scaling-v47.manifest.json)

本批 **350 场完整比赛**包括 192 场主对照、138 场源局、12 场接入校准及八场 Windows TUI 实跑。离线标注共 **37,152 条**续局，整赛主对照内另完成 7,564 条复核续局。88 个新登记池与此前 140,949 个长期指纹无交集，含五个排除池，累计 141,037 个。最终验收卡池抽取为零，API 花费 0 美元。 [卡池核验](benchmark_results/policy-lab/battle-paired-probe-pool-audit-v1.json) [复现归档](../../archive/policy-lab-20261127/paired-terminal-budget-v46.manifest.json)

同一候选额外完成 **128 场独立开发复核**。八个新卡池与 140,941 个长期指纹无重合，累计 140,949 个。本次没有抽取最终验收卡池，API 花费为 0 美元。 [独立池核验](benchmark_results/policy-lab/battle-finalist-cross-replica-pool-audit-v1.json) [复核归档](../../archive/policy-lab-20261127/conditioned-finalist-replica-v45.manifest.json)

本批 **230 场完整比赛**包括 128 场四组对照、94 场采集、八场修复后接入校准。另完成 **96,656 条**公开假设下的 Showdown 终局续局。54 个新登记池与此前 140,887 个长期不同指纹无交集，登记包含两个接入失败的排除池，累计 140,941 个。最终验收池抽取为零，API 花费 0 美元。 [卡池核验](benchmark_results/policy-lab/battle-finalist-cross-pool-audit-v1.json) [复现归档](../../archive/policy-lab-20261127/crossed-finalist-replies-v44.manifest.json)

本批 **534 场完整比赛**包括 320 场预登记五组对照、144 场采集源局、六场决选接入和 64 场 TUI 本地校准。另完成 **37,136 条**公开假设下的 Showdown 终局续局。121 个新登记池与此前 140,766 个不同指纹隔离，累计 140,887 个。最终验收池抽取为零，API 成本 0 美元。 [训练和整赛池](benchmark_results/policy-lab/battle-finalist-full-pool-audit-v1.json) [TUI 池](benchmark_results/policy-lab/battle-finalist-console-pool-audit-v1.json) [归档清单](../../archive/policy-lab-20261127/frozen-search-finalist-learning-v43.manifest.json)

本批完成 **3,168 场完整换座**及 **9,408 条 Showdown 续局**。312 个新登记卡池与此前 140,454 个指纹无交集，累计 140,766 个，包括最初桥接预检失败后排除的四池。重复 RNG 诊断复用 32 池留出盘。最终验收池抽取为零，API 成本 0 美元。 [池核验](benchmark_results/policy-lab/showdown-full-preview-pool-audit-v1.json) [复现清单](../../archive/policy-lab-20261127/showdown-menu-and-executor-alignment-v42.manifest.json)

本批完成 **1,746 场完整换座**，其中 402 场测试四／六假设，1,344 场测试网络迁移。另完成 **888 条 Showdown 续局**，包括 24 条试跑。203 个新开发池与此前 140,251 个指纹无交集，累计 140,454 个。新训练与内部留出分别有 48 和 24 个不同池，整赛迁移使用另外 96 个池。最终验收池抽取为零，API 费用 0 美元。 [池核验](benchmark_results/policy-lab/frozen-preview-transfer-pool-audit-v4.json) [复现归档](../../archive/policy-lab-20261127/six-worlds-and-frozen-distillation-v41.manifest.json)

本批 **270 场新池完整换座**，包括六对手的 252 场配对和 18 场接入校准。23 个新开发卡池与此前 140,228 个指纹无交集，累计 140,251 个。另用登记过的池完成 288 条快速和 32 条冻结执行器续局。最终验收池抽取为零。 [新池核验](benchmark_results/policy-lab/native-preview-cross-pool-audit-v1.json) [复现归档](../../archive/policy-lab-20261127/preview-confirmation-transfer-v40.manifest.json)

本批 **1,732 场完整 Showdown**，包括 176 场合批复核、1,536 场同预算网络对照和 20 场接入验证。215 个新开发池与此前 140,013 个不同指纹无重合，累计 140,228 个。复用训练标签和设备诊断卡池，最终验收池抽取为零。 [池核查](benchmark_results/policy-lab/native-preview-v39-pool-audit.json) [归档清单](../../archive/policy-lab-20261127/batched-preview-and-role-scaling-v39.manifest.json)

本批登记 147 个不同的新开发池，与此前 139,866 个不同指纹无重合。完成 1,712 场完整 Showdown，对历史阵容的设备测速与已有训练标签均按原登记复用，最终验收池本批抽取为零。 [池核查](benchmark_results/policy-lab/native-preview-v38-pool-audit.json) [复现清单](../../archive/policy-lab-20261127/native-preview-and-capacity-v38.manifest.json)

本批 1,992 个新开发池包括 1,792 个训练与留出模拟池、192 个整赛池和 8 个 TUI 校准池，与上批长期记录的 137,870 个不同指纹无重合。四个预检停止的池已登记排除。本批结束后的登记含 139,866 个不同指纹，最终验收池本批抽取为零。 [池核查](benchmark_results/policy-lab/pikapro-paired-lineup-pool-audit-v1.json) [复现清单](../../archive/policy-lab-20261127/paired-lineup-evidence-and-console-v37.manifest.json)

本批完成 2,484 场 Showdown，包括后排配对、阵容模型曲线、跨设备与试跑。219 个实际对战开发池在本批内互不重合，并与此前 137,649 个长期指纹隔离。另有两个预检失败池未运行，已登记排除。工作树之外的永久池登记现包含 137,870 个不同指纹；最终验收池本批抽取为零。 [本批池核验](benchmark_results/policy-lab/preview-research-pool-audit-v1.json) [复现归档清单](../../archive/policy-lab-20261127/preview-reserves-and-neural-scaling-v36.manifest.json)

本批登记 698 个不同开发池，与此前 136,951 个不同指纹无交集。一池首次回放失败后保留排除；后续另取卡池完成全部对照。最终盲测池继续隔离。 [新池核验](benchmark_results/policy-lab/opening-and-heads-pool-audit-v1.json) [本批复现归档](../../archive/policy-lab-20261127/opening-worlds-and-joint-heads-v35.manifest.json)

本批回复先验、外部数据和接入校准新登记 3,474 个开发池，与此前 133,093 个池无交集。另四组整赛的 384 池也已验明全新。回放诊断沿用已登记的 172 场开发对局，最终盲测池继续隔离。 [训练与先验卡池](benchmark_results/policy-lab/entity-reply-and-external-training-pool-audit-v1.json) [整赛卡池](benchmark_results/policy-lab/pikapro-external-actual-adapt-pool-audit-v1.json) [本批复现清单](../../archive/policy-lab-20261127/entity-opponent-and-external-interactions-v34.manifest.json)

本批结构化策略、开局消融和续训评测登记 838 个新开发池，与此前 92,855 个不同指纹及组间均无交集。此前的训练池和回放诊断按登记复用，本批未抽最终盲测卡池。阶段归档已逐项校验 2,693 个文件，包括监督及 PPO 权重、更新日志、逐局数据和复现源码。 [本批独立性核验](benchmark_results/policy-lab/entity-and-draft-pool-audit-v1.json) [归档指纹](../../archive/policy-lab-20261127/entity-policy-and-opening-evidence-v32.manifest.json)

随后四档宽度、跨设备和等采样结构化 PPO 对照累计新增 496 个开发池，复用之前登记的训练和内部留出数据，最终盲测池维持隔离。 [四档池核查](benchmark_results/policy-lab/pikapro-entity-width-pool-audit-v1.json) [PPO 池核查](benchmark_results/policy-lab/pikapro-entity-width-ppo180-pool-audit-v1.json) [扩展规模归档](../../archive/policy-lab-20261127/entity-width-scaling-v33.manifest.json)

本批 Champions Lab、同局面教师实验和终端启动共登记 1,534 个新开发池，与长期记录及上一批开发登记无交集。两个教师共享数据是配对设计。另复用五个已知池排查强制换人桥接，修复后统计另抽 96 池。144 场固定开局联赛对照沿用上批已经登记的 12 个池。本批未抽最终盲测卡池。 [独立性核验](benchmark_results/policy-lab/champions-lab-and-teacher-pool-audit-v1.json)

- 每次训练、方案选择和整赛实验登记卡池指纹、对手谱系、源码与权重指纹。历史指纹通过 `--prior-workspace` 引入。新版本在候选与对手均锁定后才抽最终盲测池，盲测完整结果封存，不用于下一轮候选选择。
- 换座以卡池为统计单位，记录区间、对局错误、时钟、失败或回退及用量。来源受限的系列同时记录性能和相关性。大样本验收按每个强对手报告，避免用较弱对手的整体平均掩盖退化。
- 优先保证已启动的完整对照和独立对手接入。GPU 只有在输入数据或目标函数存在可验证改动时扩大训练。API 试验记录实际响应 token、延迟、执行影响和按公开阶梯计费估算，显著增加开支前取得授权。

强策略全轨迹采集和合法候选评分的开发整赛各用独立登记的卡池。全轨迹采集用于决策核查，训练当前候选时仅用另行生成的多策略终局数据。 [恢复后的全轨迹登记](benchmark_results/policy-lab/strong-trajectories-dev10-resumed/registration.json) [新同预算对照](benchmark_results/policy-lab/legal-value-strong-dev12/registration.json)

本阶段六份新注册共 640 个池，相互间及与 75,517 个长期登记指纹均无重合。恢复采集沿用原 10 个池，不计为新增。 [本阶段独立性核查](benchmark_results/policy-lab/population-ezpe-pool-audit.json) [上一阶段核查](benchmark_results/policy-lab/transfer-independence-audit.json) [多对手置信区间样本规划](benchmark_results/policy-lab/validation-precision-85.json)

上一批复核和外部对手阶段登记 58 个开发池，全部通过长期登记及组间查重。其中包含接入失败时已登记的 2 个池，继续排除。对历史 70% 版和 Ace Trainer 的 96 场 Draft/Preview 消融已完成。 [池子核验](benchmark_results/policy-lab/setup-and-showdown-brain-pool-audit.json) [消融结果](benchmark_results/policy-lab/setup-ablation-dev8/matches.json)

本批 ABRA 校准、冠军对照、控制台以及阵容学习使用 230 个另外的池。每项均使用与长期登记及本轮比较不重复的卡池；固定阵容诊断明确复用过去的开发池。 [新池核查](benchmark_results/policy-lab/abra-opening-pool-audit.json)

阵容提名、风险回复和同时行动原型分别使用 8、8、6 个额外开发池，彼此无交集。公开回复覆盖、强制替换和混合策略的回放诊断使用已登记的开发轨迹与另抽模拟种子。 [新整赛卡池核查](benchmark_results/policy-lab/response-pilot-pool-audit-v2.json) [合并诊断及完整锁](benchmark_results/policy-lab/response-joint-diagnostics-dev10/registration.json)

强对手续局复核的 8 个额外开发池与旧续局来源的 10 个池及长期登记的 75,517 个指纹均无重合。两批公开开发数据保留用于研究，未来候选验收另取卡池。 [独立性核对](benchmark_results/policy-lab/search-continuation-independent-dev8/pool-audit.json)

本批交叉对照、Rust 对照、PPO 训练／留出、五档 Showdown 资格赛及阵容消融资格赛分别登记 18、144、4,352、64 和 128 个新池。各登记都按本工作树和长期登记排除重复。最终验收卡池仍独立。 [交叉登记](benchmark_results/policy-lab/phase-crossover-dev18/registration.json) [Rust 登记](benchmark_results/policy-lab/pikapro-parity-dev144/registration.json) [训练登记](benchmark_results/policy-lab/pikapro-course-data-train4096-held256/registration.json) [资格赛登记](benchmark_results/policy-lab/pikapro-policy-scale-dev64/registration.json) [消融登记](benchmark_results/policy-lab/pikapro-roster-feature-dev128/registration.json)

上一阶段另有 3,976 个示范、闭环标注、资格赛及 CHOMP 对照池通过独立性核验。对 172 场离线开发回放中的 3,518 次可见请求比较了两个玩家通道，2,960 次临时提出但未落地的动作没有改变后续观察或合法掩码。 [池核验](benchmark_results/policy-lab/pikapro-supervised-and-chomp-pool-audit.json) [玩家通道核验](benchmark_results/policy-lab/pikapro-proposal-channel-audit-v1.json)

近批合计登记 15,283 个开发池，覆盖提名、联赛训练与留出、Nidozo、控制台、容量与数据量对照、分阶段消融和固定开局复核。各实验登记与长期登记的 75,517 个指纹及组间均无交集。1,537 组明确使用同一个 12,289 训练池登记的前 1,537 项。最终验收池独立保留。 [池指纹核验](benchmark_results/policy-lab/pikapro-data-scale-and-runtime-pool-audit-v1.json)

固定开局试跑首次读取了旧的冻结 70% 桥接路径，未生成整赛报告。启动器现在在登记前检查归档路径，并在 worker 失败时取消排队任务。更换新池的单池验证完成四场，随后另用 16 池完成三对手 192 场复核。96 个跨组配对的双方开局、座位和战斗种子全部相等。 [单池开局验证](benchmark_results/policy-lab/pikapro-typed-fixed-smoke1-v2/matched-setup-audit.json) [固定开局复核](benchmark_results/policy-lab/pikapro-typed-fixed-dev16-v2/matched-setup-audit.json)
