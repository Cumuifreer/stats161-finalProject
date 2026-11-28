# 外部对手发现与评测

在 Windows 研究工作树的 `pokemon` 目录启动只读扫描。扫描最多发七次匿名 GitHub 搜索请求，按仓库 ID 去重，记录命中查询和许可线索。`--papers` 另发一次 arXiv 元数据请求，按论文 ID 去重并保留最新版本。提供旧快照即可标注新增仓库及版本更新。扫描另输出已确认的谱系及待归属仓库，已确认同源的多个版本可用谱系键合并。仓库条数仍保留供检索。

```sh
python -m pokemon_agent.research_policy.discover_opponents --papers --previous benchmark_results/policy-lab/external-discovery-2026-11-27.json --output benchmark_results/policy-lab/external-discovery-new.json
```

2026-11-27 的扫描交付了 35 个不同仓库，另经互联网检索查到公开论文和实践项目。同一仓库内多个策略、同一训练框架的衍生仓库和相同策略的付费增强各自有版本名，统计来源时沿用其谱系。[原始发现记录](benchmark_results/policy-lab/external-discovery-2026-11-27.json)

加上专查 VGC 小模型对手的查询后，重新扫描得到 43 个仓库。其中 8 个未出现在首份快照，Jev-Poke 是本轮已接入的新谱系。另一个命中 `pkmn-brain` 采用 MIT 许可，当前 README 展示的是 OU 单打的实时人类决策面板，列入战术辅助参考。 [增量发现快照](benchmark_results/policy-lab/external-discovery-jev-query.json) [pkmn-brain 项目](https://github.com/silicon-sbt/pkmn-brain)

含论文的自动扫描成功取得 PokaiTrainer v2 和 VGC-Bench v3 的原始记录。该次 GitHub 有两条查询限流，仍单独保留了 37 个仓库命中和两条失败原因。 [含论文的快照](benchmark_results/policy-lab/external-discovery-with-papers-v2.json) [arXiv API 说明](https://info.arxiv.org/help/api/user-manual.html)

### 单打搜索与 Quicksilver 来源复查

**ShowdownRL** 的公开仓库提供 Gen 9 Random Battle 单打的 PPO、模仿策略以及多套装假设下的 poke-engine MCTS。作者在自己的同赛制对照中报告搜索版对 Foul Play 为 29/58。课程双打需要重新定义联合行动、阵容和 Draft，项目页未找到许可文件，因此登记为搜索与模仿学习参照。Quicksilver 原仓库正文仍无法通过公开地址取得，继续使用已固定的公开分支。 [ShowdownRL 源码说明](https://github.com/AnanmayS/ShowdownRL#current-ai-benchmark) [Quicksilver 公开分支](https://github.com/abubakarsiddik31/quicksilver-hok)

### Reg M-C 新源码核查

Nolelle 的公开说明报告将招式槽和队伍槽的次序对称性用在策略头，并用显式场地计数和两回合搜索辅助局面重建。作者给出了 v3c 的本地产物路径。固定提交上的该路径与根目录许可证均未查到，公开 Releases 为空。本项目记录架构及部署条件。 [固定源码说明](https://github.com/Nolelle/pokemon-vgc-ai/blob/476c1eb3b295d73843fec58bbeca7688367a3fd9/README.md) [公开发布记录](https://github.com/Nolelle/pokemon-vgc-ai/releases)

PokemonChampBot 的说明包含双槽合法掩码、结构化轨迹和 Showdown 推理入口。固定提交说明将权重排除在 Git 外，公开 Releases 为空，根目录许可证未查到。VGCHelper 的索引结果对应的项目页与 API 均返回 404。二者保留为待查来源，实际本地接入数量以整赛登记为准。 [PokemonChampBot 固定源码](https://github.com/aaronzeng-cmu/PokemonChampBot/blob/461e2a5f5aa16c8fa46e07576a4eebe8e3e43864/README.md) [公开发布记录](https://github.com/aaronzeng-cmu/PokemonChampBot/releases) [逐项核查](benchmark_results/policy-lab/external-regmc-published-review-v1.json)

| 来源谱系 | 学习或战术特点 | 许可、依赖与公平转换 | 当前证据 |
| --- | --- | --- | --- |
| poke-env | 独立的双打基础策略，按属性、能力修正、招式和相性确定攻击或换人。 | MIT。保存了固定版本的源码与许可证文本。适配仅读取本地玩家 `Decision` 和己方合法后排，重用本地 Showdown Dex。本地 Heuristic Draft、Tactical Preview、合法联合菜单修复了赛制和动作结构差异。正规招式加成、新世代变身和开场规则效果均受课程模拟器约束。 | `poke-env-simple-adapted` 已完成 8 个新池、16 场换座完整对战，冻结冠军胜 15/16（93.75%，95% 区间 81.25%–100%）。这是接入校准，强度尚待建立。[上游固定源码](https://github.com/hsahovic/poke-env/blob/bab3673909666f68814a239dfa2a957c1f5c07aa/src/poke_env/player/baselines.py) [本地结果](benchmark_results/policy-lab/poke-env-calibration-dev8/matches.json) |
| VGC-Bench | 行为克隆、PPO 自我对弈和 PSRO，现接入官方 BC epoch 100。 | MIT。固定 PyTorch 纯张量加载与离线 poke-env 解析器。actor 原生控制 Preview 和 Battle，Draft 用课程 Tactical，禁变身动作通过真实联合菜单过滤。 | 冻结冠军 47/48（95% 配对区间 93.75%–100%）。BC 课程适配对 Joint 为 29/192，对 Tactical 为 36/192，列为独立学习型校准对手。同谱系的 philmantatsky PPO 项目另有战术权重，公开提交树与 Releases 未找到其主 actor。 [官方权重](https://huggingface.co/cameronangliss/vgc-bench-models/blob/d94d61f/results/saves_bc/seed1/100.zip) [论文](https://arxiv.org/html/2506.10326v3) [派生项目](https://github.com/philmantatsky/VGC-Pokemon-Showdown-AI#built-on-vgc-bench) [对照分数](benchmark_results/policy-lab/vgc-bench-fast-controls-dev96/matches.json) |
| ChampTeams | 独立的天气核心阵容规划、战术评分和一回合 Arena 搜索。 | MIT。只编译策略和引擎依赖子树，复用已保存的 `@pkmn/sim 0.10.11`。Arena 接收独立重建并播种的公开假设，然后映射至真实合法动作，始终用 `perfectInfo=false`。 | 冻结冠军胜 24/24，按卡池的保守精确 95% 区间 73.54%–100%。Arena 对 Joint 胜 39/96（31.25%–50.00%），原生 Battle 覆盖 777/791 次，实际冠军对照覆盖 181/187 次。 [固定源码](https://github.com/llhtoby38/champteams-sim/tree/17af6f0fa7d5947e0ceead90412fd6fc1889997a) [冠军对照](benchmark_results/policy-lab/champteams-champion-dev12/matches.json) [Joint 对照](benchmark_results/policy-lab/champteams-fast-controls-dev48/matches.json) |
| RotomAI | 学习策略的独立谱系。Reg I 行为克隆和 AWR 离线强化学习各提供一份 747,561 参数的实体 Transformer。 | MIT。只导入固定的 Preview、编码器、模型和动作顺序函数。两份公开权重匹配发布者 SHA256，以 PyTorch 张量模式加载。复用同一个离线协议解析器，Draft 使用课程 Tactical。 | 64 个新池共 512 场整赛。Rotom BC 对 Joint 30/128（17.19%–29.69%），AWR 26/128（14.84%–26.56%），两版对 Tactical 各 31/128（17.97%–31.25%）。原生网络覆盖 3,791 次 Battle 决策，P95 约 3.8–4.0 ms。将两份权重同列为校准对手。 [固定源码](https://github.com/BhaveshThapar/RotomAI/tree/3cdc430f815b51fdaa12f3dd619b94fb8028896c) [权重发布页](https://github.com/BhaveshThapar/RotomAI/releases/tag/v1.0.0) [整赛结果](benchmark_results/policy-lab/rotomai-course-dev64/matches.json) |
| vgc-master | 联合动作行为克隆、粒子信念和 DUCT，算法可为后期残局研究提供对照。 | 公开代码已查看，当前未确认许可证和可下载的完整匹配权重。仓库声明模型工件需与词表、格式和版本捆绑。训练日志数据与 VGC-Bench 有来源交集。 | 保留待查，未加载或复制代码。[项目](https://github.com/JDub323/vgc-master) |
| PokéChamp v1.2.0 | 同谱系的官方 Reg I 双打扩展，包含 LLM 六选四 Preview 和分槽选择招式、目标与强制换人。 | 固定 `f5c359e`，许可正文有署名要求和日本地域限制。vendored `poke_env`、本地数据及后端需隔离核查。 | 已审查源码，课程适配与整赛待实测。ICML 论文成绩对应单打。 [发布说明](https://github.com/sethkarten/pokechamp/releases/tag/v1.2.0) [许可](https://github.com/sethkarten/pokechamp/blob/f5c359e166625bc1d2955aeaf9c90188b1243550/LICENSE) [源码审查](benchmark_results/policy-lab/external-pokechamp-vgc-review-v1.json) |
| Jev-Poke | 与 Quicksilver 独立的双打策略。原生 L2 问题组让 Jev 选择阵容、战斗动作和强制换人，再按规则修复联合行动。 | MIT。保留固定 23 个模块以及原许可，复用本项目 Showdown Dex 和 Joint Draft，六选四和联合行动经过课程合法菜单。课程适配改接 TypeSafe，移除连接、聊天、持续复盘及在线数据客户端。 | 有预算的 Jev 组对 Joint 4/6，同源离线组 3/6。冻结冠军在另两个池胜 4/4，保守精确 95% 区间 15.81%–100%。 [固定源码](https://github.com/fangzipei/let-jev-play-pokemon/tree/9dd680aac460fe37e2907432664f1534cf994e1a) [Joint 对照](benchmark_results/policy-lab/jev-poke-typesafe-dev3/matches.json) [冠军对照](benchmark_results/policy-lab/jev-poke-champion-dev2/matches.json) |
| Quicksilver、Ace 和历史本地版本 | 现有参照。 | Quicksilver 接入 Jev 仍属 Quicksilver 谱系。Ace 的 Pivot、轮转、压制与后续 LLM 增强属 Ace 谱系。本项目历史版本是回归对照。 | 已有完整对战证据。[架构与版本说明](QUICKSILVER_ARCHITECTURE.md) |

搜索结果中另有 Ai-vgc。复查 GitHub 项目页返回 404，暂未获取可确认的源码、许可证或权重。Ninjask 是模拟器，本表不计作策略对手。

本轮复查还核定了两个候选。MIT 的 showdown-brain 在 Gen 9 随机双打运行，带 LightGBM 价值和近似转移。其提交 `a8b4e1a` 的说明列出 Protect 和引导技能建模缺口。gary5876/vgc-ai 的 MIT 提交 `c130859` 使用 minimax 与速度档阵容选择，依赖简化的 vgc2 模拟器。两者需要分别核对双打权重与规则适配。独立的 Quicksilver 仓库地址仍返回 404，已保存的公开分支继续作为可核实的同谱系参照。 [showdown-brain 版本](https://github.com/Blueshadow0107/showdown-brain/tree/a8b4e1a6828391150b1655b7f40da1ee98e93d46) [vgc-ai 版本](https://github.com/gary5876/vgc-ai/commit/c130859be78cf8afafc70ad68814b7164028541d)

匿名扩展扫描返回 12 项并有四个查询触发限流。两条新增检索经 GitHub 连接器共返回六个不同仓库，发现了有较强实战报告的 Victory-Dance。其说明报告 Reg M-C 自我对弈策略的公开天梯成绩，训练样本部分与 VGC-Bench 同源。项目文档声明两个策略权重仅保存在作者本地，固定提交也未能确认许可文件，暂只用于架构参考。 [匿名扫描记录](benchmark_results/policy-lab/external-discovery-2026-11-27-expanded.json) [连接器结果](benchmark_results/policy-lab/external-discovery-github-connector.json) [Victory-Dance 固定版本](https://github.com/phakeoA/Victory-Dance/tree/016f59e15485fd9f1efb4ea1afee43fab1bf2b8b)

VGC-Bench 的 1,498,038 参数 actor 接收 12 个 578 维 token。真实解析器确认天气别名共用索引，全局与队伍字段宽度为 57。先前静态估计为 58，已修正。输入为己方 Showdown 请求、公开事件和公开阵容对应的固定卡表。Urshifu 等未公开准确形态的牌只在实际揭示时补识别。48 场冠军对照中 actor 完成 96 次 Preview 推理和 403 次 Battle 推理，Battle P95 为 6.99 ms。对手隐藏后排与真实种子改变时，首个合法菜单、输入张量和最终动作完全一致。 [实际换座结果](benchmark_results/policy-lab/vgc-bench-champion-dev24/matches.json) [解析实现](pokemon_agent/research_policy/vgc_bench_observation.py) [固定动作规范](https://github.com/cameronangliss/poke-env/blob/379a04628e42b2a2c94790c0788204b652f7ae1b/src/poke_env/environment/doubles_env.py)

ChampTeams 的模拟副本只接收公开日志推导的假设。规则层借用现有 Quicksilver 公开重建函数，行动评分、回复和一回合规划来自 ChampTeams 本身。原生 `planBring` 用双方公开配置和假设速度、天气核心选带四。接口永远以 `knownFoeChoice=null` 调用 Arena，模拟种子来自公开日志哈希。实体无法重建或原生输出无法投影时回退到课程 Tactical，并独立计数。替换真实隐藏后排和随机种子时，回归测试仍执行了相同的原生 Arena 动作。 [ChampTeams 运行桥](pokemon_agent/research_policy/champteams_opponent.py)

RotomAI 保留官方 888 维编码、原版 Preview 排序、同侧按招式 ID 排序的槽位和上游发布的确定性 Battle actor。从对手只取公开 Preview 物种和战斗揭示内容。真实合法联合动作先去掉课程禁用、重复换入、禁用目标与缺位动作，再按两个槽位的原生优先级选取。课程时钟和比赛结束规则由本地模拟器管理。固定同一个决策前缀，替换对手隐藏后排和真实比赛种子时，输入张量与原生选出的合法动作一致。 [运行桥](pokemon_agent/research_policy/rotomai_opponent.py) [信息边界测试](tests/test_external_opponent.py)

在独立于校准池的 12 个新卡池中，冻结冠军对 BC 课程版 24/24，按卡池的保守精确 95% 区间 73.54%–100%。Rotom 执行了全部 183 次 Battle 决策，未出现动作回退或非法动作。这批全胜结果用于确认对手已完整接入。 [冠军开发对照](benchmark_results/policy-lab/rotomai-champion-dev12/matches.json)

### EZPE 评分适配

EZPE 的 MIT 源码固定到 `21ca1f03cae24400d255dbd875320ce1ae036ec9`。原项目对 Pokémon Champions 双打提供单回合排序，既计动作损失、速度变化和剩余 HP，也把对手分支均值与最坏情况按 70% 和 30% 合并。课程版保留它的原生评分、事件解析及权重。课程 Joint 承担 Draft、Preview、己方候选名单和回退。公开 Quicksilver 工具重建合法的 Gen 9 假设，并提供对手备选动作。该适配的独立部分是原生评分函数和风险权重。测试初始相同的公开局面，替换真实隐藏后排和种子时，两个分支均评分 63 次并选出同一合法动作。 [固定源码与许可证](https://github.com/BHEAU-Projects/EZPE/tree/21ca1f03cae24400d255dbd875320ce1ae036ec9) [本地桥](pokemon_agent/research_policy/ezpe_opponent.py)

运行时只从 ZIP 提取 MIT 许可证、固定评分配置、局面快照函数、战斗事件归纳和原生评分函数。使用 Node 24 转换这些 TypeScript，复用公开 Quicksilver 中的 `@pkmn/sim 0.10.11`。本地评测没有执行上游安装、API 服务或网页。 [开发校准登记](benchmark_results/policy-lab/ezpe-fast-controls-dev24/registration.json)

24 个新开发卡池的 96 场换座整赛中，EZPE 适配对 Joint 胜 **34/48**（70.83%，95% 配对区间 58.33%–81.25%），对 Tactical 胜 **35/48**（72.92%，62.50%–83.33%）。合计原生评分决定 531 次，374 次选择与本地 Joint 首选不同。两个对照的 Battle P95 均约 0.21 秒，整个批次 81.80 秒且未见非法动作或时钟事件。冻结冠军另用 16 个新池对战该适配。 [完整校准数据](benchmark_results/policy-lab/ezpe-fast-controls-dev24/matches.json) [冠军对照登记](benchmark_results/policy-lab/ezpe-champion-dev16/registration.json)

冻结冠军的 16 池开发对照已完成，**31/32（96.88%）**，配对 bootstrap 95% 区间 90.63%–100%，按卡池的保守精确区间 69.77%–100%。EZPE 对 280 次 Battle 选择中的 171 次应用原生评分，其他选择使用课程 Joint，零非法动作。该版本已留作大模型终局先验的训练外对手。 [冠军完整结果](benchmark_results/policy-lab/ezpe-champion-dev16/matches.json)

### Showdown Brain 双打适配

公开提交 `a8b4e1a6828391150b1655b7f40da1ee98e93d46` 发布了 117 棵树、596 维输入的 LightGBM 双打价值模型。模型元数据记载训练集 109,452 行，验证 AUC 0.6815。课程版使用原生双打候选、近似伤害和状态转移、对手回复均值及价值评分。上游可选的双打动作先验没有随固定源码发布，运行原版均匀回复路径。课程 Joint 承担 Draft 与 Preview。适配从规则计算双方带四后的剩余数量，将同槽位原生指令投影到真实合法联合菜单，并在无原生可用联合动作时使用 Tactical。截断未揭示招式备选时按固定次序取样。 [固定源码与权重](https://github.com/Blueshadow0107/showdown-brain/tree/a8b4e1a6828391150b1655b7f40da1ee98e93d46) [本地适配](pokemon_agent/research_policy/showdown_brain_opponent.py)

课程版使用经审查的 MIT 推理子集、JSON、LightGBM 文本模型、匹配 PyPI 公布 SHA256 的 LightGBM 4.6.0 Windows wheel，以及已有 poke-env 离线解析器。跳过了所有在线客户端、训练入口和项目安装脚本。以同一合法公开前缀更换真实对手隐藏后排和随机种子，两个分支均执行同一原生合法动作。 [Windows wheel 校验](https://pypi.org/project/lightgbm/4.6.0/#lightgbm-4.6.0-py3-none-win_amd64.whl) [信息边界测试](tests/test_external_opponent.py)

24 池、96 场完整换座校准，Showdown Brain 课程版对 Joint **13/48（27.08%，95% 配对区间 14.58%–39.58%）**，对 Tactical **16/48（33.33%，20.83%–45.83%）**。共 580/677 次 Battle 由原生策略选招，97 次走课程回退，两个对照的决策 P95 约 4.6–4.8 ms，零非法或时钟事件。归入独立学习加近似转移的校准谱系。 [完整校准](benchmark_results/policy-lab/showdown-brain-controls-dev24/matches.json) [源码、模型、运行时锁](benchmark_results/policy-lab/showdown-brain-controls-dev24/registration.json)

冻结冠军另在 8 个新开发池对课程版胜 **16/16**，按卡池的保守精确 95% 区间 **63.06%–100%**。课程对手 99/115 次执行原生选招，16 次回退；无非法或时钟事件，整批耗时 224.13 秒。 [冠军开发对照](benchmark_results/policy-lab/showdown-brain-champion-dev8/matches.json)

`gary5876/vgc-ai` 的固定 MIT 源码也已审查。默认 Battle 策略直接依赖 vgc2 的掌握信息规则、公开视图、枚举和固定随机量下的近似转移。阵容选择直接使用 vgc2 的 Team 和伤害计算器。本地暂未运行其原生引擎，按参考实现登记。 [固定源码](https://github.com/gary5876/vgc-ai/commit/c130859be78cf8afafc70ad68814b7164028541d)

### ABRA 与新候选

ABRA 的固定 MIT 提交 `cc54b902730bc4993c9965f607d1d37c7b74a665` 提供从人类对局数据学习的 MAG 槽位先验与 DODUO 联合动作权重。已保存并校验两份公开 JSON 权重、原配频率表、载入器、特征定义和许可证。复用本地 Gen 9 Dex 执行原生 Node 推理，合成双打局面给出 110 个归一化联合格，91,015 个参数的预热后 P95 约 1.39 ms。 [固定评估说明](https://github.com/willhoop/abra/blob/cc54b902730bc4993c9965f607d1d37c7b74a665/docs/MODELS.md) [固定架构说明](https://github.com/willhoop/abra/blob/cc54b902730bc4993c9965f607d1d37c7b74a665/solver/PLAN.md) [复现脚本](pokemon_agent/research_policy/abra_review.cjs)

`abra-doduo-course` 现已完成课程接入。只用己方请求、公开事件和固定卡表构造 ABRA 输入，从实际合法联合菜单选择 DODUO 分数最高的动作。Draft、Preview 和强制替换由课程 Joint 承担。Gen 9 Dex 来自已在用的本地 Showdown。更换隐藏带四与真实模拟种子后，相同公开前缀得到同一输入和合法动作。 [运行桥](pokemon_agent/research_policy/abra_opponent.py) [动作映射](pokemon_agent/research_policy/abra_engine.cjs) [信息边界测试](tests/test_external_opponent.py)

24 个新池、96 场完整校准中，ABRA 对 Joint 胜 **19/48（39.58%，95% 配对区间 29.17%–50.00%）**，对 Tactical 胜 **22/48（45.83%，35.42%–56.25%）**。577/751 次 Battle 由 DODUO 实际选择，172 次使用强制替换回退，2 次仅有一个合法动作。原生选择的 182 次与 MAG 独立逐槽评分不同。两组 Battle P95 为 2.36 和 2.13 ms，零工作进程错误、非法或时钟事件。此课程版本复用公开联合策略，原项目的搜索与线上配置仍待复现。 [校准登记与结果](benchmark_results/policy-lab/abra-controls-dev24/matches.json)

冻结冠军在另外 12 个新开发池对该版本胜 **20/24（83.33%，95% 配对区间 70.83%–95.83%）**。ABRA 共原生选择 173/216 次，整批耗时 258.25 秒，零非法动作或时钟事件。按先选顺序，冻结冠军先选时胜 12/12，后选时胜 8/12。此分组用于寻找需要复查的对局，卡池继续保持开发用途。 [冻结冠军整赛](benchmark_results/policy-lab/abra-champion-dev12/matches.json)

VGC-Bench 作者模型仓库的公开 API 清单固定于 `204c76741829ca0681629e41382043c385850d5c`。当次查询有 101 份 BC 权重和一个 BC 日志。论文中的 Self-Play、Fictitious Play 和 Double Oracle 在所查发布清单上尚缺可复现权重。 [官方模型仓库](https://huggingface.co/cameronangliss/vgc-bench-models) [清单快照](benchmark_results/policy-lab/vgc-bench-model-index-204c767.json)

`Nolelle/pokemon-vgc-ai` 可公开阅读并报告了数百万场的自我对弈训练，仓库页未显示许可，说明指向本地运行目录内的最强权重。Dongimon 提供联合战术和阵容求解说明，当前未核实许可。Ai-vgc 的项目页和连接器元数据均仍返回 404。三个项目仍属发现记录。 [Nolelle 的训练说明](https://github.com/Nolelle/pokemon-vgc-ai) [Dongimon 项目](https://github.com/ayman-codes/dongimon-vgc-ai-engine)

PokaiTrainer 论文 v2 报告公开队表的 150 场 Bo3 天梯系列中胜 59%，并说明训练权重在相应赛制在用期间暂不发布。本地暂无可验证的原版对手，均衡搜索只作为独立算法参考。另核查两个引擎，`rs-pokengine` 当前支持 Gen 9 Random Doubles，Ninjask 当前文档内置 Pokémon Champions Reg M-C。两者均保留为数据生成候选，不计为新增对手。 [PokaiTrainer 论文与发布说明](https://arxiv.org/html/2608.29197v2) [rs-pokengine](https://github.com/Entrate/rs-pokengine) [Ninjask](https://github.com/dcabatin/Ninjask)

Jev-Poke 的 Reg M-C 原版使用 OpenRouter Decisions、线上先验和固定队伍。本地 `jev-poke-typesafe-course` 保留原生状态序列化、决策题、行动拼接和本地降级规则，使用同一课程 Showdown 公开事件与己方请求。本地填补课程 Joint Draft，判定菜单不含 Mega 与太晶，知识库为本地 Dex，模型固定 TypeSafe `jev-1.14.0`，单次决策上限 4 秒、每局最多 8 次调用。第三方 Node 子进程中没有 API 凭据，网络请求由本项目计量器向 TypeSafe 官方端点发出。离线本地策略与付费策略沿用同一谱系。 [源码审查范围](pokemon_agent/research_policy/jev_poke_opponent.py) [原版配置](https://github.com/fangzipei/let-jev-play-pokemon/tree/9dd680aac460fe37e2907432664f1534cf994e1a)

另查到 Scorecard 的 PokeHarness。其作者披露以固定六人阵容在 Reg M-C 运行的 Claude 策略、战术技能和复盘方法。公开材料提供天梯与复盘轨迹，尚未找到可直接重建的策略快照。Ai-vgc 的索引描述了学习策略和发布脚本，GitHub API 的仓库及固定文件请求仍返回 404。两者均保留在研究候选。 [PokeHarness 技术说明](https://www.pokeharness.com/blog) [Ai-vgc 项目](https://github.com/Nisanth-Nimashakavi/Ai-vgc)

AlphaMon 是独立的 23.63M 参数回放序列 Transformer。源码许可 MIT，固定模型发布 `61c0789` 标记为 AGPL-3.0。受限加载保留原始权重，并在真实课程对局调用了与模型发布同日的 `df25d61` 原生词法解析、阵容价值枚举和生成式 rollout。官方现行数据生成 3,589 个 token，发布日前最后的 Showdown 数据生成 3,576 个。以加入 CAP Flox 前的图鉴重建得到 3,575 个，与发布权重相容。原作者训练词表哈希仍不可验证，登记为 `alphamon-reconstructed-course`。 [固定源码](https://github.com/davidemodolo/alphamon/tree/df25d619417ee1f56f0b6d751b873f11d130c3a5) [固定模型发布](https://huggingface.co/davidemodolo/alphamon/tree/61c078911b3ac44dbd3bbcad9d4bdd6f5f1f0a15) [Flox 数据变更](https://github.com/smogon/pokemon-showdown/commit/e813cf649cf5757e0877be8cf5cdddf3c991e8d1)

课程适配使用 Joint 选秀，输入为截至当前决策的公开 Showdown 事件和己方请求，原生 Preview、战斗和替换均投影到实际合法菜单。两池 32×48 探测对 Joint 0/4，12 个额外卡池 96×96 为 1/24。在后者，24 次 Preview 和 237/238 次普通战斗均采用原生完整提名，另一次采用原生单槽提名与 Joint，25 次替换采用原生价值选择且无时钟事件。当前把该谱系用作序列决策对照。 [Windows 24 场整赛](benchmark_results/policy-lab/alphamon-reconstructed-rollout96-dev12/matches.json) [适配入口](pokemon_agent/research_policy/alphamon_opponent.py)

96×96 适配已接入统一 `external_matches`。用另外两个新池与冻结冠军进行四场换座，冠军 4/4，保守精确卡池区间 15.81%–100%。AlphaMon 采用原生决策完成 4 次预览、25 次普通战斗以及四次替换。对 Joint 的 24 场中 AlphaMon 战斗决策 P95 为 1.39 秒。 [统一入口结果及审查](benchmark_results/policy-lab/alphamon-reconstructed-champion-dev2/alpha-calibration-summary.json)

另核对 MIT 的 Nidozo `37db7db`，它公开了 v7 双打提示、战术顾问和选秀逻辑。它的选秀源码每方维护自己的候选名单，后续课程适配要接统一的 18 卡争抢和六选四。ABRA 的同一固定版本还提供 CHOMP 原生阵容求解器及 V2 权重，直接依赖 MEDICHAM／Arena 和后排分布模块。两个候选的停用网络边界与依赖已开始审查。 [Nidozo 固定源码](https://github.com/haggyroth/nidozo/tree/37db7dbf36e223a4352743a9d40ac6b0d2a135a0) [ABRA CHOMP 固定源码](https://github.com/willhoop/abra/tree/cc54b902730bc4993c9965f607d1d37c7b74a665/solver/chomp)

CHOMP v1 对 90 种上场组合逐格打分，再用线性规划求混合策略。上游 MEDICHAM 提供伤害区间、先制和速度等基础特征。 [CHOMP v1 源码](https://github.com/willhoop/abra/tree/cc54b902730bc4993c9965f607d1d37c7b74a665/solver/chomp/v1)

固定版本的官方运行规则只列 Champions Reg M-B 与 M-C。新增课程适配保留 CHOMP v1 的特征变换、公开权重和线性规划，由隔离的 Showdown Reg I 中立伤害计算提供基础事实，双方六人卡牌来自可见选秀。原权重的种族词表覆盖本地 48 张卡中的 28 张，剩余卡使用其自带的未知种族项。运行时从经指纹验证的精简文件集合构建，沿用 DODUO Battle 与课程 Joint Draft。 [上游规则表](https://github.com/willhoop/abra/blob/cc54b902730bc4993c9965f607d1d37c7b74a665/data/regulations.json) [课程源码](pokemon_agent/research_policy/abra_chomp.py)

72 个新池的 288 场换座完整对照中，DODUO 基线对 Joint 胜 53/144（36.81%，95% 卡池区间 29.86%–43.75%），加入 CHOMP 为 52/144（36.11%，29.86%–43.06%），配对差 −0.69 pp（−9.03 至 +7.64）。CHOMP 实际选择全部 144 次 Preview，其中 138 次不同于 Joint，Preview P95 为 22.24 ms，无 CHOMP 代选及比赛时钟事件。该对手按 ABRA 同一谱系统计，未测原版 MEDICHAM 的 Reg M-B 或 M-C 对局。 [换座结果与求解日志](benchmark_results/policy-lab/abra-chomp-doduo-dev72/report.json)

已将课程适配加入 `external_matches`。冻结冠军在另 4 个池赢 8/8，按卡池的保守精确 95% 区间为 39.76%–100%。这个样本用于验证外部对手能运行完整比赛。 [冠军接入记录](benchmark_results/policy-lab/abra-chomp-frozen-dev4/matches.json)

Pikapro 0.2.0 公开了 MIT 授权的 Rust Reg I 仿真和向量化 RL 环境。固定 PyPI Windows wheel、GitHub 发布提交及许可证和依赖清单，使用隔离运行目录。144 个新开发池以相同选招重放，对照 2,431 次选招前的己方请求和公开事件及最终胜者。Rust 引擎已用于训练。上游公开材料没有提供 mikumiku37 策略权重，外部对手计数按原有谱系统计。 [PyPI 版本与签名](https://pypi.org/project/pikapro/0.2.0/) [Reg I 核验](benchmark_results/policy-lab/pikapro-parity-dev144/report.json) [作者的策略说明](https://www.smogon.com/forums/threads/mikumiku37-a-self-play-vgc-bot-reached-1-on-the-vgc-reg-m-c-ladder.3789199/)

另外复核 `vgc-master` 的策略／价值网络和确定化同时行动 UCT。仓库未查到明确可复用的许可证，当前用公开架构作研究参考。`Ai-vgc` 的搜索索引显示了检查点说明，直接访问返回 404，暂存为发现记录。 [vgc-master 架构](https://github.com/JDub323/vgc-master)

初版适配在一侧仅余一只时，有时把上游省略的空槽当成非法整组动作，触发课程回退。当前适配补上空槽的 pass，并要求真实 Showdown 菜单接受整组动作。在额外 12 个新开发池的 48 场离线对照，原生 Preview 覆盖 48/48、Battle 覆盖 338/338，课程动作回退归零。已公布的两批付费结果来自初版桥接，保留其独立来源锁。 [当前离线覆盖](benchmark_results/policy-lab/jev-poke-legal-pass-dev12/matches.json) [信息边界测试](tests/test_external_opponent.py)

### 复现 Jev-Poke

```powershell
$local = 'D:/stats161-finalProject/pokemon/research_local'
$source = "$local/fixtures/jev-poke-9dd680a-review/jev-poke-source.zip"
$runtime = "$local/runtime-jev-poke-reproduction"
python -B -m pokemon_agent.research_policy.jev_poke_opponent --source $source --runtime $runtime
$seed = Get-Random -Minimum 1 -Maximum 530000000
python -B -m pokemon_agent.research_policy.jev_poke_controls --source $source --runtime $runtime --prior-workspace "$local/archive/registry" --seed $seed --pairs 6 --output "benchmark_results/policy-lab/jev-poke-$seed"
```

以上离线校准不调用 API。设置环境变量 `TYPESAFE_API_KEY` 后，联合对照可另用新池运行 `--controls joint --calls-per-game 8 --pairs 3`。课内冠军对照使用 `external_matches --opponent jev-poke-typesafe-course --jev-attempts-per-match 8`，同时提供本地 Ace Trainer 和 Quicksilver 测试夹具。两种运行均记录逐局模型次数和已知成本。

## 复现首个接入

```powershell
$local = 'D:/stats161-finalProject/pokemon/research_local'
python -m pokemon_agent.research_policy.external_matches --ace-trainer "$local/fixtures/strength-ace-b74574a" --quicksilver "$local/fixtures/quicksilver-hok-public" --source "$local/fixtures/poke-env-bab3673-source" --prior-workspace "$local/archive/registry" --seed 48736100 --pairs 8 --output benchmark_results/policy-lab/poke-env-new
```

校准适配的 Battle 实现独立于 Ace 和 Quicksilver，近似复现上游的伤害排序与逆相性换人。它同时比较两个合法槽位来避免重复换入，使用本地动作定义、己方公开/自有属性及粗略估计，省略上游单打设置招式逻辑。整赛结果覆盖这一明确的本地适配。扫描没有安装候选仓库依赖，也没有执行第三方脚本。

后续强度验收需要对每种谱系登记规则版本、允许观察字段、依赖锁、第三方权重和阶段替补实现，并完成带时钟的换座整赛。用于训练和选择候选的适配保留开发标记，独立盲测另锁定完整对手清单，其中保留训练未见过的来源。

## 复现两种原生策略适配

下列命令在研究工作树的 `pokemon` 目录运行。运行时目录首次构建后可重复使用。VGC-Bench 提取经校验的 34 个离线文件。ChampTeams 使用 Node 24 的 TypeScript 转换器直接编译所需文件。

```powershell
$local = 'D:/stats161-finalProject/pokemon/research_local'
$vgc = "$local/fixtures/vgc-bench-d79f953-review"
$arena = "$local/fixtures/champteams-17af6f0-review"
$ace = "$local/fixtures/strength-ace-b74574a"
$quicksilver = "$local/fixtures/quicksilver-hok-public"
python -m pokemon_agent.research_policy.vgc_bench_observation --source $vgc --runtime "$local/runtime-vgc-parser"
python -m pokemon_agent.research_policy.champteams_opponent --source "$arena/champteams-source.zip" --runtime "$local/runtime-champteams-arena" --quicksilver $quicksilver
python -m pokemon_agent.research_policy.external_matches --opponent vgc-bench-bc-course --source $vgc --runtime "$local/runtime-vgc-parser" --ace-trainer $ace --quicksilver $quicksilver --prior-workspace "$local/archive/registry" --seed 48748900 --pairs 8 --output benchmark_results/policy-lab/vgc-bench-reproduction
python -m pokemon_agent.research_policy.external_matches --opponent champteams-arena-course --source $arena --runtime "$local/runtime-champteams-arena" --ace-trainer $ace --quicksilver $quicksilver --prior-workspace "$local/archive/registry" --seed 48749100 --pairs 8 --output benchmark_results/policy-lab/champteams-reproduction
```

### 复现 RotomAI

```powershell
$rotom = "$local/fixtures/rotomai-3cdc430-review"
$rotomRuntime = "$local/runtime-rotomai-new"
python -B -m pokemon_agent.research_policy.rotomai_opponent --source $rotom --runtime $rotomRuntime
python -B -m pokemon_agent.research_policy.rotomai_controls --source $rotom --runtime $rotomRuntime --parser-source $vgc --parser-runtime "$local/runtime-vgc-parser" --prior-workspace "$local/archive/registry" --seed 48752700 --pairs 12 --output benchmark_results/policy-lab/rotomai-reproduction
```

### 复现 ABRA DODUO

```powershell
$abra = "$local/fixtures/abra-cc54b90-review"
node pokemon_agent/research_policy/abra_review.cjs $abra node_modules/pokemon-showdown
$seed = Get-Random -Minimum 1 -Maximum 530000000
python -B -m pokemon_agent.research_policy.external_controls --opponent abra-doduo-course --source $abra --parser-source $vgc --parser-runtime "$local/runtime-vgc-parser" --prior-workspace "$local/archive/registry" --seed $seed --pairs 12 --output "benchmark_results/policy-lab/abra-$seed"
```

### 复现 CHOMP v1 阵容与 DODUO 战斗的课程适配

```powershell
$chomp = "$local/fixtures/abra-chomp-cc54b90-review"
$seed = Get-Random -Minimum 1 -Maximum 530000000
python -B -m pokemon_agent.research_policy.abra_chomp --source $chomp --battle-source $abra --parser-source $vgc --parser-runtime "$local/runtime-vgc-parser" --prior-workspace "$local/archive/registry" --seed $seed --pools 72 --output "benchmark_results/policy-lab/chomp-control-$seed"

$seed = Get-Random -Minimum 1 -Maximum 530000000
python -B -m pokemon_agent.research_policy.external_matches --opponent abra-chomp-v1-doduo-course --source $chomp --battle-source $abra --parser-source $vgc --parser-runtime "$local/runtime-vgc-parser" --ace-trainer $ace --quicksilver $quicksilver --prior-workspace "$local/archive/registry" --seed $seed --pairs 4 --output "benchmark_results/policy-lab/chomp-frozen-$seed"
```

### Nidozo 双打顾问

Nidozo 公开了八个相互依赖的双打评分模块。这次接入保留 MIT 许可证，逐个验证源码哈希，并在隔离的 Python 名称空间中重用原生顾问与目标评分。课程 Joint 执行 Draft 和 Preview。Battle 由课程适配器在合法联合菜单中组合原生分数并确定落子。顾问输入使用己方请求和公开事件。完整 Nidozo 的 LLM 策略、提示与选秀器未进入本次运行。 [固定源码](https://github.com/haggyroth/nidozo/tree/37db7dbf36e223a4352743a9d40ac6b0d2a135a0) [适配实现](pokemon_agent/research_policy/nidozo_opponent.py)

96 个新池对 Joint 和 Tactical 各换座 192 场，顾问各胜 **1/192（0.52%，95% 卡池自助区间 0.00%–1.56%）**。3,822 次 Battle 全部使用顾问评分，处理 204,594 项合法联合选项，零回退和时钟事件。两组 Battle P95 分别为 0.98 和 0.97 ms，完整批次墙钟 14.81 秒，API 花费 USD 0。该适配用于校准，强手验收名单继续单独维护。 [完整对局](benchmark_results/policy-lab/nidozo-native-dev96/matches.json) [Windows TUI 实跑](benchmark_results/policy-lab/console-chomp-nidozo-v1.json)

```powershell
$nidozo = "$local/fixtures/nidozo-37db7db-review"
$seed = Get-Random -Minimum 1 -Maximum 530000000
python -B -m pokemon_agent.research_policy.external_controls --opponent nidozo-native-adviser-course --source $nidozo --runtime "$local/runtime-nidozo-37db7db" --parser-source $vgc --parser-runtime "$local/runtime-vgc-parser" --prior-workspace "$local/archive/registry" --seed $seed --pairs 96 --controls joint tactical --output "benchmark_results/policy-lab/nidozo-$seed"
```

### 强策略权重复查

VGC-Bench 官方公开模型的 `results` 目录目前只列出行为克隆的日志和权重。其论文中的 PPO、虚构自我对弈与双重预言机检查点尚无可核实的发布来源。Ai-vgc 的搜索索引仍显示自我对弈和单回合搜索，GitHub 直连及连接器继续返回 404，许可和模型重现性尚未确认。 [VGC-Bench 论文](https://arxiv.org/abs/2506.10326) [发布目录元数据](https://huggingface.co/api/models/cameronangliss/vgc-bench-models/tree/main/results) [Ai-vgc 项目](https://github.com/Nisanth-Nimashakavi/Ai-vgc)

Jaxcalibur 的作者报告约 8.5M 参数和近一亿场自我对弈，采用实体类别分开的网络层和处理随机状态的同时行动搜索。作者明确暂缓发布代码与权重，训练赛制为 Gen 9 随机单打，保留为规模、表示与搜索的架构参照。RotomArena 公开的两个主基准均为单打。 [Jaxcalibur 技术记录](https://jaxcalibur.github.io/) [作者发布决定](https://www.smogon.com/forums/threads/jaxcalibur-a-gen-9-randbats-bot-that-reached-1-on-the-ladder.3787537/page-4) [RotomArena 赛制](https://rotomarena.org/benchmarks/)

**pkmn** 的固定提交公开了 Reg I 回放到结构化标注的训练流程。许可与可运行的完整权重尚待确认，列为数据流程研究参考。 [固定项目](https://github.com/boyd-christiansen/pkmn/tree/1064608fa71903aba923156266ea3db3b7e17888)

### Champions Lab 的课程适配

固定提交 `09d5998` 的 19 份策略、规则和许可文件逐一匹配 Git blob。隔离运行时只写入经过检查的 TypeScript 和 `@smogon/calc 0.12.0` 编译模块。安装过程只做字节校验和文件复制。原生策略出自独立项目，Fast 与 Search 共用同一谱系。 [固定源码及许可](https://github.com/joshuamatalon/champions-lab/tree/09d59984631dd2a45fb21700970c65ee24cf7d0f) [源码清单](benchmark_results/policy-lab/champions-lab-source-review-v1.json) [依赖核验](benchmark_results/policy-lab/champions-lab-calc-review-v1.json)

上游赛制为 Champions Reg M-C，使用 Mega、Stat Points 和公开队表。课程版以 Tactical 选秀，使用 Gen 9 伤害、EV、IV 和等级计算并关闭 Mega。原生 Preview 运行双方各 15 个带四组合的矩阵。Battle 分为原生联合启发式，以及在公开信息重建的一个假设状态上对 4 个候选、3 个对手回复做逐格单样本搜索。假设模拟借用已审查的 Quicksilver 重建，分支种子从可见历史派生，每格独立。真实动作从公开的合法菜单投影。测试替换了实际隐藏后备队和实际战斗种子，适配器收到的参数和动作均相同。 [Python 适配](pokemon_agent/research_policy/champions_lab_opponent.py) [Node 决策](pokemon_agent/research_policy/champions_lab_worker.cjs) [信息边界测试](tests/test_external_opponent.py)

64 个新开发池的 512 场早期校准中，Fast 对 Joint 和 Tactical 分别胜 86/128、93/128，Search 分别胜 98/128、96/128。搜索的配对差分别为 +9.38 pp（95% 区间 −0.78 至 +19.53）和 +2.34 pp（−7.03 至 +11.72）。512 次 Preview 均使用原生选择。Fast 在 10 次强制换人请求上回退。桥接使用真实己方的强制换人标记后，重放受影响的五个开发池共 20 场，错误从 10 次降为 0。 [早期校准](benchmark_results/policy-lab/champions-lab-fast-v-search-dev64/matches.json) [请求修复复现](benchmark_results/policy-lab/champions-lab-forced-switch-replay.json)

修复后另抽 96 个开发池，共 768 场完整换座。Search 对 Joint 为 **133/192（69.27%，95% 卡池区间 63.02%–75.00%）**，对 Tactical 为 **141/192（73.44%，67.19%–79.17%）**。Fast 分别为 126/192 和 130/192。配对搜索差为 +3.65 pp（−4.17 至 +11.46）与 +5.73 pp（−2.60 至 +14.06）。Search 使用原生策略完成 3,048 次 Battle 请求，搜索改变了其中 1,773 次动作。两组均无时钟事件或 Node 错误。可作为独立对抗来源。当前胜率只适用于课程适配。 [修复后逐局对照](benchmark_results/policy-lab/champions-lab-calibration-dev96/matches.json)

冻结冠军在另 16 个开发池以 **31/32（96.88%）** 胜 Search。95% 卡池自助区间为 90.63%–100%，较保守的卡池精确区间为 69.77%–100%。完整批次 314.84 秒，没有非法动作或时钟事件。此规模用于识别对手强度和校准，后续独立验收不复用这些卡池。 [完整比赛](benchmark_results/policy-lab/champions-lab-champion-dev16/matches.json)

### 新开源线索的可复现性

**mewstruck** 的发布库以 MIT-0 提供 Reg M-C 的网络定义、搜索和方法文档。固定提交的 agent 明确需要仓库未附带的检查点，竞技评测页登记的是 macOS ARM64 工件。已核验许可证、方法和两份策略源码的 Git blob。本地 Windows 课程评测尚未接入。 [固定源码](https://github.com/pkmnbotguy/pkmn_stuff/tree/68b3874ad79b987bc384850550679d1c4e7e0216) [工件登记](https://ai.pkmn.cc/projects/mewstruck/) [来源核验](benchmark_results/policy-lab/external-mewstruck-source-review-v1.json)

**Ninjask** 为 MIT 授权的 Champions Reg M-C Rust 模拟器，提供 Windows x64 和 macOS ARM64 Python wheel。当前发布范围与课程 Reg I 不同，项目也没有随附竞技策略，登记为候选模拟基础设施。**Ai-vgc** 搜索索引显示最近列出了公开权重，但 GitHub 直连和 API 仍返回 404，无法锁定源码与权重。 [Ninjask 固定源码](https://github.com/dcabatin/Ninjask/tree/8a59175f3915771285cd16fce5d7f788610ff242) [Ai-vgc 项目](https://github.com/Nisanth-Nimashakavi/Ai-vgc)

**p0** 的 MIT 项目公开了 48 决策历史窗口、跨局摘要和顺序选择双槽动作的合法掩码。文档中的训练入口依赖 POSIX 文件锁，使用 Champions Reg M-C 公开队表的三局两胜，并要求另备阵容资源。核查时没有 GitHub Release 或可验证的公开权重。已把谱系加入发现器；给它训练课程专用权重将是另一个明确标注的对照。 [p0 项目](https://github.com/akkshay0107/p0) [p0 发布记录](https://github.com/akkshay0107/p0/releases)

**Felipe Molino 的 VGC 自我对弈项目**公开了预登记评估、M4 上的 PPO 学习和同时间搜索对照。其公开报告在自有旧引擎对战中给出融合策略的 1,000 场成绩，并记录缩短每步预算时的退化。未取得可独立加载的固定源码及权重，作为算力和部署方法的参照。 [实验设计](https://felipemolino.com/papers/vgc-selfplay-design/) [作者的实测结果](https://felipemolino.com/#research)

**Poke-VGC-Lead-Calculator** 的公开项目说明提供 Reg M-A 首发预测，包含 TypeScript/Python 界面与 .lp 模型。仓库根目录当前未看到许可或发布版本，说明未提供完整 Battle 策略，登记为阵容预测参考。另行复查 Ai-vgc 的仓库与发布页，两处直连继续返回 404，搜索索引中的权重暂未核实。 [首发预测项目](https://github.com/Cpreister109/Poke-VGC-Lead-Calculator) [Ai-vgc 发布页](https://github.com/Nisanth-Nimashakavi/Ai-vgc/releases)

**VGC-Bench 的 philmantatsky 分支**固定到 `56f6710`。MIT 源码公开，并有带 SHA-256 及 12,132 维知识观测规格的终局价值头元数据。登记的冠军 PPO 政策文件在此提交返回 404，公开 Releases 未发现补充权重。终局价值头作为价值校准参照，分支按 VGC-Bench 谱系登记。Ai-vgc 的缓存脚本说明模型发布来自旧仓库名 `nimnim111/ai-vgc`，该地址与 `models-v1` 实际发布页均返回 404。未运行外部下载脚本。 [固定许可证](https://github.com/philmantatsky/VGC-Pokemon-Showdown-AI/blob/56f671086c18c585617e14c90dcccf30c3ae5bcd/LICENSE) [价值头元数据](https://github.com/philmantatsky/VGC-Pokemon-Showdown-AI/blob/56f671086c18c585617e14c90dcccf30c3ae5bcd/results_outcome_v2h/outcome_value.zip.metadata.json) [Ai-vgc 发布线索](https://raw.githubusercontent.com/Nisanth-Nimashakavi/Ai-vgc/main/scripts/get_models.sh)

另外核查两份 Pokémon Champions 双打源码。Alex Zhang 的 `pokemonbot` 公开了 Reg M-B 的私有队表分析与 Showdown 对照设计。Jyotshak 的 `pokemon-champions-ai` 已加入规则伤害启发式与玩家视角回放，提交说明将其定位为自我对弈基线。两个固定提交的根目录均未核实可复用许可证，登记为方法参考。 [pokemonbot 固定版本](https://github.com/alexzhangryan/pokemonbot/tree/8a8a197b061a4a8c322fa02a379ac2c8f1b7f4d9) [启发式与回放提交](https://github.com/jyotshak/pokemon-champions-ai/commit/c8bcacd1e077a03b93cb2da6cf4dd92b0766cacf)

### 竞技目录和论文的可复现性复核

Diagenesis 在 pkmn.ai 目录登记为 VGC 项目，列出 JavaScript、Rust 和 Showdown。截至复查，目录及项目索引没有公开的策略源码、许可证或可下载 checkpoint，继续保留发现记录。Porimon 论文中的长期战术复盘和短期上下文检索可作 LLM 设计参考，论文实测格式为 Gen 8 Random Battle。两条线索本批没有进入课程整赛。 [竞技项目目录](https://ai.pkmn.cc/projects/#diagenesis) [Porimon 原论文](https://arxiv.org/html/2609.32544)

另核对了 `colefoster/vgc-engine` 的公开说明。它将 Gen 9 doubles 作为前期目标，项目自报处于 pre-alpha。说明指向名为 mimikyu 的学习流水线，公开的能力证据主要是模拟器兼容性，待找到可核验的策略工件后再列入对手池。 [原生引擎文档](https://github.com/colefoster/vgc-engine)

新的阵容三组对照另测了 Ace Trainer 代码版与 Pivot Pressure。原作者的代码版用确定性评分作为每阶段的决策，并在无模型时将这条正常路径计入 `fallbacks`。Pivot Pressure 是课程适配中的压力变体。两组结果分别报告，谱系统计沿用同一个 Ace Trainer 来源。 [原作者代码版](https://github.com/holmjames/ace-trainer-claude/blob/b74574a/agent/versions/code_only.py) [本地逐局结果](benchmark_results/policy-lab/native-preview-cross-ace-pivot-dev6/matches.json)

### EliteFurretAI

已登记 MIT 项目 EliteFurretAI 及先前的 reuniclusVGC DQN 项目。后者的作者已将开发转至前者，两者沿用同一谱系。EliteFurretAI 公布了 30.9M 三头 Transformer 的训练方法，价值头以随回合变化的权重融合局面评价、短期后续局面及终局结果。联赛训练文档允许使用历史权重、启发式、VGC-Bench 和专门训练的反制策略。 [固定实现及许可证](https://github.com/caymansimpson/EliteFurretAI/tree/ebee08a1dddfe41069ef70a288c27e49ff79c117) [监督标签](https://github.com/caymansimpson/EliteFurretAI/blob/ebee08a1dddfe41069ef70a288c27e49ff79c117/src/elitefurretai/supervised/SUPERVISED.md) [固定 DQN 项目](https://github.com/caymansimpson/reuniclusVGC/tree/810848438709e1ed9c1665650128e02fb63170b5)

上游文档声明该权重未公开，固定权重路径查询返回 404，发布页无已列出的发布包。依赖还引用上游的本地 `../poke-env`，正式对照需要验证该依赖和模型词表匹配。本批仅审查来源与依赖，没有运行上游代码。 [逐项核验](benchmark_results/policy-lab/elitefurret-external-source-review-v1.json) [发布页](https://github.com/caymansimpson/EliteFurretAI/releases)

两条 GitHub 检索联合返回五个不同仓库，EliteFurretAI 和 reuniclusVGC 合为一个谱系。ECE1508Project 使用 VGC-Bench 的轨迹和编码器切出两边只剩两个宝可梦的残局，以 Double DQN 单独训练。作者说明其残局强度接近 MaxBasePower，课程完整三阶段仍需另行适配，固定提交根目录许可证未确认。MLOps Engine 的许可证限制竞赛用途，当前只留作方法索引。另一个公开项目使用固定阵容单打做 PPO 风险对照。 [合并扫描](benchmark_results/policy-lab/external-discovery-lineages-v1.json) [ECE1508Project](https://github.com/TemurAscendancy/ECE1508Project/tree/5419cee2adc83f32a891c693f0dd44ee47989ad7) [MLOps Engine 固定许可证](https://github.com/ayman-codes/game-theoretic-rl-mlops-engine/blob/14fe604b894c92ac035ead1e382f6f0bbaf82ceb/LICENSE) [单打风险对照](https://github.com/Kabir1607/RL_MidSem_Kabir_Aarush/tree/7d591bbcd6eb887e096679e4aabe812b7aa976cb)

Nessie123 的作者报告在 Reg M-C 公开队表中用带搜索的自我对弈训练，并加入天气、场地、生存期和未来动作等辅助监督。作者描述的拟发布对象是分析工具，本次未核实可本地加载的对战权重和许可。PokaiTrainer 的发表版本也说明计划暂缓公开现行赛制的检查点。两者继续作为策略与训练方法参照。 [Nessie123 作者说明](https://www.smogon.com/forums/threads/nessie123-an-ots-vgc-bot-that-topped-the-reg-m-c-bo3-ladder.3789213/) [PokaiTrainer 原论文](https://arxiv.org/html/2608.29197v2)
## 追加的 VGC 对手可复现性核查

**RotomDotExe** 的作者报告 Reg M-C 最高第 16 名，说明先做自我对弈，再用约 6,000 场公开玩家对局学回复分布，并对可能回复做数回合搜索。未在作者报告或公开项目登记中找到可在 Windows 使用的源代码、许可证或检查点。本轮将其登记为对手预测与搜索的公开案例。 [作者的技术报告](https://www.smogon.com/forums/threads/rotomdotexe-a-vgc-bot-i-created-with-almost-no-machine-learning-background-and-hit-top-20-on-the-m-c-ladder.3789518/)

**incinference** 公开登记为 poke-engine-doubles 上的 Python／Rust 策略，发布项为 Darwin ARM64 工件。该次核查的登记里仍无完成的竞技场对局。尚未取得带许可证的策略源码或 Windows 工件。 [项目与工件登记](https://pkmn.ai/projects/incinference/)

### pkmn.ai VGC 榜单接入发现器

公开 VGC 榜单现有已完成场次。对 2026-11-28 的原始榜单运行新发现器，解析七条活跃版本，按项目去重后为六条线索。Mocca 的两个版本共用一个项目条目。保留榜单版本、项目页、临时评级标记、公开换座战绩，以及在榜单明确发布的策略仓库链接。只获取公开 HTML，扫描不下载或运行任何对手工件。 [榜单](https://pkmn.ai/arena/ladders/vgc/) [赛事记录](https://pkmn.ai/arena/battles/) [本地登记](benchmark_results/policy-lab/public-terminal-arena-discovery-v1.json)

新登记的 Mocca、False Wipe 与 Chimera 仍待核验策略谱系。该快照只有 mewstruck 出现明确源码链接，仍沿用先前对独立完整权重的核查。其他项目和榜单工件均待确认许可证、可审查源码及 Windows／课程规则兼容性。当前赛场采用 Champions Reg M-C，与课程 Draft 的规则不同。 [项目目录](https://pkmn.ai/projects/) [Mocca](https://pkmn.ai/projects/mocca/) [False Wipe](https://pkmn.ai/projects/false-wipe/) [mewstruck 源码](https://github.com/pkmnbotguy/pkmn_stuff)

### 新一轮训练与搜索项目核查

本地匿名扫描尝试受 Windows 进程的出网限制，使用 GitHub 连接器补扫三条不同查询，按仓库 ID 合并为 24 个公开项目线索。按固定提交核查下面的候选，目前均未进入课程完整对战。 [扫描失败记录](benchmark_results/policy-lab/distribution-qualification-v57-rerun/external-discovery.json) [补扫与源码指纹](benchmark_results/policy-lab/distribution-qualification-v57-rerun/external-discovery-connector.json)

- **Joshua Liu 和 Carol Li 的 Reg M-B 规划器**用本地 PPO 给出双方候选，在八个隐藏假设上评估三回合。作者报告对公开 VGC-Bench BC 在 8,192 场固定阵容换座中胜 85.07%，95% 区间 81.86%–87.85%。对独立训练的 PPO 为 80.00%。保留为 VGC-Bench 生态内的规划研究参考。固定提交提供逐场结果和权重指纹，两个所需 PPO 权重路径及根目录许可文件的查询返回 404。其评测为 Reg M-B 固定已带队伍，和课程的公开 Draft 不同。 [固定报告](https://github.com/joshcliu/pokemon-battle-rl/blob/51fabd3e5a5f1bbb3c6d5555ce67e1f85c5c5932/results/sketch5-mb-opponent-search/README.md) [复现说明](https://github.com/joshcliu/pokemon-battle-rl/blob/51fabd3e5a5f1bbb3c6d5555ce67e1f85c5c5932/docs/vgcbench.md)
- **Tyrtlebot**用公开信息构建单回合近似收益矩阵，以采样 CFR 求联合行动。同仓库另有 Pikapro 0.1.0 上的 PPO 训练路线，原 CFR 的 Preview 用随机合法选择。上游依赖固定且可审查，自身许可尚未查到，记录为策略原型。 [固定架构与限制](https://github.com/tyrtleli2025/tyrtlelibot/tree/3543414ad67398c8995e724fafac5e5307ca3a9d)
- **Project Porygon** 使用 C 实现 GRU、分槽动作打分、联合合法性和锚定 PPO，主要针对 Gen 9 随机双打。仓库的许可文件待核实。**Areneon** 的 Apache-2.0 许可已核实，该项目公开说明仍处于基础设施阶段。分别登记为循环策略和离线训练设施线索。 [Porygon 固定版本](https://github.com/CouchPugtato/Project-Porygon/tree/10221d93e43a90069dc649af90f038e17bcc2190) [Areneon 固定版本](https://github.com/piglor/areneon/tree/dd4681a62f0fe863b6dd8cf8f04dfd4d20b2e1c0)
- **mewstruck** 的新技术报告补充了 17.41M Transformer、联赛 PPO、基于搜索的专家迭代和闭表信念重建。作者自报的训练规模来自其 Champions 模拟器。新报告与历史工件属于同一谱系，Windows 课程适配仍待可用工件。 [固定技术报告](https://github.com/pkmnbotguy/mewstruck-vgc/blob/9d677dd6ae1404b501d2ae4f0119dae48fa6e0ec/README.md)

### 外部谱系用于实战复验和训练

ABRA DODUO 课程适配加入了锁定 100.82M 的复验，共 6 个新池，冻结、影子和执行组各胜 12/12。Champions Lab Search 课程适配在另外 16 个新池提供 172 个可映射的实战决选菜单和 11,624 条模拟续局，加入原 Ace、ABRA 两谱系训练。两批对应不同卡池，三谱系训练报告继续保留 Quicksilver 独立留出。 [五对手复验](benchmark_results/policy-lab/distribution-replication-v58/audit.json) [训练源赛](benchmark_results/policy-lab/distribution-replication-v58/new-labels/report.json) [三谱系效果](benchmark_results/policy-lab/distribution-replication-v58/third-family-transfer.json)

交叉续局实验中，ABRA 和 Ace 共有 24 个新训练来源池，公开 Quicksilver 和 Champions Lab 另提供 20 个新留出池。四组各由冻结冠军换座跑完来源赛。历史辅助轨迹包含 Champions Lab 与 EZPE，前者的结论限定为新卡池和新配对标签留出。完整对局另抽新池，同时纳入 Ace 与同谱系 Pivot，按对手分别报告。 [来源赛指纹与样本量](benchmark_results/policy-lab/crossed-terminal-v59/pool-audit.json) [完整对局注册](benchmark_results/policy-lab/crossed-terminal-live-v59/design.json)

v60 新查的 Nasty Plot 在 `@pkmn/sim` 上实现了同时行动 DUCT。仓库可读，根目录三种常见许可文件查询均返回 404，保留为方法线索。VGC Coach 的 Apache-2.0 已核实，项目提供选队、首发和复盘辅导，未找到可在 Showdown 独立执行的战斗策略。Ai-vgc 的项目索引仍可见，项目元数据与 Releases 直连仍返回 404。 [Nasty Plot 战斗源码](https://github.com/gong8/nasty-plot/tree/main/packages/battle-engine/src/ai) [VGC Coach 许可证](https://github.com/NoahJenkins/vgc-coach/blob/main/LICENSE) [Ai-vgc 发布页](https://github.com/Nisanth-Nimashakavi/Ai-vgc/releases)

本地保存的 MIT `gary5876/vgc-ai` 提交再次核对了比赛入口。默认 Battle 是固定随机通道的一步启发式前瞻。策略组同时包含更慢的树搜索和 minimax 组队。原版使用抽象 vgc2 规则，所依赖的 GitLab 提交仍待取得可审计的副本。该项目继续作为不同赛制的参考，暂无课程整赛成绩。 [固定项目](https://github.com/gary5876/vgc-ai/tree/c130859be78cf8afafc70ad68814b7164028541d) [原框架](https://gitlab.com/DracoStriker/pokemon-vgc-engine)

**Poke-RL** 的公开评测采用 Champions Reg M-C Battle Stadium Singles，预览从六选三，包含 Mega。**Chronoquazicalar** 发布 Gen 9 Random Battles 的 JAX 策略与搜索。这两项归档为训练与搜索方法参照，课程外部对手统计仍采用实际接入的双打版本。 [Poke-RL 赛制与结果](https://github.com/MSalman5230/Poke-RL) [Chronoquazicalar 架构](https://github.com/TurboRx/Chronoquazicalar)

**PokéChamp v1.2.0** 的官方双打代码已找到。固定版本的 `team_util.get_llm_player` 为 VGC 创建 `LLMVGCPlayer`。它在同一 Preview 选出四只，Battle 的 `io` 路径分槽填写动作，并处理目标与强制换人。课程适配需要透传本地玩家视角，将输出映射到真实的联合合法菜单并关闭聊天发送。后端需使用既有费用计量，并限制重试和总时钟。本批完成许可和六个固定源码文件的 blob 检查。 [发布说明](https://github.com/sethkarten/pokechamp/releases/tag/v1.2.0) [双打策略](https://github.com/sethkarten/pokechamp/blob/f5c359e166625bc1d2955aeaf9c90188b1243550/pokechamp/llm_vgc_player.py) [源码审查](benchmark_results/policy-lab/external-pokechamp-vgc-review-v1.json)

**Hardread** 的项目目录把该模块命名为 VGC。其权重的模型卡确认训练赛制为 Gen 4 OU 单打，对手是随机策略，登记为 LLM 强化学习和奖励塑形参考。旧版 **pokemonDoubleBattlesIA** 公开了 Gen 8 Series 7 双打规则策略和自编评测，项目页未找到许可文本，登记为历史方法来源。 [Hardread 权重赛制](https://huggingface.co/Atharva2099/openenv-smogon-rl) [Gen 8 项目源码](https://github.com/skyocrandive/pokemonDoubleBattlesIA)
