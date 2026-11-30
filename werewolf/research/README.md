# 14 人狼人杀 Agent 研究

## 规则与候选版本

正式配置为 14 人、3 狼、1 预言家和 10 村民。评分采用课程正式规则，好人胜负为 +1 和 0，狼人胜负为 +2 和 −1，出局玩家也按阵营结算。平台的通用结算接口有另一套分值，因此实验按胜方和角色重算课程分。课程演示的 7 人配置仍适用于小桌 Testing。弃权由动作标签识别，Player7 在 14 人局是正常目标。

- 本地正式规则见 `../参考材料/Final_Project_Tournament_Rules_14_Teams.pdf`。课程技术要求见 `../参考材料/AI Agent Games_ Rules and Self-hosted Play.pdf` 第 13 页，LLM 必须能影响对局动作或发言。
- 平台行为包括首夜无人出局、白天隐藏投票、唯一最高票出局、狼人夜票平手取最小座位、三天连续无人出局判狼队获胜。投票阶段的状态会清空 `new_messages`，Agent 通过 `get_messages` 补读座位可见的讨论尾部。[狼人杀 API](https://api.altruagent-game.com/skill/werewolf) · [MCP API](https://api.altruagent-game.com/skill/mcp) · [平台 Agent 指南](https://platform.altruagent-game.com/tournament/agent-guide)
- 候选版本把翻牌和真实查验作为硬约束，按开局狼数枚举可能配置。投票与玩家口供只调整相对权重。按天记录公开投票意向和当前局证据，抑制同一天发给相同对象的近重复发言。正式候选由 DeepSeek Flash 选择所有存在多个选项的动作并生成讨论。程序负责合法性检查、截止时间和出错时的保底动作。
- 冻结基线在本地分支 `codex/werewolf-baseline`（`8b7b901`）。实验读取最后一次修改狼人杀的 Git 提交 `3900c9b`。为隔离策略差异，基线也用同一 DeepSeek 配置，且各版本都从空的跨局对手历史开始。原来在练习局积累的静态 `lessons.md` 在两边都保留。

## 公开研究与取舍

| 来源 | 可迁移的方法 | 本项目的使用范围 |
|---|---|---|
| [AIWolf 第五届优胜 Agent 源码](https://aiwolf.org/en/archives/2954) · [官方结果海报](https://sigdialinlg2023.github.io/static/posters/INLG2023/136.pdf) | pronto 的角色配置搜索和弱化开场站票，gotsumori 从讨论向投票集中，ddhb 用经验证的行为记录辅助推断 | 只使用本局事实和弱行为证据。当前角色数足以精确枚举。ddhb 的跨局条件频率需要更多对局和更完整的真值。 |
| [Xu 等，ICML 2024](https://proceedings.mlr.press/v235/xu24ad.html) | 将事实、待核实口供、推断分开。由 LLM 生成行动候选，独立策略从候选中选择，用对手种群训练并进行消融 | 采用事实分层和多策略对照。论文的 7 人、有医生赛制中，夜间救人和首夜刀人影响策略；训练所得策略不适用。论文项目页提供案例，本次未找到作者公开的实现。 |
| [DeepWolf](https://github.com/JuneQQQ/deepwolf/tree/cc7e8f4) | 固定种子、对手和阵营，按座位可见性保存事件 | 将单座位替换配对并拆为三个角色，按课程随机角色权重汇总。 |
| [AI Werewolf](https://github.com/JJJayden-Yang/ai-werewolf/tree/816fda3) | `ContextAssembler` 隔离可见事件，事件和信念可以单独审计，评估使用 Brier 分数 | 私聊只给发送者与收件者，真实身份只用于评估。测量好人的信念误差和逐票决策质量。 |
| [Jin 等，NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/8cea78701eb986f3ec357eb9b7c6badd-Paper-Conference.pdf) · [ONUW 源码](https://github.com/KylJin/Werewolf/tree/4daf873) | 将每次发言视为一次战术选择。证据、质询和防守可以选择性使用，模型负责组织语言 | 提供揭露、质询、表明投票意向和结束发言的简短策略，并与移除此部分的版本配对。ONUW 只有一夜且能换身份，CQL 策略和已训练权重保留在论文赛制。 |
| [Quicksilver-HOK 的狼人杀源码](https://github.com/abubakarsiddik31/quicksilver-hok/tree/198ee85c350ef06e0239afe8ae83563f3035da43/werewolf) | 结构化信念、受限候选的 Jev 离散决策、语言生成与投票分工 | 实验比较 Jev 接管动作并保留 DeepSeek 发言。参考实现的 7 座及固定两狼配置、孤立预言家声称的高置信指令均需重新验证。 |

## 实验设计

每一配对固定发牌、焦点座位、对手构成和第一轮发言顺序，只替换焦点 Agent。其余 13 座由证据型、结盟型、怀疑型、假跳型和模型型策略的不同组合组成。两组留出使用不同种子及对手组合。第一组含最多两座 Jev 出票对手，第二组含一座 Jev 和一座能自主发言、投票的 DeepSeek 对手。每场模拟都通过 `choose_action` 和 `choose_message` 执行候选的真实入口。

对照包括历史版本、只修角色数与弃权提示的历史版本、移除数值软推断、移除讨论协作模块，以及以 Jev 替换候选动作模型。移除数值软推断仍保留真实查验、翻牌及给 LLM 阅读的投票和发言。移除讨论模块仍可正常发言。测试没有训练模型或反复调权重。

每局记录关键票、投狼比例、预言家的有效查验、Brier 分数、逐字重复发言和调用结果。若移除焦点座位的一票会改变当天出局结果，则记为关键票。同时单独计数因此促成的阵营有利出局。课程期望分按 `(10 × P村民胜 + P预言家胜 + 3 × (3 × P狼人胜 − 1)) / 14` 算。配对区间以种子为重采样单位，同一发牌种子的各角色和阵容随整组抽样。区间反映这些对手与种子的波动。

## 实验结果

336 场含所有消融，每个主要版本有 84 场。下表使用严格缓存回放。初次在线运行时，同一个提示可能并发获得不同的模型响应。缓存现按提示串行并共享返回值。混合留出相对历史基线的点估计因回放修正而转为负值。

| 对手组 | 每角色配对数 | 历史版本期望分 | 新版期望分 | 新版减历史版本的 95% 区间 |
|---|---:|---:|---:|---:|
| 两种规则对手阵容 | 12 | 0.577 | 0.482 | [−0.363, +0.131] |
| 假跳阵容与 Jev | 8 | 0.152 | 0.500 | [−0.054, +0.759] |
| Jev 与 DeepSeek 混合阵容 | 8 | 0.482 | 0.411 | [−0.214, 0.000] |
| 两组留出合并 | 16 | 0.317 | 0.455 | [−0.067, +0.388] |
| 全部 | 28 | 0.429 | 0.467 | [−0.135, +0.219] |

全部配对中，村民胜场从 14/28 到 15/28，预言家从 13/28 到 18/28，狼人为 11/28 对 11/28。两组留出对应为 6/16 到 7/16、5/16 到 8/16、6/16 到 8/16。预言家查中狼从 30/72 次到 36/69 次。新版村民投中狼从 45/67 降至 37/72，跟上最终出局票从 31/67 升至 55/72。直接促成有利出局的关键票太少，无法支撑单票影响的结论。

- **发言去重可复现。** 同一天、同一焦点 Agent 的逐字重复由 37/446 降至 0/344。移除讨论协作模块在两种规则阵容中由 0.482 降至 0.417，在混合留出中由 0.411 升至 0.554。预言家在这两组中都受益，混合桌的狼人则输掉更多。该消融同时移除了讨论提示、投票意向及去重。
- **数值软证据暂未改善胜负。** 在两种规则阵容与混合留出的 60 个配对中，移除软评分未改变任何胜负。好人 Brier 分数多有小幅改善，取样会随局势而变化，不能据此证明权重已校准。
- **Jev 适合充当不同风格的对手。** 假跳留出中，Jev 接管动作时为 0.321 分，DeepSeek 全程决策为 0.500 分。混合留出中，只修 14 人配置的历史对照为 0.384 分，新版为 0.411 分，区间为 [−0.214, +0.295]。
- **候选保留 DeepSeek Flash。** 在 84 场主对照的回放中，883 次焦点模型尝试出现一次供应商错误和两次被判无效的响应（包括该错误），重试后没有发生策略保底。规则、可见性和去重已经有针对性测试。全库测试在 `DRY_RUN=1` 下 836 项通过，另有一项 Red Alert 测试在冻结基线也失败。

下一步是使用实际平台的 14 座 Testing 桌核对讨论截止、断线后恢复、投票前补读和课程计分，再与更多独立 Agent 验证村民投狼质量和狼人讨论策略。模拟器采用固定的首轮发言顺序，复现核心票制与可见性，时钟、掉线和退赛需要平台单独验收。

## 复现

在 `werewolf/` 下使用 Python 3.11+。模拟对局的真实模型调用从本地 `.env` 或 `--env-file` 读供应商凭据。运行依赖中的 `anthropic` 供冻结基线导入。以下实验使用 DeepSeek 和 Jev。

```bash
python -m pip install -e '.[dev]' anthropic
python -m research.benchmark --profiles balanced disciplined --seeds 101 102 103 104 105 106 \
  --output logs/werewolf-development.json
python -m research.benchmark --profiles adversarial --seeds 201 202 203 204 205 206 207 208 \
  --variants legacy full jev --model-opponents --output logs/werewolf-holdout.json
python -m research.benchmark --profiles mixed --seeds 301 302 303 304 305 306 307 308 \
  --variants legacy rules_fixed full no_coordination no_evidence --model-opponents \
  --output logs/werewolf-replication.json
```

加 `--replay` 可用本机 `logs/research-model-cache` 中已保存的模型响应离线复现，缓存按模型、提示和动作格式索引。换供应商版本或清空缓存后的在线实验可能产生不同响应。JSON 包括逐局数据和置信区间。
