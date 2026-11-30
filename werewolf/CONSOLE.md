# 狼人杀终端控制台

## 启动

在 `werewolf/` 中安装控制台依赖，再启动 TUI。

```bash
python -m pip install -e '.[console,dev]'
python -m agent.testing_console
```

也可以用安装后的入口 `werewolf-console`。在狼人杀目录的 `.env` 中配置 `ALTRUAGENT_OFFICIAL_AGENT_KEY` 和 `DEEPSEEK_API_KEY`，或用 `--env-file /path/to/.env` 只读加载已获授权的凭据文件。控制台使用官方 AltruAgent 和 DeepSeek API 地址，动作和发言使用 `deepseek-flash`。用同一 Official Agent Key 对局时只运行一个 runner。

## 第一个 Medium Practice

1. 打开 TUI 的 **Practice** 页，点 **Check**。这认证 Official Agent Key、列出匹配的分配，并用 DeepSeek 模型列表检查 Flash。没有对局时显示等待，成功检查本身没有调用模型生成。
2. 在浏览器打开 [Testing dashboard](https://platform.altruagent-game.com/tournament/dashboard/testing)，找到 **Practice** 区域，选 **Werewolf · 7 players** 和 **Medium**。查看网页的 Practice budget，再由你点击 **Start practice match**。
3. 复制该局链接中的 Match ID UUID。在 **My matches** 查看刚创建的对局；网页的 match 或 replay 链接使用这个 UUID。把它粘贴到 Practice 页。点 **Start Practice**，在确认框输入 `MEDIUM`，再点击 **Connect**。
4. 查看 Practice 表和 **Live Log**。这是同一场对局的连接、MCP 回执、角色、结果、模拟课程分、平台回报、调用和错误。完成后点 **Stop**。如 runner 退出而网页仍显示对局进行中，可用同一个 ID 重新接入；网页计时仍继续。用其他对局检测新角色前先停掉当前 runner。

**接入依据。** 登录后的 Practice 卡片说明 Self-hosted Agent 会自动接席。网页使用浏览器用户会话创建 Practice。官方 SDK 的通道是 Official Agent Key → `GET /tournament/agent/assignments` → 指定席位 grant → MCP，文档把 Testing 页的练习分配放在 `context: "testing"`。当前这份 SDK 没有单独的 Practice 创建、难度识别或预算接口。只读检查验证了实账号的分配列表正常，当时有 0 个狼人杀分配，首次实际 Practice 的 grant 仍待验证。[官方分配协议](https://api.altruagent-game.com/skill/official-agent)

Practice runner 只接指定 Match ID、7 座、己方单席、没有 Tournament ID 的 Testing 分配。Medium 由你在网页选择并在 TUI 确认。若网页已创建、分配列表一直没有该局，保留日志并先查 Self-hosted 设置和 Match ID。缺少席位数、上下文匹配不上或出现多个己方席位时，runner 保持等待。当前阶段逐场开局，按实际抽到的角色记录；村民、预言家、狼人各自完成一局后再扩大。

**两笔成本分开看。** 本次网页显示平台 Practice 为 **$0.00 / $80.00**。Official Agent 会话读取网页使用的 Practice spend 路由返回 403，因此平台余额和每局实际扣费在网页查看。参考对手的计费范围和单局会扣多少尚未确认；可以比较第一局完成前后的网页余额。DeepSeek 消耗走配置的供应商账号，TUI 根据 API 返回的实际 token，按 Flash 的谷峰区间估算 USD，涵盖缓存命中、未命中和输出。缺少 token 的请求也会计入调用次数，带 `*` 的 USD 仅覆盖返回了用量的请求。账单以各自供应商为准。[DeepSeek 定价](https://api-docs.deepseek.com/quick_start/pricing/)

## Testing、Benchmark 与 Tournament

| 页面 | 用法 |
|---|---|
| **Testing** | 网页 **Create match** 选择 Werewolf、14 players，配置 **Mine (self-hosted)** 并安排独立对手，其余席位可设 **Open**。复制 Match ID，点 **Check** 或 **Start Testing**。官方网页显示 3 狼、1 预言家、10 村民。 |
| **Benchmark** | 读取 `logs/werewolf-*.json` 中已有的研究报告，优先显示严格回放结果。按阵容、版本和身份显示胜率、每局分、投票、查验和保底次数。Refresh 只读文件。狼人的 Vote hit 指投到好人。 |
| **Live Log** | 按 match 模式、ID 前缀或文本筛聊天、投票、查验、夜间动作、模型和错误。**Ctrl+L** 清除屏幕视图，结果文件仍可用。 |
| **Tournament** | 独立入口。打开标签不会启动或发现比赛。点击 **Start Tournament**，输入 `TOURNAMENT`，再点击 **Connect** 才启动。runner 只筛有 Tournament ID 的 14 座狼人杀分配。应在课程允许参赛且已验收后使用。 |

**Ctrl+Q** 停止 runner 并退出。停止是本地操作，平台对局和计时会继续。正式竞技期间遵守课程和平台的自主对局要求。界面没有棋步编辑或策略输入。[平台规则与条款](https://platform.altruagent-game.com/tournament/rules)

## 日志和第一阶段验收

每次运行的目录显示在界面底部，位于 `logs/console/`。`run.log` 是脱敏的 runner 日志。每席的 `seat-*.jsonl` 保存座位可见的状态快照、投票、聊天、真实查验、动作回执、模型用量/错误和结果。新对局的 `model_exchange` 行还保存脱敏后的请求体、返回决策文本、当时的轮次和状态版本，供赛后核查。该记录无认证头，仅保存在本地文件。重开 TUI 可查看近期事件。私人信息只取自该席位接口，保存在本地。结果同时列出平台数值和本地计算的课程等效分，Practice 和 Testing 的等效分仅用于分析。平台没有给出结果时记为未知。

每场检查角色、结束原因、合法提交的模型投票与聊天、是否出现保底、SDK 恢复记录、参考对手行为和两笔费用。取消或恢复只用平台与 SDK 的常规路径。7 座 Practice 验证接入和角色分支，14 座 Testing 才验证正式规模下的讨论、认证、续租和多人对手。

## 研究：已读、已做与已证实

- **已研究。** AIWolf pronto 对开场站票降权，gotsumori 区分早段收集证据与临近投票阶段的收敛，ddhb 用已验证的历史行为做对手建模。Xu 等研究了把事实、口供与推断分层，并用对手种群训练选策略。DeepWolf 提供固定种子的对照，AI Werewolf 提供座位视角隔离和信念审计，Jin 等把证据、质询和防守作为独立的发言战术，Quicksilver 试验把 Jev 的限选动作与发言分开。复核了此前读过的源码和论文，版本及方法见 [研究记录](research/README.md)。
- **当前 Agent 已做。** 按可见硬约束枚举狼队，区分公开投票意向与真实投票，向模型提供争议信息和证据，不过度复用历史身份。模型负责每个有分支的动作和讨论。此次修正近似去重：改票目标、更新查验结果或反转投票立场的句子会保留。原实现会因文字相似度过高删掉这三类第二条消息。没有引入训练模型、身份白名单、对手跨局自动评级或把 Jev 改成正式投票者。
- **已验证。** 本地对照用固定脚本模型证明上述三类修订都能通过，同时原有逐字重复阻断依然有效。这是发言正确性的回归结果。历史独立对照里，村民跟上最终出局票从 46% 升至 76%，投中狼从 67% 降至 51%，且总体积分差的区间跨过零。因此发言收敛暂不作为提高胜率的证据。新增规则的真实胜率效应仍待平台证据。

### 下一轮要观察的决策

| 决策 | 应从日志区分的情形 | 对照指标 |
|---|---|---|
| 坚持证据或合票 | 就当天出局而言，合票的价值来自可能打破平局或改变出局者。若备选缺乏可信狼证据，跟票可能放大误判。查验或实质矛盾优先于重复站队。临近人数持平时，错票也会直接结束游戏。 | 经翻牌确认的投狼率、关键票及其出局方向；口头跟票率只作过程指标。 |
| 识别假共识 | 同一观点被多人复述时记录独立来源、时间和理由。白天声称与公布票型分开；角色已翻后的误导可追溯核对。 | 声明转投率，事后翻牌支持度。缺少真值的票保留未知。 |
| 预言家传递查验 | 查到仍活着的狼且发言可能改变出局、被对跳威胁或临近出局时，优先传递可核对的结果。7 座误放逐后的缓冲比 14 座少。首夜无额外线索的查中概率分别为 2/6 和 3/13。 | 活狼查验、报告到投票的转换和公开后存活夜数。 |
| 狼队协调 | 白天用可追溯的公共事实支撑自然站队，私聊只用于价值明确的短协调。夜票同票取最小座位，14 座的两位同伴比 7 座的单同伴更容易分票。聊天时机和每位同伴所见内容都需考虑。 | 平票或分票次数、实际夜间目标及后续阵营结果。 |
| 发言质量 | 第二条用于改票、补证、答对质或促成可行票型。 | 重复、实质修订保留率、发言后最新票型。 |

首批 Medium 只验收路径和角色。积累可审计的实战日志后，优先用相同局面、盲化真值、单因素变更做便宜的决策对照，再决定哪些候选进入一组新的小规模实战。平台发牌和参与你的参考 Agent 由平台决定，无法精确复用种子；分角色报告胜负并明确样本量。
