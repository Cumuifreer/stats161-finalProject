# Pokémon Agent 终端控制台

控制台使用本地 `.env`，界面仅显示凭据是否配置。Mac 用户按 [Mac 交接说明](MAC_HANDOFF.md) 安装依赖和冻结资产，激活 `.venv` 后运行 `python -m pokemon_agent.testing_console`。

| 用途 | 页面与选项 |
| --- | --- |
| 官方 Testing | **Testing** 固定使用 **Full champion release (Jev + DeepSeek Flash)**。点击 **Start Testing**，再到仪表板创建或加入 Testing。已有对局可填写 Match ID。 |
| 正式比赛 | **Tournament** 使用同一完整冠军版。点击 **Start Tournament**，在确认窗口点击 **Connect** 后才连接。 |
| 完整发布版在本机对战 | **Benchmark** 固定为完整冠军版对 **Public Quicksilver + native Jev 1.14.0**。填写卡池对数，种子留空时随机生成，点击 **Run Benchmark**。每个池打两场换座，两席使用付费 API。 |

完整发布版本机对战从 `release-assets/` 验证冻结资产及依赖。结束后，状态栏显示胜率、我方各阶段的决策 P95 和双方超时及时间银行判负次数。`results/` 保存卡池登记、逐池两席结果和完整汇总，包含双方 P95/P99、模型采纳和改选次数。

旧策略和研究对照仍可通过命令行运行。常用入口是 `python -m pokemon_agent.console_worker --help` 和 `python -m pokemon_agent bench --help`。研究对照的命令和资产要求见 [外部对手设置](EXTERNAL_OPPONENTS.md)。

传入 `--study` 可在 Study 页查看已经启动的研究对照。目录内的 `design.json` 决定对手、条件和预登记场数，只有每个条件和双方席位都齐全的批次才计入。表格显示各组完成场数与各条件胜场。该页面只读，退出它会保留外部研究进程。Windows 已用正在写入的五条件实验与完整归档核对页面。 [实际界面核验](benchmark_results/policy-lab/crossed-terminal-v59/console-study-smoke.json) [该批 240 场最终界面核验](benchmark_results/policy-lab/crossed-terminal-v59/console-study-final.json)

```sh
python -m pokemon_agent.testing_console --study benchmark_results/policy-lab/crossed-terminal-live-v59
```

- **Testing** 显示席位、阶段、动作来源、模型加载和决策耗时。**Stop** 停止该任务。
- **Live log** 展示各运行任务的输出。Ctrl+L 清空屏幕视图，Ctrl+Q 停止任务并退出。运行目录 `captures/console/` 内有独立日志、决策捕获、API 用量和实验产物。
- Jev 和 DeepSeek 的配置、响应尝试和带计量信息的调用分别显示。金额根据已返回用量和公开单价估算。未返回用量的请求仍计入尝试数。

## 比赛当天

从 `pokemon/` 激活 `.venv`，先跑本地检查，再打开控制台。

```sh
source .venv/bin/activate
python -m pokemon_agent.console_worker --tournament --check
python -m pokemon_agent.testing_console
```

1. 在平台仪表板确认报名状态、规则和 Self Hosted 配置。轮到比赛时，先停止同一个 Official Agent Key 的 Testing 运行器，再在 **Tournament** 页点击 **Start Tournament → Connect**。
2. 保持运行器在线。Starter 自动发现分配的 Pokémon 正式席位、续租，并在单场结束后继续等下一场。状态栏显示阶段、动作来源和耗时。**Live log** 显示分配、开赛时限、连接重试和结束结果。Tournament 页保留本次日志目录。
3. 在比赛结束后点 **Stop Tournament**，或按 **Ctrl+Q** 退出控制台。停止命令会关停运行器，平台上的对局仍按比赛时钟运行。需要重连时，重新进入 Tournament 页手动启动。Starter 会接回仍分配给你的席位。

`run.log` 记录运行器输出，`decisions/*.jsonl` 记录合法动作、来源和决策耗时，`decisions/receipts/*.jsonl` 记录 MCP 提交回执。回退会显示 `clock_fallback`、`timeout_fallback` 或 `worker_error_fallback`。`api-usage.jsonl` 记录实际模型调用结果。比赛席位的恢复状态保存在 `captures/console/tournament-recovery/`，包含已获回执的 Preview 阵容及剩余模型请求预算。

也可以从命令行显式启动 Tournament。以下命令将完整记录写入独立目录，按 **Ctrl+C** 停止。

```sh
run_dir="$PWD/captures/console/tournament-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run_dir"
POKEMON_CAPTURE_DIR="$run_dir/decisions" POKEMON_CONSOLE_USAGE_FILE="$run_dir/api-usage.jsonl" \
  python -m pokemon_agent.console_worker --tournament 2>&1 | tee "$run_dir/run.log"
```

如需复查模型接入，`python -m pokemon_agent.release_smoke --tournament` 用本地 Showdown 跑完一场模拟 Tournament，实际调用 Jev 与 Flash。该命令不联系比赛平台。

## 旧版控制台的验证记录

历史 Windows 操作测试启动并停止了替身 Testing 子进程，也通过界面用真实 Showdown 跑完两局本地策略和四局 VGC-Bench 换座对战。

新增对手选择已实际走过同一界面，从 Windows TUI 启动离线 Showdown Brain 原生双打推理和真实 Showdown，跑完两个新卡池的四局换座 Benchmark。RotomAI BC、AWR 和 EZPE 的命令路由通过本地依赖检查。 [新界面对照结果](benchmark_results/policy-lab/console-showdown-brain-v1.json)

已从 Windows TUI 完成 ABRA DODUO 的四局换座 Benchmark。随后研究 Benchmark 的重复卡池校验会读取控制台已有注册或清单。对实际以前台收集的两个卡池重试时，进程在开赛前拒绝了重复登记。 [ABRA 界面复现](benchmark_results/policy-lab/console-abra-v1.json)

Jev-Poke 菜单、请求上限、凭据缺失检查和子进程环境通过 Windows Textual 测试。界面测试使用代替进程。付费完整对战此前通过同一个本地 Benchmark 入口完成。 [付费对照](benchmark_results/policy-lab/jev-poke-champion-dev2/matches.json)

Benchmark 页的冻结冠军现可选择 AlphaMon 的本地历史词表适配。界面配置使用单 worker、CPU、16 个 rollout 和 32 个生成 token，并检查固定模型、源码和五份数据资产。该配置的独立 Windows CPU 两场实跑均结束，AlphaMon 战斗决策 P95 为 8.01 秒。GPU 的 96×96 对照可用命令行运行。 [CPU 实跑](benchmark_results/policy-lab/alphamon-reconstructed-cpu-dev1/matches.json) [GPU 统一对照](benchmark_results/policy-lab/alphamon-reconstructed-champion-dev2/matches.json)

Benchmark 页加入 ABRA CHOMP + DODUO 和 Nidozo 顾问。CHOMP 运行前检查阵容模型、DODUO 权重及公共解析器。Nidozo 使用离线源码和公共解析器。两个选项均经 Windows Textual 界面实际启动并完成四场换座，冻结冠军分别为 3/4 与 4/4。该批核对界面到 Showdown 的工作流，样本仅用于接入校准。 [界面复现](benchmark_results/policy-lab/console-chomp-nidozo-v1.json)

冻结冠军的 Benchmark 菜单还提供 **Champions Lab Fast** 与 **Champions Lab Search**。两项共用已审查的 Gen 9 运行时，实测使用 Node 24。在 Windows 通过 Textual 界面分别完成四场换座，冻结冠军为 2/4 与 4/4。两次执行的注册和逐局结果都保存在运行目录。 [界面复现](benchmark_results/policy-lab/console-champions-lab-v1.json) [课程适配说明](EXTERNAL_OPPONENTS.md#champions-lab-的课程适配)

Benchmark 进程成功退出后，状态栏显示完整换座场次、胜率和区间方法。课程适配读取已完成的报告，本地 Benchmark 从实际换座结果计算同样的保守卡池区间。在 Windows Textual 实跑中，Joint 对 Tactical 的四场为 3/4（95% 区间 1.3%–100%），冻结冠军对 ABRA DODUO 的四场为 4/4（15.8%–100%）。 [界面结果及运行目录](benchmark_results/policy-lab/console-benchmark-evidence-v2.json)

Windows Benchmark 新增 **Frozen vs batched Preview (CUDA research)**。它从同一批卡池分别跑冻结版和只使用合批 Preview 复核的候选。可选历史 70% 版、离线 Quicksilver、ABRA DODUO、Champions Lab Search、Ace 代码版及 Pivot Pressure。此选项需要保存的 Windows 原生模拟器和 CUDA，侧栏分别显示两组完整比赛结果。实际通过 Textual 选项运行了一个新卡池，两个版本各对 ABRA DODUO 换座两局并均获胜。 [Windows 界面实跑](benchmark_results/policy-lab/console-batched-preview-evidence-v1.json)

Windows 的双任务复核通过实际 Textual 按钮启动了离线 Testing 测试进程和本地 Showdown Benchmark。两者同时运行时停止 Testing，其子进程一同退出，Benchmark 继续完成 32 个新池的 64 场换座并显示保守卡池区间。日志把测试凭据替换成 `[redacted]`。Benchmark 实际结果为 Joint 对 Tactical **36/64**。离线 Testing 进程只模拟控制台事件。 [操作复现](pokemon_agent/research_policy/console_dual_job_smoke.py) [界面状态与逐场结果](benchmark_results/policy-lab/console-dual-job-dev32/report.json)

支持逐批写入结果的 Benchmark 现在在运行中显示已完成场数。计数读取完整写入的对局记录，半写入文件会在下一次刷新重试。Windows 实跑对 ABRA DODUO 在首批写入时显示两场，最终显示冻结版 **8/8**，95% 保守卡池区间 **39.76%–100%**。同时启动的离线 Testing 测试进程及其子进程提前停止，Benchmark 跑完，测试凭据被正确遮蔽。用时 118.82 秒。 [实时和最终界面证据](benchmark_results/policy-lab/console-live-results-dev4-rerun/report.json)

Windows 双任务回归在两个新卡池运行四场 Joint 对 Tactical 完整比赛。测试过程中先停止离线 Testing 及其子进程，随后控制台显示自己的 Benchmark 结束，Joint **3/4**，95% 保守卡池区间 **1.26%–100%**。测试凭据遮蔽通过。常规本地基准在该版本仅用最终报告显示成绩。并发采集压力下自动点击测试曾间歇失败，后续全量复跑 138 项通过。 [Windows 回归证据](benchmark_results/policy-lab/console-coexistence-v50-dev2/report.json)

Study 页还用 v60 的双重放研究流程做了 Windows 实录验证。每个卡池的两座和三个条件均完成后才计入，最终与审计逐组核对六组、432 场。复验包括 24 场试跑、真实半批结果和最终总表。 [v60 界面核验](benchmark_results/policy-lab/real-terminal-pairs-v60/console-study-final.json)
