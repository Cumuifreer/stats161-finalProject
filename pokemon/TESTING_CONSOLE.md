# Pokémon Testing 终端控制台

控制台用于启动 Testing Agent、运行本地 Benchmark 和查看两个任务的日志。联机任务只接收官方 Starter 分配的 Pokémon Testing 席位。请先在仪表板创建或加入 Testing，必要时输入该局的 Match ID。请使用已有的本地 `.env`。界面只显示凭据是否配置。

传入 `--study` 可在 Study 页查看已经启动的研究对照。目录内的 `design.json` 决定对手、条件和预登记场数，只有每个条件和双方席位都齐全的批次才计入。表格显示各组完成场数与各条件胜场。该页面只读，退出它会保留外部研究进程。Windows 已用正在写入的五条件实验与完整归档核对页面。 [实际界面核验](benchmark_results/policy-lab/crossed-terminal-v59/console-study-smoke.json) [该批 240 场最终界面核验](benchmark_results/policy-lab/crossed-terminal-v59/console-study-final.json)

```sh
python -m pokemon_agent.testing_console --study benchmark_results/policy-lab/crossed-terminal-live-v59
```

从当前 Windows 研究环境的 `pokemon` 目录运行。

```powershell
$env:PYTHONPATH = 'D:/stats161-finalProject/pokemon/research_local/runtime-tui'
& 'D:/stats161-finalProject/pokemon/.venv/Scripts/python.exe' -m pokemon_agent.testing_console --env-file 'D:/stats161-finalProject/pokemon/.env'
```

在其他 Windows 或 macOS 的研究工作树中，先安装依赖，再用相同入口启动。

```sh
python -m pip install -e '.[console,live,llm,bc]'
npm ci
python -m pokemon_agent.testing_console --env-file .env
```

- **Testing** 可选冻结选秀加 Joint、启发式、DeepSeek Flash 或 DeepSeek Pro。启动后查看席位、当前阶段、动作来源、模型加载与决策耗时。Stop 停止该任务。
- **Benchmark** 可选本地 Joint、Tactical 或研究冠军与循环搜索提名器。研究对手需要保存的 Ace 和 Quicksilver 目录。冻结冠军还可选 poke-env、VGC-Bench BC、ChampTeams Arena、EZPE、RotomAI BC/AWR、ABRA DODUO、Jev-Poke 和已准备 Windows 推理环境的 Showdown Brain。启动前会检查所选对手对应的本地权重、策略运行时及解析器。研究 Benchmark 会把控制台登记的卡池纳入后续去重。若把归档移到别处，传入 `--fixtures`。Quicksilver＋Jev 和 Jev-Poke 均使用 TypeSafe 凭据。前者支持最多八个换座卡池，Jev-Poke 支持二至三个池、每局最多八次请求、整次最多 48 次。 [外部对手设置](EXTERNAL_OPPONENTS.md)
- **Live log** 展示两类子进程输出。Ctrl+L 清空屏幕视图，Ctrl+Q 停止任务并退出。运行目录 `captures/console/` 内有独立日志、决策捕获、API 用量和实验产物。
- Jev 和 DeepSeek 的配置、响应尝试和带计量信息的调用分别显示。金额根据已返回用量和公开单价估算。未返回用量的请求仍计入尝试数。

Windows 上已通过 Textual 操作测试，启动并停止了替身 Testing 子进程，并通过界面用真实 Showdown 跑完本地策略的两局 Benchmark 和 VGC-Bench 对手的四局换座 Benchmark。此轮在线 Testing 和 macOS 实机尚未运行。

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
