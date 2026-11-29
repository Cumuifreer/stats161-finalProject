# Pokémon 外部强对手评测

2026-11-28 · 本地完整比赛

**冻结冠军在本面板有跨谱系竞争优势。加入 Jev 和 DeepSeek 后，整体胜率没有建立可靠增益。** 48 个全新卡池，11 个固定对手配置，10 个独立谱系，2,112 场完整换座比赛全部计分。单个对手每个我方版本 96 场。四个付费对手在全部 768 场中都实际采用过至少一项模型决定。 [评测注册](benchmark_results/policy-lab/external-panel-20261128/registration.json) · [完整指标](benchmark_results/policy-lab/external-panel-20261128/report.json)

## 逐对手实力排行

按冻结冠军在本面板的胜率从低到高排序，反映对本项目的对局难度。百分比为我方胜率，方括号为卡池配对自助法 95% 区间。96/96 的行显示更保守的卡池精确区间，避免全胜样本的自助区间退化为单点。完整输出为每项保留两种区间。两位最难对手的名次区间重叠，名次是点估计。 [胜率和区间](benchmark_results/policy-lab/external-panel-20261128/report.json) · [排名不确定性](benchmark_results/policy-lab/external-panel-20261128/analysis.json)

| 排名 | 对手及本轮配置 | 冻结冠军 | 冻结冠军＋Jev＋Flash |
| ---: | --- | ---: | ---: |
| 1 | 公开 Quicksilver＋原生 Jev 1.14，公开搜索与原生 Draft | 73/96 · 76.04% [67.71–84.38] | 80/96 · 83.33% [75.00–90.63] |
| 2 | Ace Trainer＋DeepSeek Flash，保留原生提示、候选表和动作校验 | 80/96 · 83.33% [76.04–89.58] | 79/96 · 82.29% [75.00–89.58] |
| 3 | Pivot Pressure，Ace 同谱系的离线压制风格对照 | 84/96 · 87.50% [80.21–94.79] | 88/96 · 91.67% [85.42–96.88] |
| 4 | Champions Lab Search，原生阵容均衡与公开假设搜索，课程 Tactical 补 Draft | 88/96 · 91.67% [85.42–96.88] | 86/96 · 89.58% [83.33–94.79] |
| 5 | ABRA DODUO，原生联合动作模型，课程 Joint 补 Draft、Preview 和强制替换 | 90/96 · 93.75% [88.54–97.92] | 92/96 · 95.83% [91.67–98.96] |
| 5 | EZPE，原生均值和最坏分支风险评分，课程 Joint 补 Draft、Preview | 90/96 · 93.75% [88.54–97.92] | 89/96 · 92.71% [86.46–97.92] |
| 7 | Jev-Poke，Jev 1.14 给出原生 L2 阵容和战斗决策，课程 Joint 补 Draft | 93/96 · 96.88% [92.71–100] | 93/96 · 96.88% [92.71–100] |
| 8 | Nidozo＋DeepSeek Flash，保留伤害／换入顾问并适配三阶段合法菜单 | 95/96 · 98.96% [96.88–100] | 96/96 · 100% [92.60–100] |
| 8 | RotomAI 双打 BC，发布权重、原生 Preview，课程 Tactical 补 Draft | 95/96 · 98.96% [96.88–100] | 93/96 · 96.88% [92.71–100] |
| 10 | VGC-Bench 官方 BC epoch 100，原生 actor 负责 Preview 和 Battle | 96/96 · 100% [92.60–100] | 95/96 · 98.96% [96.88–100] |
| 10 | AlphaMon 公开权重重建，CUDA 96 次 rollout × 96 token，课程 Joint 补 Draft | 96/96 · 100% [92.60–100] | 95/96 · 98.96% [96.88–100] |

## 泛化和最难对手

| 统计范围 | 冻结冠军 | 增强组 | 增强组相对冻结组，95% 配对区间 |
| --- | ---: | ---: | ---: |
| 10 个谱系等权，Ace/Pivot 取付费 Ace | 93.33% [91.88–94.58] | 93.54% [91.88–95.21] | +0.21 pp [−1.46, +1.88] |
| 4 个实际使用 API 的独立谱系 | 88.80% [86.20–91.41] | 90.63% [87.76–93.49] | +1.82 pp [−1.56, +5.21] |
| 6 个原生离线谱系 | 96.35% [94.27–98.09] | 95.49% [93.57–97.40] | −0.87 pp [−3.12, +1.39] |
| 本轮按点估计最难的两个对手，描述性 | 79.69% [75.00–84.38] | 82.81% [77.08–88.02] | +3.13 pp [−3.12, +9.38] |

去掉任一谱系后，冻结冠军等权点估计在 92.59%–95.25%，增强组在 92.82%–94.79%。优势在去掉校准对手或单一谱系后依然存在。区间刻画这个固定面板在新卡池上的不确定性。已知对手的代码或规律曾参与研发，课程适配也有共享的阶段策略，结果外推到全新谱系和原作者完整赛制时需要保留这些条件。 [谱系敏感性](benchmark_results/policy-lab/external-panel-20261128/analysis.json)

**首要弱点是公开 Quicksilver＋Jev，其次是 Ace＋Flash。** 冻结冠军在 Quicksilver 的 23 场败局里，有 10 场先观察到对方减员，说明部分败局发生在早期领先之后。对 Ace 的 16 场败局里，有 8 场我方先出现减员，先选与后选分别胜 43/48 与 37/48。后两项是诊断线索，样本无法分别归因给 Draft、阵容和战斗。增强组对 Quicksilver 多胜 7 场（+7.29 pp，95% 区间 −2.08 至 +16.67），对 Ace 少胜 1 场（−1.04 pp，−9.38 至 +7.29）。现有证据支持把这两类作为主要压力测试，尚未建立对二者持续达到 85% 或增强组整体晋级的证据。 [逐池配对及失局线索](benchmark_results/policy-lab/external-panel-20261128/analysis.json)

## API 连接和决定作用

所有外部商业 LLM 接入都使用 `deepseek-flash`，DeepSeek 官方标识为 V4.1 Flash。原生 Jev 对手使用固定的 `jev-1.14.0`。Ace 和 Nidozo 是课程与服务替换后的适配版本。DeepSeek Pro 的接入探针未返回合格的预览 JSON，正式评测未用 Pro。 [官方 DeepSeek 模型](https://api-docs.deepseek.com/quick_start/pricing/) · [TypeSafe 模型](https://docs.typesafe.ai/models)

| 付费对手 | 实际采用模型的比赛 | 请求／采纳 | 可见决策影响 |
| --- | ---: | ---: | --- |
| 公开 Quicksilver＋Jev | 192/192 | 1,194／1,173 | 1,152 次 Draft、21 次 Battle 采纳，354 次选了与默认不同的动作 |
| Ace＋Flash | 192/192 | 1,915／1,824 | 192 次 Preview、1,632 次 Battle 采纳，107 次非默认 Battle 决定 |
| Jev-Poke | 192/192 | 1,831／1,823 | 191 次 Preview、1,632 次 Battle 采纳，原生模式直接投影合法动作 |
| Nidozo＋Flash | 192/192 | 2,863／2,863 | Draft、Preview、Battle 分别采纳 1,152、192、1,519 次，其中 1,865 次选项与顾问首选不同 |

我方增强组的 Jev 在 **1,056/1,056** 场参与阵容假设加权，1,029 次改变其排序。Flash 在 **1,046/1,056** 场找到符合门槛的 Battle 菜单，4,105 次请求均被采纳，1,299 次改变冻结搜索首选。其余 10 场没有符合门槛的菜单。全批 12,964 次请求中 12,960 次成功返回，4 次瞬时连接错误，付费对手每场仍有已采纳的模型输出。 [逐条件 API 遥测](benchmark_results/policy-lab/external-panel-20261128/report.json)

| 计费范围 | 请求数 | 计量输入 token | 输出 token | 按时段估算 |
| --- | ---: | ---: | ---: | ---: |
| 我方 Jev | 1,056 | 1,753,506 | 90,816 | USD 0.074 |
| 我方 Flash | 4,105 | 4,164,431 | 191,285 | USD 0.715 |
| 对手 Jev | 3,025 | 34,084,856 | 355,339 | USD 1.432 |
| 对手 Flash | 4,778 | 21,999,848 | 383,659 | USD 1.967 |

按时段合计约 **USD 4.19**，全按峰价约 **USD 6.87**。缓存和非缓存输入的分项保存在数据文件。估算基于成功落盘的本轮比赛用量，接入试跑和中断前未落盘的调用没有进入这笔估算。账单以供应商为准。 [计量统计](benchmark_results/policy-lab/external-panel-20261128/analysis.json) · [DeepSeek 单价](https://api-docs.deepseek.com/quick_start/pricing/) · [TypeSafe 单价](https://docs.typesafe.ai/models)

## 执行完整性与来源

- 正式运行约 2 小时 56 分钟。每个卡池为双方保留相同先选信息与 Showdown RNG 根，在两个条件内交换席位。11 个条件共 528 组，零平局、非法动作、时钟代选和判负。正常选择回退单独记录，例如 ABRA 有 363 次强制替换回退，AlphaMon 有 8 次投影回退。服务自然响应与墙钟搜索仍会波动，计时和配对策略均记录。 [评测协议](EXTERNAL_PANEL_PROTOCOL.md) · [逐对手计时和原生覆盖率](benchmark_results/policy-lab/external-panel-20261128/report.json)
- 首轮接入试跑因结果目录未初始化退出。计分在独立新池开始。正式运行中，共享 worker 留存 AlphaMon 的 CUDA 显存。释放评测进程后保留全部 343 组已落盘结果，改用两个专用 CUDA worker 补完尚未落盘的配对。卡池和策略保持登记配置，结束时重新校验来源。184 项测试通过，排名和周末计费逻辑另做了独立检查。 [资源恢复记录](benchmark_results/policy-lab/external-panel-20261128/resource-resume.json)
- 本轮主动复查了独立项目和发布资产。Nidozo 增加了实际的 DeepSeek 课程版本，公开权重的 AlphaMon 和 RotomAI 也纳入完整赛。PokaiTrainer 的论文说明延后发布权重，VGC-Bench 公开模型库可核实的是 BC。PokéChamp 有双打源码，本次未完成其 vendored 协议及本地模拟器接入。没有纳入只验证了简化 IEEE 规则的替代评测。 [Nidozo](https://github.com/haggyroth/nidozo) · [PokaiTrainer](https://arxiv.org/abs/2608.29197) · [VGC-Bench 公开模型库](https://huggingface.co/cameronangliss/vgc-bench-models/tree/main/results) · [PokéChamp VGC 发布](https://github.com/sethkarten/pokechamp/releases/tag/v1.2.0) · [线上核验记录](benchmark_results/policy-lab/external-panel-preflight/online-audit.json)

82.23% 冻结冠军归档的 SHA-256 再次验证。研究过程中未训练新网络，未创建 Git 提交、推送或进入正式 Tournament。 [本轮复现归档清单](../../archive/external-panel-20261128/manifest.json) · [卡池账本](../../archive/registry/benchmark_results/external-panel-20261128.json)
