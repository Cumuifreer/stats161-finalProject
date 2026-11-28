# Quicksilver 与冻结 Agent 技术对照

公开 Quicksilver 固定到版本 `198ee85c350ef06e0239afe8ae83563f3035da43`，该提交提供 MIT 许可证。本地桥接已实际运行其 Draft、Preview、Battle。传入固定卡池允许的可见卡表、玩家观测和选项，使用公开历史重建搜索状态。本地桥接用 Windows 可用的子进程 I/O，离线评测与接入 Jev 的对手各自记录。原冠军的私有源码、发布快照、模型开关、卡表、已调参数和正式运行时故障路径均无法核实。[公开 Pokémon 源码](https://github.com/abubakarsiddik31/quicksilver-hok/tree/198ee85c350ef06e0239afe8ae83563f3035da43/pokemon) [许可证](https://github.com/abubakarsiddik31/quicksilver-hok/blob/198ee85c350ef06e0239afe8ae83563f3035da43/LICENSE) [桥接实现](pokemon_agent/quicksilver.py)

| 阶段 | Quicksilver 公开策略 | 本项目的融合与差异 |
| --- | --- | --- |
| Draft | 对下一张可选卡计算质量、队友搭配、对手弱点覆盖和拒选收益，Jev 可在短名单内重排。 | 对接下来数次 picks 及阵容价值做近似推演。在冻结候选后段，用阵容价值网络复核少数合法卡。采用了选卡风格一致度，作为第二个对手首发预测器的置信信号。 |
| Preview | 先用攻击覆盖、对手压力、速度、Fake Out 和友伤过滤阵容。用 `@pkmn/sim` 对双方候选首发及后排做 rollout，候选分数按 0.65 平均值加 0.35 最坏值。 | 保留独立首发先验、阵容价值网络和原生 Showdown 复核。在多假设首发的模型中已经接入 Quicksilver 公开 sim 的 Monte Carlo 阵容预估，能相应调整对手首发与带四分布。 |
| Battle | 从可见对局重建，逐槽按战术和套路筛选候选，对对手回复做分阶段多回合 rollout。结合均值与较差回复，失去模拟或预算后转入规则排序或 Jev。 | 把候选合法性和结果放在独立公开信息 Showdown worker；对手替补后验和回复权重可随已观察动作更新，神经网络给出动作提案。对 Draft 风格匹配的局面，已接入公开 Quicksilver rollout 作为一个回复专家。 |

公开版的实用优势是短名单、候选分多阶段分配预算、对回复尾部风险做折扣、在搜索故障时维持动作合法。现有系统的优势是显式维护隐状态假设，能让模型学习不同局面的回复或终局影响，并隔离各个模型的增量。它们的胜负还会受到共享卡池 Draft 和换座方差影响。[搜索源码](https://github.com/abubakarsiddik31/quicksilver-hok/blob/198ee85c350ef06e0239afe8ae83563f3035da43/pokemon/sim/engine.js) [本项目首发预测](pokemon_agent/research80/forecast.py) [战斗后验](pokemon_agent/search85.py)

## 与公开研究和高水平战术的联系

- VGC-Bench 的学习方法比较跨队伍多智能体训练、行为克隆和 PSRO。共享 Draft 会改变后续的合法队伍分布。本项目优先用多个可审计的策略谱系采样训练和保留对手，而不是从同一个训练流程复制多个独立样本。[VGC-Bench 论文](https://arxiv.org/html/2506.10326v3)
- 2026 世界赛职业选手分别以顺风或戏法空间支撑不同输出手，官方赛后材料也分析了核心换入和保留。可从当前课程卡表中提取速度反转、核心低血量、转入后排和对手 Protect 等可见事件，对模型的终局价值误差按场景分组。目标是测量保留核心的真实收益与损失。[官方 VGC 专家分析](https://www.pokemon.com/uk/features/get-ready-for-regionals-with-pokemon-vgc-expert-chris-han) [世界赛官方战报](https://worlds.pokemon.com/en-us/coverage-rewards/live-updates/)
- Champions Lab Preview 先聚合每个带四组合中的首发与后排价值，再用双方矩阵表示整体克制关系。Battle 版本使用局部 regret matching 处理同时行动。我们的 Quicksilver 公开对照按短名单对手回复做多回合评估。课程接入用相同适配分别跑原生启发式和同时行动搜索，便于观察收益是否跨对手复现。 [接入限制和结果](EXTERNAL_OPPONENTS.md#champions-lab-的课程适配)
