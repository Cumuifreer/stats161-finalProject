# 独立对手面板评测

这轮只评测已有策略和 API 适配。冠军起点来自已校验的 82.23% 冻结包。冠军的现有权重、配置及选秀和阵容代码与归档对照，宽搜索的核心计划函数直接使用归档代码。当前 Showdown 桥用于不同对手的公开历史和合法菜单。API 组与冻结组共用权重，Jev 在预览中重加权对手阵容假设，DeepSeek Flash 在出现满足安全差分条件的 Battle 候选时复核选招。

## 统计规则

- 接入试跑只确认三阶段、席位、时钟和实际 API 参与。任何试跑卡池都排除出计分。
- 正式面板一次登记全部对手、每个卡池指纹、双方配置和固定样本数。每个对手使用相同的独立新卡池。每个池、每个版本打两场，交换我方席位，保留初始卡池、先选和 Showdown RNG 根种子。同一池的两个条件随机决定运行先后。统计单位是卡池。
- 双方完整执行六次 Draft 和一次 Preview，再进入 Battle。单局胜率用实际胜场除以完成比赛数，另报告平局和时钟事件。统计中保留已完成的回退、代选和判负。从服务接入上无法达标的对手仍单列，避免把后备策略当成正常模型成绩。
- 每个对手给出按卡池重采样的 95% 区间，也提供基于两座同胜／同负的保守精确区间。比较 Jev＋Flash 的效果时在同一个池内取两组胜率之差再重采样。胜率排序反映在这两套我方策略面前的难度。
- 汇总时每个独立谱系只用预登记的一个代表。Ace 的 Pivot Pressure 单列，归入 Ace 同一谱系。跨谱系综合区间在每次重采样中同步抽取公共卡池，保持同池对手间的相关性。这个区间针对已选面板与同规则的随机新池。
- 同时显示达到模型使用门槛的远程模型对手、原生离线策略和全部合格谱系，避免易打的校准策略掩盖强 LLM 对手。逐个去掉谱系重算等权胜率，检查单一来源的影响。对已知和全新对手代码均使用新卡池，历史参与过策略研发的对手在解读时注明。
- 有商用服务的对手要求至少 95% 的完整对局有一项实际采纳的模型选择。每局另记请求、有效返回、受影响的阶段、改招或重加权、延迟、用量和峰价估计。401、402、403、429 会停止这一批并保留已完成配对。API 可能在相同输入下给出不同响应，时钟、回退和实际有效覆盖率进入最终报告。

## 对手选择

计划包括公开 Quicksilver＋原生 Jev、Ace Trainer 原生提示和校验器换 DeepSeek Flash、Pivot Pressure、Champions Lab Search、ABRA DODUO、EZPE、VGC-Bench BC、Jev-Poke、Nidozo 的 DeepSeek 课程适配、AlphaMon 公开权重重建和 RotomAI BC。固定源码、权重、课程阶段补齐方式和 API 开关以正式批次登记为准。 [对手已有证据与源链接](EXTERNAL_OPPONENTS.md)

本地保留了新的线上核验。VGC-Bench 作者的权重库公开了 BC 工件，所核对的树未显示论文中自博弈和 PSRO 策略的工件。PokaiTrainer 论文说明其权重发布策略。PokéChamp 的公开双打入口可查，供应商替换和课程协议桥需要单独验证。Dongimon 和 Gary VGC-AI 面向 IEEE 的简化规则引擎，现成比赛结果不可与真实 Showdown 对照混用。 [VGC-Bench 发布库](https://huggingface.co/cameronangliss/vgc-bench-models/tree/main/results) · [PokaiTrainer](https://arxiv.org/abs/2608.29197) · [PokéChamp VGC 发布](https://github.com/sethkarten/pokechamp/releases/tag/v1.2.0) · [Dongimon](https://github.com/ayman-codes/dongimon-vgc-ai-engine) · [Gary VGC-AI](https://github.com/gary5876/vgc-ai)
