# Pokémon 本地研究资产

研究分支同步 Agent 源码、锁文件、测试和研究报告。模型、付费运行记录、逐局原始输出和课程凭据放在各自的本地路径。报告指向这些本地结果，单独克隆 GitHub 时需从保管的研究归档恢复相应输入。

## 保留位置

以下工作区路径以主仓库的 `pokemon/` 为起点。

| 资产 | 本地位置 |
| --- | --- |
| 82.23% 冻结冠军、冻结配置、盲测和泛化结果 | `research_local/archive/frozen-82.23/`。使用 `research_local/archive/manifest.json` 核对冠军 ZIP 和逐项结果。 |
| 现行研究模型、v60 四组权重、v59 起点和近期权重 | `research_local/policy-lab/pokemon/checkpoints/`。完整权重归档及指纹位于 `research_local/archive/policy-lab-20261127/`。 |
| 近期 Benchmark、v60 数据和 API 协作证据 | `research_local/policy-lab/pokemon/benchmark_results/policy-lab/`。早期数据和备份清单位于 `research_local/archive/`。 |
| 对手适配、Showdown 运行时及课程 Testing 回放 | `research_local/fixtures/`、`research_local/runtime-*/` 和研究工作树的 `captures/`。 |
| 长期卡池独立性账本与恢复索引 | `research_local/archive/registry/` 和 `research_local/archive/maintenance-20261128/`。 |

主要结果见[研发审计](RESEARCH_AUDIT.md)、[v60 阶段报告](RESEARCH_CHECKPOINT_V60.md)和[七个研发目标](GOALS.md)。模型与验证已冻结，新的规模研究须先通过审计报告中的小样本门槛。

## 恢复已归档的工作副本

在本地 `maintenance-20261128` 目录读取 `cleanup-plan.json` 中对应的工作树路径、ZIP 成员名或独立副本路径、预期 SHA-256。 `cleanup-journal.jsonl` 记录实际已清理文件，`cleanup-result.json` 保存统计。每个已归档候选都在移除前从保管副本独立验证了字节。目录级报告、近期运行所需输入和缓存以外的未验证文件继续保留。

从原研究工作树的 `pokemon` 目录运行以下 PowerShell 命令，把参数换成恢复索引中的实际文件。工具在 SHA-256 核验后才把文件写入原路径。

```powershell
& '../../../.venv/Scripts/python.exe' -B ../../archive/maintenance-20261128/cleanup_research.py restore 'checkpoints/policy-lab/scaling-v1/n100-full/optimizer.pt'
```

归档和工作副本在当前机器上使用同一卷。保管归档时以其校验清单为准，并保留一份独立于研究盘的备份。

## 离线运行检查

安装 Python 依赖与锁定的 Node 依赖后，在 `pokemon` 目录运行。现有 Testing 回放可使用本地 `captures/` 中的双席公开记录。命令不要求课程密钥或付费服务。

```sh
python -B -m pytest -q -p no:cacheprovider
python -B -m pokemon_agent replay captures/*.jsonl
python -B -m pokemon_agent parity captures/*.jsonl
```

2026-11-28 清理后，D 盘可用空间实测增加 19.49 GiB。移除 201 份已验证的重复权重、699 份已归档的中间文件和 8,869 个缓存文件。冻结冠军的 8 个文件和 v59、v60 的 8 份当前权重均再次通过校验。182 项测试通过，1,551 条历史决定通过 replay，52 场历史比赛的 parity 差异为零。
