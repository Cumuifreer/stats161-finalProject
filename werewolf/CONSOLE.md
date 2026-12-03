# 狼人杀控制台

当前控制台使用队友在 `main` 上的策略。默认模型为 **gpt-6.2-sol**，思考等级为 **medium**。

## 启动与登录

在狼人杀目录运行：

```bash
source .venv/bin/activate
python -m pip install -e '.[console,chatgpt,dev,reports]'
python -m agent.testing_console
```

首次使用请点 **Sign in to ChatGPT**，在浏览器中批准 ChatGPT 套餐授权。也可运行 `python -m agent.chatgpt_oauth login`。本地授权状态可用 `python -m agent.chatgpt_oauth status` 查看，TUI 的 **Check** 会验证模型是否对该账户可用。授权文件放在 `~/.config/werewolf-agent/`。如果使用命令行 runner，在本地 `.env` 设置 `WEREWOLF_LLM_PROVIDER=chatgpt` 可选用同一授权。

平台接席独立使用 `.env` 的 `ALTRUAGENT_OFFICIAL_AGENT_KEY`。可以用 `--env-file` 指定本地配置文件。用同一 Agent Key 时只运行一个 runner。DeepSeek Flash 仍可从 TUI 选择，费用和平台 Practice 预算分别计算。

## 使用

| 页面 | 操作 |
| --- | --- |
| Practice | 到 [Testing dashboard](https://platform.altruagent-game.com/tournament/dashboard/testing) 的 Practice 区选狼人杀、7 人和难度。网页开局后复制 Match ID，粘贴到 TUI，点 **Start Practice** 并输入 `PRACTICE`。难度与平台预算由网页管理。 |
| Testing | 网页创建 14 人狼人杀 Testing，配置自托管席位。把 Match ID 粘贴到 TUI 后点 **Check** 或 **Start Testing**。 |
| Benchmark | 读取已有本地 JSON 报告。旧报告对应当时的策略版本。要复跑旧版对照，使用原来的 `werewolf-practice-agent` 工作副本。 |
| Live Log | 查看聊天、回执、投票、查验、模型调用与错误。详细记录保存在 `logs/console/`。模型调用与程序策略动作分别标记。 |
| Tournament | 点 **Start Tournament**，输入 `TOURNAMENT` 并点 **Connect** 才连接 14 人正式比赛。 |

用 **Stop** 停止当前 runner，或用 **Ctrl+Q** 退出。平台对局仍按平台时钟推进。TUI 的对局接入和日志保存在本地，不会运行脚本的赛后日志上传步骤。
