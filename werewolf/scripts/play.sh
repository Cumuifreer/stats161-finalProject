#!/bin/bash
# 打一場 → 看到 "Match finished." 自動停 → 檢討 → 上傳 log
# 用法 (在 werewolf/ 裡)：bash scripts/play.sh
cd "$(dirname "$0")/.." || exit 1
python -u -m agent --match 2>&1 | while IFS= read -r line; do
  echo "$line"
  [[ "$line" == *"Match finished."* ]] && pkill -INT -f "agent --match"
done
python -m scripts.reflect
python -m scripts.report
bash scripts/push_logs.sh
