"""每一場 log 做成一個 Excel 檔：上面是摘要，下面是整場的時間線 (聊天、私訊、我的動作、投票結果、死亡)。

用法：python -m scripts.report [log資料夾] [輸出資料夾]
預設讀 logs/，寫到 reports/<日期>_<難度>_<身份>_<場次>.xlsx
需要 openpyxl (pip install openpyxl)
"""

import glob
import json
import os
import re
import sys
from datetime import datetime

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

COLORS = {"我的動作": "DDEBF7", "我發言": "E2EFDA", "私訊": "FFF2CC", "死亡": "F8CBAD", "投票結果": "EDEDED"}


def load(path):
    out = []
    for line in open(path, encoding="utf-8"):
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def seat(name):
    m = re.search(r"Player(\d+)", str(name))
    return int(m.group(1)) if m else None


def new_messages(seen, window):
    """log 每列只存最後 10 則聊天，找出這次多出來的。"""
    for k in range(min(len(seen), len(window)), 0, -1):
        if seen[-k:] == window[:k]:
            return window[k:]
    return window


def build(seats):
    """seats: 同一場每個我方座位的 log (一般 1 個；self-play 7 個，合起來就是上帝視角)。"""
    final = max(seats, key=lambda rows: len((rows[-1].get("game_state") or {}).get("dead") or []))
    gs = final[-1].get("game_state") or {}
    mine = {rows[0].get("seat") for rows in seats}
    single = next(iter(mine)) if len(mine) == 1 else None
    role_of = {rows[0].get("seat"): next((r["notes"]["my_role"] for r in rows
               if (r.get("notes") or {}).get("my_role")), "?") for rows in seats}
    names = " ".join((gs.get("alive") or []) + [d.get("player", "") for d in gs.get("dead") or []])
    level = (re.search(r"Reference (\w+)", names) or [None, "self-play" if len(mine) > 1 else "?"])[1]
    dead = gs.get("dead") or []
    sp = lambda name: seat(name) if seat(name) is not None else single   # 自己的名字沒有 PlayerN
    roles = {sp(d["player"]): d["role"] for d in dead}

    timeline, chat_seen, my_votes = [], set(), []
    for rows in seats:
        me = rows[0].get("seat")
        tag = f"Player{me}" + (f"({role_of[me]})" if len(mine) > 1 else "")
        seen = []
        for r in rows:
            n = r.get("notes") or {}
            day, phase = n.get("day"), r.get("sub_phase")
            for m in new_messages(seen, r.get("messages") or []):
                seen.append(m)
                dm = isinstance(m.get("to"), list)
                key = (day, m["from"], str(m.get("to")), m.get("text"))
                if not m.get("text") or key in chat_seen:
                    continue
                chat_seen.add(key)
                kind = "私訊" if dm else ("我發言" if seat(m["from"]) in mine else "聊天")
                timeline.append([day, phase, kind, m["from"], ",".join(m["to"]) if dm else "所有人", m["text"], ""])
            if r["kind"] == "action":
                wp = n.get("wolf_prob") or {}
                top = ", ".join(f"P{k}={v}" for k, v in list(wp.items())[:3])
                what = {"day_vote": "投票", "night_seer": "查驗", "night_wolf": "刀人"}.get(phase, phase)
                timeline.append([day, phase, "我的動作", tag, f"{what} Player{r['choice']}", r.get("extra") or "", top])
                if phase == "day_vote" and str(r["choice"]).isdigit():
                    my_votes.append((me, int(r["choice"])))
    for v in gs.get("vote_history") or []:
        tally = ", ".join(f"P{sp(a)}→P{sp(b)}" for a, b in (v.get("votes") or {}).items())
        out = f"出局 Player{sp(v['eliminated'])}" if v.get("eliminated") else "沒人出局"
        timeline.append([v.get("day"), "day_vote", "投票結果", "", out, tally, ""])
    for d in dead:
        timeline.append([d.get("day"), d.get("cause"), "死亡", d["player"], d["role"], d["cause"], ""])
    order = {"night_seer": 0, "night_wolf": 0, "night_kill": 1, "day_vote": 2, "vote": 3}
    timeline.sort(key=lambda t: (t[0] or 0, order.get(t[1], 2)))   # sort 是穩定的，同階段保留原順序

    good = [(m, v) for m, v in my_votes if role_of.get(m) != "wolf"]
    summary = [("難度", level),
               ("我方座位與身份", ", ".join(f"Player{s}={role_of[s]}" for s in sorted(role_of))),
               ("log 最後一天", gs.get("day")), ("勝方", gs.get("winner") or "log 結束時還不知道"),
               ("死者", "; ".join(f"Player{sp(d['player'])} {d['role']} ({d['cause']}, 第{d['day']}天)"
                                for d in dead) or "無"),
               ("發言 / 私訊", f"{sum(t[2] == '我發言' for t in timeline)} / "
                             f"{sum(t[2] == '私訊' and seat(t[3]) in mine for t in timeline)}"),
               ("好人方的投票", ", ".join(f"P{m}→P{v}({roles.get(v, '?')})" for m, v in good) or "無"),
               ("好人方投到狼 / 投到好人", f"{sum(roles.get(v) == 'wolf' for _, v in good)} / "
                                       f"{sum(roles.get(v) in ('villager', 'seer') for _, v in good)}")]
    role = role_of[single] if single is not None else "全7席"
    return level, role, summary, timeline


def write(path, summary, timeline):
    wb = Workbook()
    ws = wb.active
    ws.title = "對局"
    bold = Font(bold=True)
    for k, v in summary:
        ws.append([k, v])
        ws.cell(ws.max_row, 1).font = bold
    ws.append([])
    ws.append(["天", "階段", "類型", "誰", "對象/結果", "內容/理由", "當下狼機率前三"])
    for c in ws[ws.max_row]:
        c.font = bold
    for t in timeline:
        ws.append(t)
        fill = COLORS.get(t[2])
        if fill:
            for c in ws[ws.max_row]:
                c.fill = PatternFill("solid", fgColor=fill)
    for col, w in zip("ABCDEFG", (6, 11, 9, 30, 22, 80, 26)):
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows():
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(path)


def main(src="logs", out="reports"):
    os.makedirs(out, exist_ok=True)
    games = {}
    for path in sorted(glob.glob(os.path.join(src, "*.jsonl")), key=os.path.getmtime):
        rows = load(path)
        if rows:
            sid = os.path.basename(path).rsplit("_seat", 1)[0][-36:]
            seats = games.setdefault(sid, {"mtime": os.path.getmtime(path), "seats": {}})["seats"]
            seats[rows[0].get("seat")] = rows        # 同一座位重複上傳只留一份
    for sid, g in games.items():
        level, role, summary, timeline = build(list(g["seats"].values()))
        date = datetime.fromtimestamp(g["mtime"]).strftime("%m%d-%H%M")
        name = os.path.join(out, f"{date}_{level}_{role}_{sid[:8]}.xlsx")
        write(name, [("場次", sid)] + summary, timeline)
        print("✓", name)


if __name__ == "__main__":
    main(*sys.argv[1:3])
