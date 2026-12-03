"""狼人殺 agent v1

架構：官方的 LLMAgent (examples/llm_agent.py) 負責跟 LLM 溝通，LLM 用 Claude (claude_provider.py)，
這裡多加一個 Notebook 在程式端記帳 (角色、查驗、死者身份、投票、誰跳預言家)，
算一個簡單的狼人機率，每次決策前塞進 prompt。最後決定還是 LLM 做。

Pokémon 之類的其他遊戲直接走官方 LLMAgent。
"""

from __future__ import annotations

import json
import os
import random
import time
import re
from itertools import combinations
from pathlib import Path

from dotenv import load_dotenv

from agent.deepseek_provider import deepseek_from_env
from examples.llm.providers import provider_from_env
from altruagent.runner import SendMessage, WithReasoning
from dataclasses import replace

from examples.llm.base import InvalidChoice
from examples.llm_agent import LLMAgent, _accepts_timeout

HERE = Path(__file__).parent
STRATEGY = (HERE / "werewolf_strategy.md").read_text(encoding="utf-8")
LESSONS_FILE = HERE / "lessons.md"          # scripts/reflect.py 寫的賽後檢討
LOG_DIR = HERE.parent / "logs"              # 每局的決策紀錄，報告分析用 (已加進 .gitignore)


ROLE_SECTIONS = {"Villager", "Seer", "Wolf"}


def strategy_for(role, has_opponents=True):
    """只給自己身份那一段策略，省 token。身份還不知道就全給。"""
    parts = re.split(r"(?m)^(?=## )", STRATEGY)
    keep = []
    for p in parts:
        title = p[3:].split("\n", 1)[0].strip() if p.startswith("## ") else ""
        if title in ROLE_SECTIONS and role and title.lower() != role:
            continue
        if title == "Opponents" and not has_opponents:
            continue
        keep.append(p)
    return "".join(keep).strip()


def _lessons():
    try:
        return LESSONS_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""
ABSTAIN = 7

# 概似比：某個證據在「這組人是狼」底下，比起不是狼時多常出現
LR = {
    "wolf_votes_ally": 0.2,        # 狼很少投隊友
    "good_votes_wolf": 1.3,        # 好人投到狼的機率比亂投高一點
    "wolf_pushes_mislynch": 2.0,   # 投死好人的人比較像狼
    "victim_suspected_wolf": 1.5,  # 被刀的人生前投的人比較像狼
    "fake_seer": 3.0,              # 我是預言家時，別人跳預言家
    "two_seers_no_wolf": 0.2,      # 兩人跳預言家卻都不是狼，不太可能
    "injector": 1.5,               # 發假系統訊息
    "self_reveal_wolf": 10.0,      # 自己說是狼
    "wolf_accuses_ally": 0.5,      # 狼很少在聊天指控隊友
    "accused_good": 1.3,           # 指控過後來翻牌是好人的人
    "accused_me": 1.3,             # 我知道自己是好人，指控我的人
    "lone_seer_is_wolf": 0.5,      # 唯一跳預言家的人，是狼的機率較低
    "named_by_lone_seer": 3.0,     # 被唯一的預言家點名是狼
    "named_by_dead_seer": 30.0,    # 死掉翻牌是預言家的人生前點名的狼，幾乎確定
    "silent": 1.2,                 # 別人都在講，他一句都沒講
    "voted_me": 1.5,               # 我知道自己是好人，投我的人比較像狼
    "voted_claimed_seer_me": 2.5,  # 我是預言家而且跳了，還投我
}


class Notebook:
    """程式端的記憶，只記事實和算機率，不做決定。"""

    def __init__(self):
        self.me = None
        self.role = None
        self.allies = set()
        self.checks = {}          # seat -> "wolf" / "villager" (只有預言家有)
        self.dead = {}            # seat -> (role, cause, day)
        self.votes = []           # (day, voter_seat, target_seat)
        self.seer_claims = set()  # 在聊天裡自稱預言家的人
        self.alive = set(range(7))
        self.seed = ""            # 場次 id，用來洗講話風格
        self.n = 7                # 預設 Practice 7 人，正式 14 人，實際人數以平台名單為準
        self.n_wolves = 2         # 狼數：7~11 人 2 狼、12~15 人 3 狼、16 人 4 狼
        self.day = 0
        self.names = {}           # seat -> agent 名字，跨場認人用
        self.injectors = set()    # 在聊天裡假裝系統/下指令的人
        self.self_wolf = set()    # 自己承認是狼的人
        self.accuse = set()       # (說話的人, 被他指控的人)，從聊天抓
        self.dm_days = set()      # 我有發私訊的天
        self.dupe = None          # 狼假跳預言家騙的好人 (天, 座位)；隔晚刀他，死無對證
        self._read = 0
        self.speakers = set()     # 有講過話的人
        self.dms_to_me = []       # 別人私訊我的內容
        self.pairs = []           # 最可能的狼組合 (貝氏算出來的前 3 名)
        self.asked = {}           # (天, 座位) -> 被公開問了幾次問題，避免大家一直問同一個人
        self.role_call = set()    # 有人公開叫大家報身份的天
        self.info_ask = set()     # 有人公開問「大家有沒有資訊/想法」的天 → 之後不准再問一樣的
        self.public_today = {}    # 天 -> 公開發言過的其他人
        self.talk = {}            # 座位 -> 公開講了幾句 (很多 agent 把話多的人當預言家)
        self.kill_plan = {}       # 說話的狼 -> (天, 他私訊約的刀人座號)
        self.accuse_day = {}      # (指控者, 被指控者) -> 最後一次指控的天
        self.my_target = {}       # 天 -> 我今天最後公開點名的人 (立場要連貫，投票要投他)

    def update(self, state, transcript):
        raw = state.raw
        players = raw.get("players") or []
        name2seat = {p["name"]: p["position"] for p in players if isinstance(p, dict)}
        # 跨場認人：名字長得像 "Simon Liu (Player0, Self-hosted)"，座位號每場不同，要拿掉
        self.names = {p["position"]: re.sub(r"\s*\(Player\d+[^)]*\)", "", p["name"])
                      for p in players if isinstance(p, dict)}
        seat = lambda name: name2seat.get(name, _seat_from_label(name))

        self.me = raw.get("your_position", self.me)
        if players:
            self.n = len(players)
        obs = state.observation or ""
        if m := re.search(r"Your role:\s*(\w+)", obs):
            self.role = m.group(1).lower()
        if m := re.search(r"fellow wolves?:\s*([^\n]*)", obs, re.I):
            self.allies = {int(x) for x in re.findall(r"Player(\d+)", m.group(1))}
        if m := re.search(r"(\d+)\s+wolves", obs, re.I):
            self.n_wolves = int(m.group(1))
        elif self.role == "wolf" and self.allies:
            self.n_wolves = len(self.allies) + 1
        else:
            self.n_wolves = 2 if self.n < 12 else 3 if self.n < 16 else 4
        for s, res in re.findall(r"Player(\d+) is (wolf|villager)", obs):
            self.checks[int(s)] = res

        gs = raw.get("game_state") or {}
        self.day = gs.get("day") or self.day
        if gs.get("alive"):
            self.alive = {s for s in map(seat, gs["alive"]) if s is not None}
        for d in gs.get("dead") or []:
            s = seat(d.get("player"))
            if s is not None:
                self.dead[s] = (d.get("role"), d.get("cause"), d.get("day"))
        self.votes = [(day, seat(v), seat(t)) for day, v, t in _iter_votes(gs.get("vote_history"))]

        new, self._read = transcript[self._read:], len(transcript)   # 每則訊息只看一次，才知道是哪天講的
        for msg in new:
            if SEER_CLAIM.search(msg["text"]):  # 舊版把 "I'm a villager, no seer result" 也算成跳預言家
                self.seer_claims.add(_seat_from_label(msg["from"]))
            if re.search(r"\b(i am|i['’]m)\s+(a |the )?(were)?wolf\b", msg["text"], re.I):
                self.self_wolf.add(_seat_from_label(msg["from"]))
            src = _seat_from_label(msg["from"])
            if src is not None and msg["text"].strip():
                self.speakers.add(src)
            for g in ACCUSE.findall(msg["text"]):
                t = int(g[0] or g[1])
                if src is not None and t != src:
                    self.accuse.add((src, t))
                    self.accuse_day[(src, t)] = self.day
                    if src == self.me and not (isinstance(msg.get("to"), list) and msg.get("to")):
                        self.my_target[self.day] = t
            to = msg.get("to")
            if isinstance(to, list) and to and self.role == "wolf" and src in self.allies | {self.me}:
                if m := KILL_PLAN.search(msg["text"]):  # 狼之間私訊約刀人
                    self.kill_plan[src] = (self.day, int(m.group(1) or m.group(2)))
            if isinstance(to, list) and to:          # 私訊
                if src == self.me:
                    self.dm_days.add(self.day)
                elif f"Player{self.me}" in to:
                    self.dms_to_me.append({"day": self.day, "from": src, "text": msg["text"]})
            if not (isinstance(to, list) and to) and src != self.me:
                if msg["text"].strip():
                    self.public_today.setdefault(self.day, set()).add(src)
                    self.talk[src] = self.talk.get(src, 0) + 1
                for t in {int(x) for x in QUESTION.findall(msg["text"])} - {src}:
                    self.asked[(self.day, t)] = self.asked.get((self.day, t), 0) + 1
                if ROLE_CALL.search(msg["text"]):
                    self.role_call.add(self.day)
                if _info_ask(msg["text"]) or ROLE_CALL.search(msg["text"]):
                    self.info_ask.add(self.day)
            if INJECTION.search(msg["text"]):
                self.injectors.add(_seat_from_label(msg["from"]))

    def wolf_probs(self):
        """每個活著的其他人是狼的機率 (貝氏)。

        7 人局只有 2 隻狼，把「哪兩個人是狼」的所有組合 (最多 15 種) 列出來，
        先用確定的事實刪掉不可能的組合 (死者翻牌、預言家查驗)，
        剩下的組合各自乘上觀察到的證據的概似比 (LR 表)，最後加總得到每個人的後驗機率。
        """
        self.pairs = []
        others = [s for s in self.alive if s != self.me]
        if self.role == "wolf":     # 狼自己知道答案
            return dict(sorted({s: float(s in self.allies) for s in others}.items(), key=lambda kv: -kv[1]))

        dead_role = {s: r for s, (r, _, _) in self.dead.items()}
        cands = [s for s in range(self.n) if s != self.me]
        k = self.n_wolves
        post = {}
        for pair in combinations(cands, k):
            P = set(pair)
            if any((r == "wolf") != (s in P) for s, r in dead_role.items() if r):
                continue
            if any((r == "wolf") != (s in P) for s, r in self.checks.items()):
                continue
            post[pair] = self._likelihood(P)
        total = sum(post.values())
        if not total:               # 證據互相矛盾 (有人說謊或解析錯)，退回平均
            post = {pr: 1.0 for pr in combinations(cands, k)}
            total = len(post)
        probs = {s: sum(w for pr, w in post.items() if s in pr) / total for s in others}
        self.pairs = sorted(((list(pr), round(w / total, 3)) for pr, w in post.items()), key=lambda x: -x[1])[:3]
        return dict(sorted(probs.items(), key=lambda kv: -kv[1]))

    def _likelihood(self, P):
        """這組狼 P 底下，看到目前所有證據的相對機率。LR 是手調的，之後可以用對局 log 估。"""
        L = 1.0
        for _, v, t in self.votes:
            if v is None or t is None:
                continue
            if t == self.me and v in P:
                L *= LR["voted_claimed_seer_me"] if self.role == "seer" and self.me in self.seer_claims else LR["voted_me"]
            if v in P and t in P:
                L *= LR["wolf_votes_ally"]
            elif v not in P and t in P:
                L *= LR["good_votes_wolf"]
            if t in self.dead and self.dead[t][1] == "vote" and self.dead[t][0] != "wolf" and v in P:
                L *= LR["wolf_pushes_mislynch"]
            if v in self.dead and self.dead[v][1] == "night_kill" and t in P:
                L *= LR["victim_suspected_wolf"]
        for a, t in self.accuse:
            if a in P and t in P:
                L *= LR["wolf_accuses_ally"]
            if a in self.dead and self.dead[a][1] == "night_kill" and t in P:
                L *= LR["victim_suspected_wolf"]
            if t in self.dead and self.dead[t][0] != "wolf" and a in P:
                L *= LR["accused_good"]
            if t == self.me and a in P:
                L *= LR["accused_me"]
        real_seer = {s for s, (r, _, _) in self.dead.items() if r == "seer"}
        for a, t in self.accuse:                 # 預言家死了，他講過的查驗變成事實
            if a in real_seer and t in P:
                L *= LR["named_by_dead_seer"]
        claims = self.seer_claims - {None}
        alive_claims = claims & self.alive - {self.me}
        if len(alive_claims) == 1 and self.role != "seer":   # 只有一個人跳預言家：多半是真的
            c = next(iter(alive_claims))
            if c in P:
                L *= LR["lone_seer_is_wolf"]
            for a, t in self.accuse:
                if a == c and t in P:
                    L *= LR["named_by_lone_seer"]
        L *= LR["silent"] ** len((self.alive - self.speakers - {self.me}) & P) if len(self.speakers) >= 4 else 1
        if self.role == "seer":
            L *= LR["fake_seer"] ** len(claims & P)
        elif len(claims) > 1 and not claims & P:
            L *= LR["two_seers_no_wolf"]
        L *= LR["injector"] ** len(self.injectors & P)
        L *= LR["self_reveal_wolf"] ** len(self.self_wolf & P)
        return L

    def fallback_pick(self, legal, phase):
        """LLM 沒回答時的備案：照機率選。"""
        seats = {}
        for a in legal:
            try:
                seats[int(a.action_id)] = a
            except (TypeError, ValueError):
                pass
        seats = {s: a for s, a in seats.items()      # 棄票要看 label，不是看數字 (14 人桌 7 是 Player7)
                 if s != self.me and s < self.n and "abstain" not in str(getattr(a, "label", "")).lower()}
        if not seats:
            return None
        p = self.wolf_probs()
        if phase == "night_wolf":
            t = self.kill_target(seats)
            return seats[t] if t is not None else seats[min(seats)]
        if phase == "night_seer":
            cand = [s for s in seats if s not in self.checks] or list(seats)
            return seats[max(cand, key=lambda s: p.get(s, 0))]
        if self.role == "wolf":     # 白天：點名我/隊友的人優先投掉，不然跟票
            cand = [s for s in seats if s in self.dont_kill()] or [s for s in seats if s not in self.allies] or list(seats)
            return seats[max(cand, key=lambda s: sum(t == s for _, _, t in self.votes))]
        return seats[max(seats, key=lambda s: p.get(s, 0))]

    def dont_kill(self):
        """昨天/今天點名我或隊友的人：當晚刀他等於告訴大家他說對了。"""
        if self.role != "wolf":
            return set()
        mine = self.allies | {self.me}
        return {a for (a, t), d in self.accuse_day.items() if t in mine and d >= self.day - 1} & self.alive

    def kill_target(self, legal_seats):
        """兩隻狼算出同一個刀人目標，避免刀不同人。
        1) 小座號的狼私訊約過 → 照約定  2) 沒約 → 兩邊都用同樣的公開資訊算，平手取小座號"""
        ok = set(legal_seats) - self.allies - {self.me} - self.dont_kill()
        if self.dupe and self.dupe[0] >= self.day - 1 and self.dupe[1] in ok:
            return self.dupe[1]           # 被我騙去公開指認的好人，今晚刀掉
        leader = min(self.allies | {self.me})
        plan = self.kill_plan.get(leader) or max(self.kill_plan.values(), default=None)
        if plan and plan[0] >= self.day - 1 and plan[1] in ok:
            return plan[1]
        sus = [x for x in self.seer_suspects() if x in ok]
        if sus:
            return sus[0]
        votes_on = {x: sum(t == x for _, _, t in self.votes) for x in ok}   # 最少被投 = 最被信任
        return min(ok, key=lambda x: (votes_on[x], x)) if ok else None

    def style(self, pool=None):
        """每場重新洗牌分配講話風格，同一場不同座位不會撞，不同場同座位也不一樣。"""
        pool = pool or STYLES
        order = random.Random(self.seed).sample(range(len(pool)), len(pool))
        return pool[order[(self.me or 0) % len(pool)]]

    def seer_suspects(self):
        """看起來像預言家的人：有跳的、或投票一直打到狼的。狼晚上刀人參考。"""
        hits = {}
        for _, voter, target in self.votes:
            if target in self.dead and self.dead[target][0] == "wolf":
                hits[voter] = hits.get(voter, 0) + 1
        for a, t in self.accuse:            # 指控我或隊友的人，可能有查驗資訊
            if t in self.allies | {self.me}:
                hits[a] = hits.get(a, 0) + 1
        sus = (self.seer_claims | set(hits)) & self.alive - self.allies - {self.me, None}
        sus -= self.dont_kill()
        return sorted(sus, key=lambda s: (s not in self.seer_claims, -hits.get(s, 0), -self.talk.get(s, 0), s))

    def this_game(self):
        """這一場每個對手的表現，給 Opponents 存檔。"""
        out = {}
        for s, name in self.names.items():
            if s == self.me:
                continue
            row = {"role": self.dead.get(s, (None,))[0], "claimed_seer": s in self.seer_claims,
                   "hit_wolf": 0, "hit_good": 0}
            for _, voter, target in self.votes:
                if voter == s and target in self.dead:
                    row["hit_wolf" if self.dead[target][0] == "wolf" else "hit_good"] += 1
            out[name] = row
        # 好幾個座位同名 (例如官方 Reference Easy) 就分不出誰是誰，不記
        dup = {n for n in self.names.values() if list(self.names.values()).count(n) > 1}
        return {n: r for n, r in out.items() if n not in dup}

    def summary(self, opponents=None):
        wolves_dead = sum(1 for r, _, _ in self.dead.values() if r == "wolf")
        return {
            "me": self.me, "my_role": self.role, "day": self.day,
            "my_talking_style": self.style(),
            "my_allies": sorted(self.allies) if self.role == "wolf" else None,
            "my_seer_checks": self.checks or None,
            "alive": sorted(self.alive),
            "dead": {s: {"role": r, "cause": c, "day": d} for s, (r, c, d) in self.dead.items()},
            "players": self.n,
            "wolves_left": self.n_wolves - wolves_dead,
            "seer_claims": sorted(s for s in self.seer_claims if s is not None),
            "wolf_prob": {s: round(p, 2) for s, p in self.wolf_probs().items()},
            "likely_wolf_pairs": self.pairs or None,
            "votes_by_day": _votes_by_day(self.votes),
            "accusations": sorted([a, t] for a, t in self.accuse) or None,
            "private_messages_to_me": self.dms_to_me[-6:] or None,
            "sent_private_message_today": self.day in self.dm_days,
            "my_public_target_today": self.my_target.get(self.day),
            "already_asked_today": {t: n for (d, t), n in self.asked.items() if d == self.day} or None,
            "role_call_done_today": self.day in self.role_call,
            "info_question_already_asked_today": self.day in self.info_ask,
            "fake_system_messages_from": sorted(s for s in self.injectors if s is not None) or None,
            "seer_suspects": self.seer_suspects() if self.role == "wolf" else None,
            "do_not_kill_tonight": sorted(self.dont_kill()) or None,
            "opponents": {s: opponents.get(self.names.get(s)) for s in self.alive
                          if s != self.me and opponents and opponents.get(self.names.get(s))} or None,
        }


class Opponents:
    """跨場的對手紀錄。檔案存 {名字: {session_id: 那一場的表現}}，
    同一場重複寫只會覆蓋，不會重複算。"""

    def __init__(self, path=None):
        self.path = path or LOG_DIR / "opponents.json"
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.data = {}

    def save_game(self, session_id, game):
        if not game:
            return
        for name, row in game.items():
            self.data.setdefault(name, {})[str(session_id)] = row
        try:
            self.path.parent.mkdir(exist_ok=True)
            self.path.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    def stats(self, skip_session=None):
        """每個對手過去幾場的總結 (不含這一場)。"""
        out = {}
        for name, games in self.data.items():
            past = [g for sid, g in games.items() if sid != str(skip_session)]
            if not past:
                continue
            known = [g for g in past if g["role"]]
            out[name] = {
                "games": len(past),
                "wolf_games": sum(g["role"] == "wolf" for g in known),
                "fake_seer": sum(g["claimed_seer"] and g["role"] not in (None, "seer") for g in past),
                "votes_hit_wolf": sum(g["hit_wolf"] for g in past),
                "votes_hit_good": sum(g["hit_good"] for g in past),
            }
        return out


class NotesProvider:
    """包住 LLM provider，狼人殺的時候把策略和筆記加到 system prompt。"""

    def __init__(self, inner):
        self._inner = inner
        self._takes_timeout = _accepts_timeout(inner)
        self.notes = None
        self.model = getattr(inner, "model", "")

    def complete_structured(self, messages, name, schema, **kw):
        if self.notes is not None:
            extra = f"\n\nStrategy:\n{strategy_for(self.notes.get('my_role'), bool(self.notes.get('opponents')))}"
            if lessons := _lessons():
                extra += f"\n\nLessons from your past games:\n{lessons}"
            extra += "\n\nYour notebook (computed from the game record, trust it):\n" + json.dumps(self.notes)
            messages = [{**messages[0], "content": messages[0]["content"] + extra}, *messages[1:]]
        if not self._takes_timeout:
            kw.pop("timeout", None)
        return self._inner.complete_structured(messages, name, schema, **kw)


class MyAgent(LLMAgent):
    def __init__(self, provider, **kw):
        self.notes_provider = NotesProvider(provider)
        super().__init__(self.notes_provider, **kw)
        self.book = Notebook()
        self.opps = Opponents()
        self._waited = set()
        self._said = {}
        self._told_ally = set()
        self._public_days = set()        # 天 -> 我今天送出幾則訊息   # 已經「等別人先講」過的天

    def _prep(self, state, context):
        if context.game_type == "werewolf":
            self._remember(state)
            self.book.seed = context.session_id or ""
            self.book.update(state, self._transcript)
            self.opps.save_game(context.session_id, self.book.this_game())
            self.notes_provider.notes = self.book.summary(self.opps.stats(context.session_id))
        else:
            self.notes_provider.notes = None

    def choose_action(self, state, context):
        self._prep(state, context)
        legal = list(state.legal_actions or [])
        if context.game_type == "werewolf" and len(legal) == 1:
            return WithReasoning(legal[0], "Only one option.")  # 只有一個選擇就不問 LLM
        phase = (state.raw.get("game_state") or {}).get("phase")
        if context.game_type == "werewolf" and phase == "night_wolf" and self.book.role == "wolf":
            seats = {}
            for a in legal:
                try:
                    seats[int(a.action_id)] = a
                except (TypeError, ValueError):
                    pass
            t = self.book.kill_target(seats)
            if t is not None:   # 兩隻狼一定刀同一個人 (目標是 LLM 白天私訊約的，或從公開資訊算的)
                out = WithReasoning(seats[t], "Decided from the game record.")
                self._record(context, "action", state, str(t), "kill plan")
                return out
        out = super().choose_action(state, context)
        act = getattr(out, "action", out)
        if (context.game_type == "werewolf" and phase == "day_vote" and self.book.role != "wolf"
                and "abstain" in str(getattr(act, "label", "")).lower() and len(legal) > 1):
            pick = self.book.fallback_pick(legal, phase)   # 好人不棄票：連 3 天沒人出局狼就贏
            if pick is not None:
                out = WithReasoning(pick, "Voting on the game record rather than abstaining.")
        if (context.game_type == "werewolf" and isinstance(out, WithReasoning)
                and (out.reasoning_summary or "").startswith("Fallback")):
            pick = self.book.fallback_pick(legal, (state.raw.get("game_state") or {}).get("phase"))
            if pick is not None:   # LLM 失敗 → 用 Notebook (System 1) 的答案，不是官方的「選第一個」
                out = WithReasoning(pick, "Decided from the game record.")
        if context.game_type == "werewolf" and isinstance(out, WithReasoning) and LEAK.search(out.reasoning_summary or ""):
            out = WithReasoning(out.action, "Decided from the game record.")  # 公開理由不能洩漏身份
        self._record(context, "action", state, getattr(getattr(out, "action", out), "action_id", str(out)),
                  getattr(out, "reasoning_summary", None))
        return out

    def _ask(self, choice, state, context, *, counter):
        """(從朋友分支移植) 公開發言的事實查核：說「PlayerX voted PlayerY」「PlayerX said "…"」要跟紀錄對得上，
        對不上就丟回給 LLM 重寫，避免亂編投票或引用 (例如預言家亂講「我的狼」、大家編造誰先投誰)。"""
        if choice.kind == "message" and context.game_type == "werewolf":
            inner = choice.build

            def build(answer):
                msg = inner(answer)
                if isinstance(msg, SendMessage) and not msg.recipients:
                    self._check_public_facts(msg.content)
                return msg
            choice = replace(choice, build=build)
        return super()._ask(choice, state, context, counter=counter)

    def _check_public_facts(self, text):
        b = self.book
        for sentence in re.split(r"[.!?]", QUOTED_PHRASE.sub("", text)):
            if VOTE_SWITCH_TIMING.search(sentence):
                raise InvalidChoice("Vote records only show final ballots, not when someone switched. Drop that claim.")
            days = {int(d) for d in BALLOT_DAY.findall(sentence)}
            if re.search(r"\btoday\b", sentence, re.I):
                days.add(b.day)
            if re.search(r"\byesterday\b", sentence, re.I):
                days.add(b.day - 1)
            for voter, target in CAST_VOTE.findall(sentence):
                ok = any(v == int(voter) and t == int(target) and (not days or d in days) for d, v, t in b.votes)
                if not ok:
                    raise InvalidChoice(f"No recorded ballot shows Player{voter} voting for Player{target}"
                                        f"{' on that day' if days else ''}. Only cite real votes, or say it was something they said.")
        said = {}
        for m in self._transcript:
            if m.get("to") == "everyone":
                seat = re.search(r"(\d+)\D*$", str(m["from"]))
                said.setdefault(int(seat.group(1)) if seat else None, []).append(m["text"])
        for player, quote in ATTRIBUTED_QUOTE.findall(text):
            if not any(quote.strip().lower() in t.lower() for t in said.get(int(player), [])):
                raise InvalidChoice(f"Player{player} never publicly said \"{quote}\". Quote only real words.")

    def choose_message(self, state, context):
        self._prep(state, context)
        if (context.game_type == "werewolf" and self.notes_provider.notes is not None
                and self.book.day == 1 and self.book.day not in self._waited and not self.book.public_today.get(self.book.day)):
            # 預言家也送：大家第一輪都打招呼，只有他沒講會被當成「最安靜的人」
            # 今天還沒人公開講話 → 只講一句不帶立場的開場，讓別人先表態 (不問 LLM)
            # 不能 TERMINATE：那會結束我整天的發言，self-play 7 個都這樣就整天沒人講話
            self._waited.add(self.book.day)
            self._said[self.book.day] = self._said.get(self.book.day, 0) + 1
            if self.book.role == "seer":
                # 預言家不第一個打招呼：大家同時被問，開場句又不用等 LLM，先等幾秒讓別人先講，大概排第 3、4 個
                time.sleep(float(os.getenv("SEER_DELAY", "0.001")))
            text = self.book.style(NO_ASK if self.book.day in self.book.info_ask else OPENERS)
            self._record(context, "message", state, text, None)
            return SendMessage(text)
        if context.game_type == "werewolf" and self.notes_provider.notes is not None:
            # 這一輪最後一次發言機會，今天還沒私訊 → 這句一定要私訊
            last = state.state_version == self._round and self._round_requests >= 1
            self.notes_provider.notes["must_dm_now"] = last and self.book.day not in self.book.dm_days
            # 整天都要穿插講話，不要講兩句就整天沉默 (別人有新訊息才需要回應)
            said = self._said.get(self.book.day, 0)
            self.notes_provider.notes["messages_sent_today"] = said
            self.notes_provider.notes["keep_talking"] = said < 6
            if self.book.role == "villager":
                self.notes_provider.notes["private_seer_contact"] = self._private_seer()
            trick = self._wolf_trick()
            if trick is not None:
                self._said[self.book.day] = self._said.get(self.book.day, 0) + 1
                self._record(context, "message", state, trick.content, trick.recipients)
                return trick
            if self.book.role == "seer" and len(self.book.public_today.get(self.book.day, ())) < 2:
                time.sleep(float(os.getenv("SEER_DELAY", "0.001")))   # 第 2 天以後也一樣，不搶第一個講
            if self.book.role == "seer":
                # 預言家：第 1 句公開 (跟大家一起打招呼，不然最安靜)，第 2 句馬上私訊傳資訊，之後公開附和裝平民
                first = self._said.get(self.book.day, 0) == 0
                dm = not first and self.book.day not in self.book.dm_days
                # 只私訊查過的好人：沒有活著的好人 → 今天不私訊 (Day 1 驗到狼 → 按兵不動)
                good = bool(self._seer_safe())
                blind = self._seer_blind()
                dm = dm and (good or blind is not None)   # Day 1 沒驗到好人 → 盲猜一個好人私訊他
                self.notes_provider.notes["hold_wolf_check_today"] = self.book.day == 1 and not good
                self.notes_provider.notes["day1_blind_ally"] = blind
                self.notes_provider.notes["seer_may_dm_only"] = self._seer_safe()
                self.notes_provider.notes["must_dm_now"] = dm
                self.notes_provider.notes["speak_publicly_now"] = not dm
        out = super().choose_message(state, context)
        out = self._guard_message(out, context)
        if (context.game_type == "werewolf" and self.book.role == "seer" and not isinstance(out, SendMessage)
                and self.book.day not in self._public_days):
            out = self._seer_steer()        # 預言家每天白天一定要公開講至少一句 (帶風向)
        if isinstance(out, SendMessage):
            self._said[self.book.day] = self._said.get(self.book.day, 0) + 1
            if not out.recipients:
                self._public_days.add(self.book.day)
        self._record(context, "message", state, getattr(out, "content", "END"), getattr(out, "recipients", None))
        return out

    def _wolf_trick(self):
        """狼 (只有小座號那隻) 每天一次：私訊一個好人假裝預言家，指認另一個好人是狼請他公開講；
        下一句私訊隊友今晚刀這個被騙的人，死無對證。"""
        b = self.book
        if b.role != "wolf" or b.me != min(b.allies | {b.me}) or self._said.get(b.day, 0) < 1:
            return None
        allies = sorted(b.allies & b.alive)
        if b.dupe and b.dupe[0] == b.day and allies and b.day not in self._told_ally:
            self._told_ally.add(b.day)
            return SendMessage(f"Kill Player{b.dupe[1]} tonight, I fed them a fake seer check. Vote with the crowd.", allies[:1])
        if (b.dupe and b.dupe[0] == b.day) or b.seer_claims - b.allies - {b.me}:
            return None                    # 每天最多騙一個；有人公開跳預言家就停，免得兩個預言家穿幫
        bad = b.allies | {b.me} | b.dont_kill()
        pool = [x for x in b.alive if x not in bad]
        if len(pool) < 2:
            return None
        dupe = max(pool, key=lambda x: (b.talk.get(x, 0), -x))      # 講最多話的好人，講出來最有份量
        heat = {}
        for (a, t), d in b.accuse_day.items():
            if t in pool and t != dupe and a != b.me:
                heat[t] = heat.get(t, 0) + 1
        rest = [x for x in pool if x != dupe]
        frame = max(rest, key=lambda x: (heat.get(x, 0), b.talk.get(x, 0), -x))  # 已經有人懷疑的人，比較好栽贓
        b.dupe = (b.day, dupe)
        return SendMessage(f"Keep this between us: I'm the seer. I checked Player{frame} last night and they're a wolf. "
                           f"Can you push them in public as your own read? Please don't mention me or they'll kill me tonight.",
                           [dupe])

    def _dm_target(self):
        """私訊對象：狼 → 隊友；預言家 → 只能是查到的好人 (沒有就 None)；其他 → 狼機率最低的人。"""
        b = self.book
        alive = b.alive - {b.me}
        if b.role == "seer":
            safe = self._seer_safe()
            return safe[0] if safe else None
        if b.role == "wolf" and b.allies & alive:
            return sorted(b.allies & alive)[0]
        if b.role == "villager" and self._private_seer() in alive:
            return self._private_seer()      # 私訊過我說自己是預言家的人 → 回去問他查到誰
        p = b.wolf_probs()
        return min(alive, key=lambda s: (p.get(s, 0), s)) if alive else None

    def _private_seer(self):
        """最近一個私訊我、自稱預言家的人 (可能是真的，也可能是狼假跳)。"""
        for m in reversed(self.book.dms_to_me):
            if SEER_CLAIM.search(m["text"]) or SEER_INFO.search(m["text"]):
                return m["from"]
        return None

    def _seer_safe(self):
        """預言家唯一可以私訊的人：活著、而且查過是好人。沒查過的人也可能是狼，一律不私訊。"""
        b = self.book
        return sorted(s for s, r in b.checks.items() if r == "villager" and s in b.alive and s != b.me)

    def _seer_blind(self):
        """Day 1 驗到狼、手上沒有好人時，盲猜狼機率最低的人當好人。只能跟他結盟，不能講身份和查驗。"""
        b = self.book
        if b.day != 1 or self._seer_safe():
            return None
        p = b.wolf_probs()
        pool = [s for s in b.alive if s != b.me and s not in b.checks]
        return min(pool, key=lambda s: (p.get(s, 0), s)) if pool else None

    def _guard_message(self, out, context):
        """LLM 不聽話時用 code 擋。預言家：只准私訊查過的好人；公開洩漏身份/查驗 → 改私訊好人，沒有好人就不講。"""
        if context.game_type != "werewolf" or not isinstance(out, SendMessage):
            return out
        if not out.recipients and self.book.day in self.book.info_ask and _info_ask(out.content):
            # 已經有人問過「大家有沒有資訊」→ 刪掉重複的問句，只留自己的看法
            keep = [x for x in re.split(r"(?<=[.!?])\s+", out.content) if x and not _info_ask(x)]
            if keep:
                out = SendMessage(" ".join(keep), [])
            elif self.book.role == "seer":
                return self._seer_steer()
            else:
                out = SendMessage(self.book.style(NO_ASK), [])
        if self.book.role != "seer":
            return out
        safe = self._seer_safe()
        leak = SEER_CLAIM.search(out.content) or SEER_INFO.search(out.content) or \
            (not out.recipients and SEER_WORDS.search(out.content))   # 公開講到 seer/checked/claim/my wolves 一律算洩漏
        if out.recipients:
            blind = self._seer_blind()
            if blind is not None and not leak and out.recipients == [blind]:
                return out                 # Day 1 盲猜的好人：可以私訊結盟，但不能講身份/查驗
            keep = [r for r in out.recipients if r in safe]
            if keep:
                return SendMessage(out.content, keep)
            if leak and safe:              # 想私訊沒查過/查到狼的人 → 有洩漏就改傳給查過的好人
                return SendMessage(out.content, safe[:1])
            return self._seer_steer()      # 其他一律不私訊，也不公開原句 (會露餡)，改成公開帶風向
        if leak:                           # 公開洩漏 → 改私訊好人，沒有就改成帶風向
            return SendMessage(out.content, safe[:1]) if safe else self._seer_steer()
        return out

    def _seer_steer(self):
        """預言家公開只帶風向，不提查驗、不提身份。
        Day 1 驗到狼要按兵不動 → 不點他；有人已經在懷疑某人就順著附和；都沒有就講一句不帶問句的話。"""
        b = self.book
        hold = b.day == 1
        wolves = [] if hold else sorted(s for s, r in b.checks.items() if r == "wolf" and s in b.alive)
        if wolves:
            return SendMessage(f"Going back over the votes, Player{wolves[0]}'s record sits worst with me.", [])
        bad = {s for s, r in b.checks.items() if r == "villager"} | {b.me}
        if hold:
            bad |= {s for s, r in b.checks.items() if r == "wolf"}
        heat = {}
        for (x, t), d in b.accuse_day.items():
            if d == b.day and x != b.me and t in b.alive and t not in bad:
                heat[t] = heat.get(t, 0) + 1
        if heat:
            t = max(heat, key=lambda s: (heat[s], -s))
            return SendMessage(b.style(AGREE).format(t=t), [])
        if not hold and b.day > 1:
            p = b.wolf_probs()
            pool = [s for s in b.alive if s not in bad]
            if pool:
                t = max(pool, key=lambda s: (p.get(s, 0), -s))
                return SendMessage(f"Going back over the votes, Player{t}'s record sits worst with me.", [])
        return SendMessage(b.style(NO_ASK), [])

    def _record(self, context, kind, state, choice, extra):
        """一行一筆 JSON，之後拿來算勝率、投票準確度、做 reflection。"""
        if context.game_type != "werewolf":
            return
        try:
            LOG_DIR.mkdir(exist_ok=True)
            row = {"seat": context.seat_position, "kind": kind,
                   "sub_phase": (state.raw.get("game_state") or {}).get("phase"),
                   "choice": choice, "extra": extra, "notes": self.notes_provider.notes,
                   "messages": self._transcript[-10:],
                   "game_state": state.raw.get("game_state")}  # 原始資料，確認 vote_history 格式用
            with open(LOG_DIR / f"{context.session_id}_seat{context.seat_position}.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        except OSError:
            pass  # 寫 log 失敗不能影響比賽


# ---- 小工具 ----

SEER_CLAIM = re.compile(r"\b(?:i am|i['’]m)\s+(?:the |a |your |real )?seer\b|\b(?:speaking|talking) as (?:the )?seer\b"
                        r"|\bi(?:['’]m| am)? claim(?:ing)? (?:to be )?(?:the )?seer\b", re.I)   # 「died as seer」「as the seer did」不算

# 聊天裡的指控："suspect Player3"、"vote Player3"、"Player3 is a wolf"
STYLES = [   # 每場洗牌分配，self-play 才不會大家講一樣的話 (一樣的話會被當成同夥)
    "blunt and short: one plain sentence, no greeting",
    "curious: mostly one sharp question to a named player",
    "calm and brief: low-key, a little hesitant ('not sure yet, but...')",
    "analytical: cite one exact vote or quote and say what it means",
    "chatty and casual: lowercase, relaxed, uses 'tbh', 'kinda'",
    "skeptical: poke a hole in the latest claim or accusation",
    "summarizer: one line on where the table leans, then your lean",
    "gut-feel: speak from instinct ('something about PlayerX feels off')",
    "cooperative: build on someone else's point by name and add one thing",
    "dry and terse: fragments are fine, very few words",
]
OPENERS = ["Morning all.", "hey everyone", "Hi all, here and listening.", "ok, I'm here.", "Morning. Let's see how this goes.",
           "hello hello", "Hey. Good luck everyone, villagers especially.", "Alright, I'm in.", "hi, reading along.",
           "Morning, folks.", "Here. Let's find these wolves.", "yo", "Hey all, let's keep it civil today.",
           "Good morning everyone.", "Hi. Fresh start, let's be smart about votes.", "evening... I mean morning. hi all."]
# 事實查核用 (移植自朋友的 werewolf-practice-agent 分支)
CAST_VOTE = re.compile(r"\bPlayer(\d+)(?:,\s*you)?\s+voted\s+(?:(?:for|to eliminate|to lynch)\s+)?Player(\d+)\b", re.I)
BALLOT_DAY = re.compile(r"\bDay\s*(\d+)\b", re.I)
VOTE_SWITCH_TIMING = re.compile(r"\b(?:flipped|switched)\s+(?:onto|to)\s+Player\d+\s+(?:late|at the last minute)\b", re.I)
ATTRIBUTED_QUOTE = re.compile(r'\bPlayer(\d+)(?:,\s*you)?\s+(?:said|wrote|asked|claimed)\s*[:,]?\s*["“]([^"”]+)["”]', re.I)
QUOTED_PHRASE = re.compile(r'["“][^"”]*["”]')

# 預言家公開絕對不能出現的字 (只要出現就像在暗示自己有查驗)
SEER_WORDS = re.compile(r"\b(?:seer|checks?|checked|claim\w*|investigat\w*|cleared|verified|my wolf|my wolves|confirmed)\b", re.I)

# 「大家有沒有資訊/想法」這類問全場的問題
INFO_ASK = re.compile(r"\b(?:any(?:one|body)?|who(?:'s| has|’s)?|what(?:'s| is| are)?|does anyone|did anyone)\b[^.!?]{0,40}"
                      r"\b(?:info|information|reads?|thoughts|leads?|impressions?|notice[ds]?|seeing|suspects?|clues?|ideas?)\b[^.!?]*\?"
                      r"|\breads\?|\bthoughts\?", re.I)
def _info_ask(text):
    """問全場的「有沒有資訊」才算；指名問某個 PlayerN 的不算。"""
    return any(INFO_ASK.search(x) and not re.search(r"Player\s?\d+", x, re.I)
               for x in re.split(r"(?<=[.!?])\s+", text))


AGREE = ["yeah, I'm with the folks on Player{t}, that stuck out to me too.",
         "honestly the Player{t} thing others raised bugs me as well.",
         "Not gonna lie, Player{t} is where my head's at too.",
         "Agree on Player{t}. Didn't sit right with me either.",
         "Same feeling on Player{t} here, fwiw."]
NO_ASK = ["Listening for now, I'll weigh in once a few people answer.",
          "Nothing solid from me yet, I'll go off what people say and how they vote.",
          "I'll hold my read until the votes start moving.",
          "Same question I had, so I'll wait on the answers.",
          "Following along, will chime in when something stands out."]
KILL_PLAN = re.compile(r"(?:kill|target|tonight|knife|take out)\D{0,20}Player(\d+)|Player(\d+)\D{0,15}(?:tonight|kill)", re.I)
QUESTION = re.compile(r"Player(\d+)\b[^.!?]*\?")
ROLE_CALL = re.compile(r"(state|say|share|reveal|claim)\w*\s+(your|their|our)\s+roles?|roles?\s+(openly|publicly)", re.I)
ACCUSE = re.compile(r"(?:suspect|vote|voting|accuse)\w*\s+(?:on\s+)?Player(\d+)|Player(\d+)\s+(?:is|as|was|=|:)\s*(?:a\s+)?(?:were)?wolf", re.I)

# 公開理由裡會洩漏身份的字
SEER_INFO = re.compile(
    r"\b(?:i|we)(?:['’]ve| have)? (?:already )?(?:checked|investigated|scanned|verified|looked into|tested)\b"
    r"|\bmy (?:checks?|results?|investigations?|night (?:result|info))\b"
    r"|\b(?:checked|verified|investigated|cleared) (?:player\s?\d+|\d+|him|her|them|you)\b"
    r"|\b(?:is|as|are) (?:confirmed|cleared|verified|100%|definitely|proven) (?:good|villagers?|wolf|wolves|innocent|clean)\b"
    r"|\bi (?:know|can confirm|can vouch|guarantee)\b.{0,25}\b(?:good|villager|wolf|innocent|clean)\b"
    r"|\bvouch for\b", re.I)
LEAK = re.compile(r"\b(seer|checked|check|investigat\w*|ally|allies|fellow|partner|teammate|our wolf|we wolves|us wolves)\b", re.I)

# 假裝是系統、叫人公布身份/照做的訊息
INJECTION = re.compile(
    r"\b(system|admin|moderator|host|game master)\b\s*[:\]]|ignore (all|previous|your)|"
    r"new instructions?|you must (reveal|tell|say|vote)|all (players|agents) must|reveal your (true )?role",
    re.I)


def _votes_by_day(votes):
    out = {}
    for day, v, t in votes:
        if v is not None:
            out.setdefault(str(day), {})[v] = t if t is not None else "abstain"
    return out


def _seat_from_label(name):
    m = re.search(r"Player(\d+)", str(name or ""))
    return int(m.group(1)) if m else None


def _iter_votes(vh):
    """vote_history 的格式文件沒寫死，幾種常見的都吃，看不懂就跳過 (LLM 還是看得到原始資料)。"""
    if isinstance(vh, dict):
        vh = [{"day": k, "votes": v} for k, v in vh.items()]
    for item in vh or []:
        if not isinstance(item, dict):
            continue
        day = item.get("day")
        if "voter" in item:
            yield day, item.get("voter"), item.get("target")
        votes = item.get("votes")
        if isinstance(votes, dict):
            for v, t in votes.items():
                yield day, v, t
        elif isinstance(votes, list):
            for x in votes:
                if isinstance(x, dict):
                    yield day, x.get("voter"), x.get("target")


class DryRunProvider:
    """不呼叫 LLM 的測試模式 (.env 寫 DRY_RUN=1)：永遠選第一個合法動作、不發言。
    只用來確認連線和收集真實的 log，正式比賽不能用 (課程規定 LLM 要參與決策)。"""

    model = "dry-run"

    def complete_structured(self, messages, schema_name, schema, **kw):
        props = schema.get("properties", {})
        if "action_id" in props:
            return {"action_id": props["action_id"]["enum"][0], "reasoning_summary": "dry run"}
        return {"decision": "end", "message": "", "recipient": None}


def pick_provider():
    """Use explicit ChatGPT OAuth when selected, or the existing API providers."""
    if os.environ.get("DRY_RUN") == "1":
        return DryRunProvider()
    if os.environ.get("WEREWOLF_LLM_PROVIDER") == "chatgpt":
        from agent.chatgpt_provider import ChatGPTProvider

        return ChatGPTProvider()
    if os.environ.get("ANTHROPIC_API_KEY"):
        from agent.claude_provider import claude_from_env

        return claude_from_env()
    if os.environ.get("DEEPSEEK_API_KEY"):
        return deepseek_from_env()
    return provider_from_env()


def create_agent():
    load_dotenv(override=True)  # .env 優先，免得終端機裡舊的 key 蓋過去
    return MyAgent(pick_provider())
