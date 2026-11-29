"""Review public Preview candidates with paired native terminal continuations."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..game import ident
from ..planning_preview import publish_sets
from ..sim import fingerprint
from .pikapro_league import infer, legal_view, load_policy
from .pikapro_matches import export_team
from .pikapro_paired_lineups import LineupMenu, selected_index
from .pikapro_portable import native, wheel, machine_key
from .pikapro_selfplay import masked, shared_actions, simulation
from .preview_forecast_coverage import key as forecast_key, menu as forecast_menus


CHECKPOINTS = Path("checkpoints/policy-lab")
ANCHOR = CHECKPOINTS / "pikapro-entity-league-entity-v1/update-360.pt"
ALTERNATE = CHECKPOINTS / "pikapro-entity-width-w720-ppo180-v1/update-180.pt"
RIVALS = (CHECKPOINTS / "pikapro-ppo-small-v1/update-240.pt", CHECKPOINTS / "pikapro-ppo-30m-v1/update-120.pt")
RANKER = CHECKPOINTS / "pikapro-paired-lineup-v1/train-1536/selected.pt"
MODELS = (ANCHOR, ALTERNATE, *RIVALS, RANKER)

WIDTH = 10
MAX_SECONDS = 7.
MARGIN = .125


def lock(source, backend="serial", world_counts=(4,)):
    module = Path(__file__)
    helpers = ("pikapro_league.py", "pikapro_matches.py", "pikapro_paired_lineups.py",
               "pikapro_portable.py", "pikapro_selfplay.py", "pikapro_entities.py")
    paths = [module, *(module.with_name(name) for name in helpers), *MODELS]
    if backend == "batch":
        paths.append(module.with_name("native_preview_batch.py"))
    paths.append(module.with_name("preview_forecast_coverage.py"))
    paths.extend(path.parent / "config.json" for path in MODELS)
    return {"wheel": wheel(source, machine_key())["sha256"],
            "weights_and_code": {str(path): sha256(path.read_bytes()).hexdigest() for path in paths},
            "width": WIDTH, "added_preview_limit_seconds": MAX_SECONDS, "confirmation_edge": MARGIN,
            "backend": backend, "world_counts": list(world_counts)}


def lineup_order(action, positions):
    leads = tuple(positions[ident(mon)] for mon in action["leads"])
    back = tuple(sorted(positions[ident(mon)] for mon in action["bring"] if ident(mon) not in
                        {ident(lead) for lead in action["leads"]}))
    return (*leads, *back)


def opponent_worlds(forecast, limit):
    choices = {}
    for action, _ in forecast:
        choices.setdefault(forecast_key(action), action)
    menus = forecast_menus(forecast)
    primary = [choices[key] for key in menus["four_distinct"]]
    extra = [choices[key] for key in menus["six_balanced"][len(primary):len(primary) + 2]] if limit == 6 else []
    return primary, extra


def select_menu(anchor, ranked, nominated, actions, order, width=WIDTH):
    """Keep a cross-role shortlist while leaving the incumbent at index zero."""
    original = order(anchor)
    leads = {original[:2]}
    menu = {original: anchor}
    if nominated in actions:
        menu.setdefault(nominated, actions[nominated])
        leads.add(nominated[:2])
    for key in ranked:
        if key not in actions or key[:2] in leads:
            continue
        menu[key] = actions[key]
        leads.add(key[:2])
        if len(leads) == width - 4:
            break
    for key in ranked:
        if len(menu) >= width:
            break
        if key in actions:
            menu.setdefault(key, actions[key])
    return menu


class RolloutGrid:
    """Fix all opponent hypotheses and initial RNG per paired alternative."""

    def __init__(self, search, teams, opposing, draws, stage, seed):
        self.search = search
        entries = []
        seeds = np.random.default_rng(seed).permutation(len(opposing))
        for draw in range(draws):
            for index, foe in enumerate(opposing):
                for actor in (0, 1):
                    role = (draw + (int(seeds[index]) + stage) + actor) % 4
                    entries.append((actor, role, foe))
        self.sides, self.roles, self.foes = map(np.asarray, zip(*entries, strict=True))
        self.rows = np.arange(len(entries))
        self.env = simulation(search.rl, 2, [teams if side == 0 else teams[::-1] for side in self.sides],
                              len(entries), seed)
        self.seed = seed

    def __call__(self, order, deadline):
        if perf_counter() >= deadline:
            raise TimeoutError("Preview search budget elapsed")
        step = self.env.reset(seed=self.seed)
        actions = np.full((len(self.rows), 2), -1, dtype=np.int64)
        actions[self.rows, self.sides] = order
        actions[self.rows, 1 - self.sides] = self.foes
        if not step.masks[self.rows[:, None], np.arange(2), actions].all():
            raise ValueError("A projected Preview order was not legal in the native simulator")
        step = self.env.step(actions)
        finished = np.zeros(len(self.rows), dtype=bool)
        results = np.full(len(self.rows), np.nan)
        for _ in range(256):
            terminal = step.terminated & ~finished
            results[terminal] = np.where(step.winner[terminal] < 0, .5,
                                         step.winner[terminal] == self.sides[terminal])
            finished |= step.done
            if finished.all():
                return results
            if perf_counter() >= deadline:
                raise TimeoutError("Preview search budget elapsed")
            actions.fill(-1)
            for models, assignments, sides in (
                (self.search.own, self.roles % 2, self.sides),
                (self.search.rivals, self.roles // 2, 1 - self.sides),
            ):
                for i, model in enumerate(models):
                    rows = self.rows[(assignments == i) & step.needs_action[self.rows, sides]]
                    if not len(rows):
                        continue
                    selected_sides = sides[rows]
                    obs, legal, _ = legal_view(step, rows, selected_sides, self.search.allowed, self.search.device)
                    _, scores, _ = infer(model, obs)
                    if not torch.isfinite(scores[legal]).all():
                        raise ValueError("Nonfinite legal continuation score")
                    indices = masked(scores, legal).argmax(-1).cpu().numpy()
                    actions[rows, selected_sides] = self.search.allowed[indices]
            step = self.env.step(actions)
        raise RuntimeError("The terminal Preview simulation did not finish")


class NativePreviewReview:
    def __init__(self, source, runtime, indexed, device="cpu", backend="serial"):
        if backend not in ("serial", "batch"):
            raise ValueError("Unknown Preview rollout backend")
        self.pikapro, self.rl, _ = native(source, runtime)
        self.indexed = indexed
        self.backend = backend
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA Preview simulator is not available")
        self.space = self.pikapro.ActionSpace("gen9vgc")
        self.allowed = shared_actions(self.space)
        loaded = [load_policy(path, self.allowed, self.device) for path in MODELS]
        if any(model.action_context is not None or config.get("typing", "legacy") != "legacy"
               for model, config in loaded):
            raise ValueError("Preview rollouts require the native public-observation models")
        models = [model.eval() for model, _ in loaded]
        self.own, self.rivals, self.ranker = models[:2], models[2:4], models[4]
        self.menu = LineupMenu(self.space, self.allowed)
        self.orders = {tuple(self.space.preview_order(i)): self.space.joint_size + i
                       for i in range(self.space.preview_size)}
        self.order_by_id = {index: order for order, index in self.orders.items()}
        self.counts = Counter()
        self.selection = None

    def pack(self, species):
        roster = [self.indexed[name] for name in species]
        return self.pikapro.pack(export_team(roster), "gen9vgc")

    def _score(self, grid, orders, deadline):
        if self.backend == "batch":
            from .native_preview_batch import simulate_menu

            return simulate_menu(grid, orders, deadline)
        return np.stack([grid(order, deadline) for order in orders])

    def _score_worlds(self, grids, orders, deadline):
        values = [self._score(grid, orders, deadline) for grid in grids]
        if perf_counter() >= deadline:
            raise TimeoutError("Preview search budget elapsed")
        return np.concatenate(values, axis=1)

    @torch.inference_mode()
    def __call__(self, decision, anchor, forecast, deadline, *, cross_check=None, worlds=4):
        if worlds not in (4, 6):
            raise ValueError("Preview supports four or six forecast hypotheses")
        self.counts.clear()
        self.selection = None
        if cross_check is not None:
            cross_check.clear()
        stop = min(deadline, perf_counter() + MAX_SECONDS)
        if stop - perf_counter() < 1.:
            self.counts["native_preview_skipped"] += 1
            return anchor
        try:
            board = publish_sets(decision.observation, self.indexed)
            own, foe = [tuple(mon["species"] for mon in board[side]) for side in ("team", "opponent_team")]
            teams = [self.pack(own), self.pack(foe)]
            own_slots, foe_slots = ({name: i for i, name in enumerate(seq)} for seq in (own, foe))

            def order(action):
                return lineup_order(action, own_slots)

            actions = {}
            for action in decision.actions:
                actions.setdefault(order(action), action)
            primary, extra = opponent_worlds(forecast, worlds)
            if len(primary) < 3:
                self.counts["native_preview_skipped"] += 1
                return anchor
            seed = int(fingerprint(["native-preview-review-v1", own, foe])[:7], 16)
            entries = [[self.orders[lineup_order(reply, foe_slots)] for reply in group]
                       for group in (primary, extra) if group]
            self.counts["native_preview_primary_worlds"] = len(primary)
            self.counts["native_preview_extra_worlds"] = len(extra)

            def grids(draws, stage):
                # Keep the original world's seats, controller assignments, and random stream.
                return [RolloutGrid(self, teams, group, draws, stage, seed + stage + 2 * index)
                        for index, group in enumerate(entries)]

            screen = grids(1, 0)
            obs = torch.as_tensor(screen[0].env.reset(seed=seed).obs[0, 0], device=self.device).unsqueeze(0)
            base, _ = self.own[0](obs)
            ranker, _ = self.ranker(obs)
            nominees = self.menu(base)
            relative = ranker.gather(1, nominees)
            nominated = nominees[0, selected_index(relative - relative[:, :1]).item()].item()
            scores = base[0].cpu().numpy()[self.menu.representatives].max(-1)
            ranked = [self.order_by_id[self.allowed[self.menu.representatives[i, 0]]]
                      for i in np.argsort(-scores, kind="stable")]
            menu = select_menu(anchor, ranked, self.order_by_id[self.allowed[nominated]], actions, order)
            origin = order(anchor)
            remaining = [self.orders[key] for key in menu]
            values = self._score_worlds(screen, remaining, stop).T
            self.counts["native_preview_screened"] += 1
            self.counts["native_preview_terminals"] += int(np.isfinite(values).sum())
            paired = values - values[:, :1]
            valid = np.isfinite(paired)
            effects = np.nansum(paired, axis=0) / valid.sum(axis=0).clip(min=1)
            choice = int(effects.argmax())
            if effects[choice] < MARGIN:
                return anchor
            confirm = grids(3, 1)
            original, candidate = self._score_worlds(confirm, (remaining[0], remaining[choice]), stop)
            margins = candidate - original
            observed = np.isfinite(margins)
            self.counts["native_preview_confirmed"] += 1
            self.counts["native_preview_terminals"] += int(np.isfinite(original).sum() + np.isfinite(candidate).sum())
            if observed.mean() < .9 or np.nanmean(margins) < MARGIN:
                return anchor
            roles = np.concatenate([grid.roles for grid in confirm])
            for actor in (0, 1):
                relevant = (roles % 2 == actor) & observed
                if not relevant.any() or margins[relevant].mean() < -.125:
                    return anchor
            key = tuple(menu)[choice]
            chosen = decision.validate(menu[key])
            if cross_check is not None:
                accepted = cross_check(decision, anchor, chosen, primary + extra, stop)
                self.counts.update(cross_check.counts)
                if not accepted:
                    return anchor
            self.selection = {"screen_gain": float(effects[choice]), "confirm_gain": float(np.nanmean(margins)),
                              "matched_branches": int(observed.sum())}
            self.counts["native_preview_selected"] += 1
            self.counts["native_preview_leads_changed"] += key[:2] != origin[:2]
            return chosen
        except TimeoutError:
            self.counts["native_preview_budget"] += 1
        except (KeyError, OSError, RuntimeError, ValueError):
            self.counts["native_preview_fallback"] += 1
        return anchor
