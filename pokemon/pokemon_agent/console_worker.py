"""Run Pokémon Testing or Tournament assignments through the official Starter."""
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import signal
from time import monotonic

from .game import GAME_TYPE
from .chatgpt_oauth import MODEL as GPT
from .live import LiveAgent, create_agent, create_llm_agent
from .testing_live import CONTROL_URL, TestingAgent, WEIGHT_SHA256, _testing


def event(kind, **fields):
    print(json.dumps({"console": kind, **fields}, ensure_ascii=True), flush=True)


def record_api(model, started, response=None, error=None):
    if not (filename := os.getenv("POKEMON_CONSOLE_USAGE_FILE")):
        return
    row = {"model_requested": model, "utc": datetime.now(timezone.utc).isoformat(),
           "seconds": round(monotonic()-started,4), "outcome": error or "response"}
    if response is not None:
        row["model"] = response.model
        if (usage := response.usage) is not None:
            hit = getattr(usage,"prompt_cache_hit_tokens",None)
            if hit is None:
                hit = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", None) or 0
            row.update(input_hit=hit, input_miss=usage.prompt_tokens-hit, output=usage.completion_tokens)
    try:
        with Path(filename).open("a",encoding="utf8") as out:
            out.write(json.dumps(row,separators=(",",":"))+"\n")
    except OSError:
        event("warning", message="API usage log is unavailable")


class TestingOnly(LiveAgent):
    def choose_action(self,state,context):
        if getattr(context,"tournament_id",None):
            raise ValueError("This entry supports Testing assignments only")
        return super().choose_action(state,context)


def frozen():
    agent = TestingAgent()
    event("model", label="Frozen expanded Draft weights", hash=WEIGHT_SHA256[:12], state="loaded")
    return agent


def heuristic():
    agent = TestingOnly(create_agent().policy)
    event("model", label="Heuristic", state="ready")
    return agent


def measured_deepseek():
    policy = create_llm_agent().policy
    completions = policy.client.chat.completions
    call = completions.create

    def measured(*a,**options):
        started = monotonic()
        try:
            response = call(*a,**options)
        except Exception as error:
            record_api(policy.model,started,error=type(error).__name__)
            raise
        record_api(policy.model,started,response=response)
        return response

    completions.create = measured
    event("model",label=policy.model,state="client loaded")
    return TestingOnly(policy)


def full(*, battle_model=None):
    from .release_live import FullTestingAgent

    agent = FullTestingAgent(battle_model=battle_model) if battle_model else FullTestingAgent()
    label = f"Champion search + {GPT} (ChatGPT OAuth)" if battle_model == GPT else "Full champion release"
    event("model", label=label, state="starting")
    return agent


def gpt():
    return full(battle_model=GPT)


def tournament(*, battle_model=None):
    from .tournament_live import FullTournamentAgent

    agent = FullTournamentAgent(battle_model=battle_model) if battle_model else FullTournamentAgent()
    label = f"Champion search + {GPT} (ChatGPT OAuth)" if battle_model == GPT else "Full champion release"
    event("model", label=label, state="starting Tournament worker")
    return agent


def tournament_gpt():
    return tournament(battle_model=GPT)


def _assignment_matches(assignment, *, formal, match_id):
    if formal:
        # Older assignments may omit context, but the official tournament
        # ID must be available for the worker's context and recovery key.
        return (assignment.game_type == GAME_TYPE and assignment.context in ("tournament", None)
                and bool(assignment.match_id and assignment.seat_id and assignment.tournament_id))
    return _testing(assignment) and (match_id is None or assignment.match_id == match_id)


VARIANTS = {"full": "full", "frozen": "frozen", "heuristic": "heuristic", "flash": "measured_deepseek",
            "pro": "measured_deepseek", "gpt": "gpt"}


def main(argv=None):
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--variant", choices=VARIANTS, help="Run the selected Testing agent")
    mode.add_argument("--tournament", action="store_true", help="Play assigned Pokémon Tournament games with the full release")
    parser.add_argument("--chatgpt", action="store_true", help="Use ChatGPT OAuth for Tournament Battle advice")
    parser.add_argument("--match-id", help="Limit Testing to one match")
    parser.add_argument("--env-file", type=Path, default=Path(__file__).resolve().parents[1] / ".env")
    parser.add_argument("--check", action="store_true", help="Check the local full engine without contacting the platform")
    args = parser.parse_args(argv)
    if args.tournament and args.match_id is not None:
        parser.error("--match-id is only for Testing")
    if args.chatgpt and not args.tournament:
        parser.error("Use --chatgpt with --tournament, or --variant gpt for Testing")
    chatgpt = args.chatgpt or args.variant == "gpt"
    load_dotenv(args.env_file)
    if args.tournament and not os.getenv("ALTRUAGENT_OFFICIAL_AGENT_KEY", "").strip():
        parser.error("Configure ALTRUAGENT_OFFICIAL_AGENT_KEY")
    if args.tournament or args.variant in ("full", "gpt"):
        from .release_live import preflight

        try:
            if chatgpt:
                preflight(battle_model=GPT)
            else:
                preflight()
        except (OSError, RuntimeError, ValueError) as error:
            parser.error(str(error))
        if args.check:
            label = f"{GPT} (ChatGPT OAuth)" if chatgpt else "Full champion release"
            event("model", label=label, state="local preflight passed")
            return
    elif args.check:
        parser.error("--check is available for the full release")
    if not os.getenv("ALTRUAGENT_OFFICIAL_AGENT_KEY"):
        parser.error("Configure ALTRUAGENT_OFFICIAL_AGENT_KEY")
    if args.variant in ("flash","pro"):
        if not os.getenv("DEEPSEEK_API_KEY"):
            parser.error("Configure DEEPSEEK_API_KEY")
        os.environ["POKEMON_LLM_PROVIDER"] = "deepseek"
        os.environ["POKEMON_LLM_MODEL"] = "deepseek-flash" if args.variant == "flash" else "deepseek-v4-pro"

    from altruagent.official import OfficialAgentClient
    from altruagent.supervisor import TESTING, TOURNAMENT, run_tournament_forever

    class PokemonAssignments(OfficialAgentClient):
        def assignments(self):
            return [assignment for assignment in super().assignments()
                    if _assignment_matches(assignment, formal=args.tournament, match_id=args.match_id)]

    kind = TOURNAMENT if args.tournament else TESTING
    if args.tournament:
        factory = "tournament_gpt" if chatgpt else "tournament"
        # The Starter's seat subprocess reads its control URL from the environment.
        os.environ["ALTRUAGENT_CONTROL_URL"] = CONTROL_URL
    else:
        factory = VARIANTS[args.variant]

    if hasattr(signal,"SIGBREAK"):
        signal.signal(signal.SIGBREAK,signal.default_int_handler)
    try:
        event(kind, game_type=GAME_TYPE, state=f"Waiting for Pokémon {kind.capitalize()}")
        with PokemonAssignments(control_url=CONTROL_URL,load_env_file=False) as provider:
            run_tournament_forever(provider,kinds={kind},agent_spec=f"{__package__}.console_worker:{factory}",
                                   shutdown_join_timeout=3.,log=lambda message: print(message,flush=True))
    except KeyboardInterrupt:
        event(kind,state="Stopped")


if __name__=="__main__":
    main()
