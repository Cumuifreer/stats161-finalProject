"""Testing-only adapters for the existing policies and starter supervisor."""
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import signal
from time import monotonic

from .game import GAME_TYPE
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


def full():
    from .release_live import FullTestingAgent

    agent = FullTestingAgent()
    event("model", label="Frozen Showdown + networks + Jev + Flash", state="starting")
    return agent


VARIANTS = {"full": "full", "frozen": "frozen", "heuristic": "heuristic", "flash": "measured_deepseek",
            "pro": "measured_deepseek"}


def main():
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--match-id")
    parser.add_argument("--env-file", type=Path, default=Path(__file__).resolve().parents[1] / ".env")
    parser.add_argument("--check", action="store_true", help="Start the local full engine without joining Testing")
    args = parser.parse_args()
    load_dotenv(args.env_file)
    if args.variant == "full":
        from .release_live import preflight

        try:
            preflight()
        except (OSError, RuntimeError, ValueError) as error:
            parser.error(str(error))
        if args.check:
            event("model", label="Frozen Showdown + networks + Jev + Flash", state="local preflight passed")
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
    from altruagent.supervisor import TESTING, run_tournament_forever

    class TestingAssignments(OfficialAgentClient):
        def assignments(self):
            return [x for x in super().assignments() if _testing(x)
                    and (args.match_id is None or x.match_id == args.match_id)]

    if hasattr(signal,"SIGBREAK"):
        signal.signal(signal.SIGBREAK,signal.default_int_handler)
    try:
        event("testing", game_type=GAME_TYPE, state="Waiting for Pokémon Testing")
        with TestingAssignments(control_url=CONTROL_URL,load_env_file=False) as provider:
            run_tournament_forever(provider,kinds={TESTING},agent_spec=f"{__package__}.console_worker:{VARIANTS[args.variant]}",
                                   shutdown_join_timeout=3.,log=lambda message: print(message,flush=True))
    except KeyboardInterrupt:
        event("testing",state="Stopped")


if __name__=="__main__":
    main()
