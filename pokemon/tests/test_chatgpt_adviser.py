import asyncio
import json
from threading import Thread
from time import time
from types import SimpleNamespace
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import urlopen

import pytest

httpx = pytest.importorskip("httpx")
pytest.importorskip("filelock")

from pokemon_agent.chatgpt_adviser import ChatGPTAdviser, ENDPOINT
from pokemon_agent.chatgpt_oauth import ISSUER, MODEL, PERMISSION, RESOURCE, SCOPES, TOKEN_URL, Session
from pokemon_agent.game import BATTLE, Decision
from pokemon_agent.research_ai85.providers import select_deepseek


def test_login_registers_loopback_and_refreshes_rotating_credentials(tmp_path, monkeypatch):
    jwt = pytest.importorskip("jwt")
    rsa = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.rsa")
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    key = jwt.algorithms.RSAAlgorithm.to_jwk(private.public_key(), as_dict=True) | {"kid": "fixture"}
    issued = "oaiapp_fixture"
    query = {}
    posts = []

    def browser(url):
        assert url.startswith(ISSUER + "/api/accounts/authorize?")
        query.update({key: values[0] for key, values in parse_qs(urlsplit(url).query).items()})
        assert query["client_id"] == "dynamic_agent_client"
        assert query["code_challenge_method"] == "S256" and PERMISSION in query["scope"]
        fields = urlencode(dict(code="fixture", state=query["state"], client_id=issued))

        def redirect():
            with urlopen(query["redirect_uri"] + "?" + fields, timeout=5.) as response:
                assert response.status == 200

        Thread(target=redirect, daemon=True).start()
        return True

    def transport(request):
        if str(request.url) == TOKEN_URL:
            form = parse_qs(request.content.decode())
            posts.append(form)
            assert form["client_id"] == [issued] and form["resource"] == [RESOURCE]
            if form["grant_type"] == ["authorization_code"]:
                assert form["redirect_uri"] == [query["redirect_uri"]] and form["code_verifier"]
                now = int(time())
                identity = jwt.encode(dict(sub="test-account", exp=now + 60, iat=now, iss=ISSUER, aud=issued,
                                           nonce=query["nonce"]), private, algorithm="RS256", headers={"kid": "fixture"})
                result = dict(access_token="initial", refresh_token="refresh-one", expires_in=1,
                              id_token=identity, scope=SCOPES)
            else:
                assert form["refresh_token"] == ["refresh-one"]
                result = dict(access_token="renewed", refresh_token="refresh-two", expires_in=3600)
            return httpx.Response(200, json=result)
        if str(request.url) == ISSUER + "/.well-known/openid-configuration":
            return httpx.Response(200, json={"jwks_uri": ISSUER + "/test/jwks"})
        assert str(request.url) == ISSUER + "/test/jwks"
        return httpx.Response(200, json={"keys": [key]})

    session = Session(tmp_path / "oauth")
    client_type = httpx.Client
    monkeypatch.setattr("pokemon_agent.chatgpt_oauth.webbrowser.open", browser)
    monkeypatch.setattr(httpx, "Client", lambda **options: client_type(transport=httpx.MockTransport(transport), **options))
    session.login()
    assert session.path.stat().st_mode & 0o077 == 0
    assert session.require_connection()["subject"] == "test-account"
    with httpx.Client() as client:
        assert session.access_token(client, 2.) == "renewed"
        assert session.access_token(client, 2.) == "renewed"
    assert session.require_connection()["refresh_token"] == "refresh-two"
    assert len(posts) == 2


@pytest.mark.parametrize("status", [200, 429, "timeout"])
@pytest.mark.parametrize("effort", ["low", "medium"])
def test_subscription_adviser_streams_and_records_failures(status, effort):
    async def responses(request):
        assert str(request.url) == ENDPOINT
        assert request.headers["Authorization"] == "Bearer oauth-fixture"
        body = json.loads(request.content)
        assert body["model"] == MODEL and body["stream"] and body["store"] is False
        assert body["reasoning"] == {"effort": effort}
        assert "max_output_tokens" not in body and "temperature" not in body
        assert body["input"][0]["role"] == "user" and "Choose" in body["instructions"]
        if status == "timeout":
            await asyncio.sleep(5.)
        if status == 429:
            return httpx.Response(status)
        result = dict(model=MODEL, output=[{"type": "message", "content": [
            {"type": "output_text", "text": '{"id":"1","plan":"Protect"}'}]}],
            usage={"input_tokens": 30, "output_tokens": 10, "input_tokens_details": {"cached_tokens": 4}})
        return httpx.Response(200, text="data: " + json.dumps({"type": "response.completed", "response": result}) + "\n\n")

    session = SimpleNamespace(access_token=lambda client, timeout: "oauth-fixture")
    service = ChatGPTAdviser(2, effort=effort, session=session, transport=httpx.MockTransport(responses))
    try:
        answer = select_deepseek(service, BATTLE, {"actions": ["0", "1"]}, "Choose one", .6)
        [record] = service.records
        assert record["effort"] == effort and record["timeout_s"] == .6
        assert record["billing"] == "chatgpt_plan" and "peak_usd" not in record
        if status == 200:
            assert answer["id"] == "1" and record["input_hit"] == 4 and record["input_miss"] == 26
        else:
            assert answer == {}
            assert record["outcome"] == ("TimeoutError" if status == "timeout" else "HTTP 429")
            assert service.available == (status == "timeout")
    finally:
        service.close()


@pytest.mark.parametrize("choice, result", [("1", "changed"), ("99", "unusable response")])
def test_runtime_installs_gpt_under_the_existing_legal_review(monkeypatch, choice, result):
    from collections import Counter
    from contextlib import ExitStack

    from pokemon_agent import release_runtime
    from pokemon_agent.research_ai85 import study
    from pokemon_agent.research_ai85.providers import JEV

    actions = ({"slot_0": {"type": "pass"}}, {"slot_1": {"type": "pass"}})

    class Planner:
        counts = Counter()
        decision_path = {}

        def _plan(self, *args):
            return actions[0]

        def _score(self, *args):
            return None

    def request(service, body, phase, timeout):
        service.records.append({"model_requested": service.model, "outcome": "response"})
        return {"choices": [{"message": {"content": json.dumps({"id": choice, "plan": "Test"})}}]}

    planner = Planner()
    candidate = SimpleNamespace(battle=planner, preview=SimpleNamespace(lead_prior=None))
    score = {"mean_relative_to_default": 0., "worst_relative_to_default": 0.}
    monkeypatch.setattr(release_runtime, "make_candidate", lambda stack, assets: (candidate, {}))
    monkeypatch.setattr(study.matches, "advice_menu", lambda *args: (actions, (score, score)))
    monkeypatch.setattr(ChatGPTAdviser, "request", request)
    decision = Decision(BATTLE, {"active": ["left", "right"], "turn": 1}, actions)
    with ExitStack() as stack:
        runtime = release_runtime.Runtime(stack, None)
        runtime.restore({}, {JEV: 0, MODEL: 1}, battle_model=MODEL)
        assert runtime.services[MODEL].effort == "medium"
        selected = planner._plan(decision, "p1", {}, actions, None)
        assert list(runtime.services) == [MODEL]
        assert selected == actions[result == "changed"]
        assert planner.decision_path["search_action"] == actions[0]
        assert planner.decision_path["review"] == result
