import json
from threading import Thread
from time import time
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import urlopen

import httpx
import pytest

from agent import console_worker
from agent.chatgpt_oauth import ISSUER, MODEL, PERMISSION, RESOURCE, SCOPES, TOKEN_URL, Session
from agent.console_events import EventLog
from agent.testing_console import Seat
from examples.llm.base import object_schema
from examples.llm.providers import ProviderError


def local_session(tmp_path, *, expires_at=None):
    session = Session(tmp_path / "oauth")
    session._write(session.path, {
        "access_token": "fixture-access", "refresh_token": "fixture-refresh",
        "client_id": "fixture-client", "subject": "fixture-subject", "scopes": [PERMISSION],
        "expires_at": expires_at if expires_at is not None else time() + 3600,
    })
    return session


def test_sign_in_registers_werewolf_and_validates_the_identity(tmp_path, monkeypatch):
    import jwt
    from cryptography.hazmat.primitives.asymmetric import rsa

    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    key = jwt.algorithms.RSAAlgorithm.to_jwk(private.public_key(), as_dict=True) | {"kid": "fixture"}
    issued = "oaiapp_fixture"
    query = {}

    def browser(url):
        query.update({name: values[0] for name, values in parse_qs(urlsplit(url).query).items()})
        assert query["agent_name_hint"] == "Werewolf Agent"
        assert query["client_id"] == "dynamic_agent_client" and query["code_challenge_method"] == "S256"
        assert PERMISSION in query["scope"]
        fields = urlencode(dict(code="fixture", state=query["state"], client_id=issued))

        def redirect():
            with urlopen(query["redirect_uri"] + "?" + fields, timeout=5) as response:
                assert response.status == 200

        Thread(target=redirect, daemon=True).start()
        return True

    def transport(request):
        if str(request.url) == TOKEN_URL:
            form = parse_qs(request.content.decode())
            assert form["client_id"] == [issued] and form["resource"] == [RESOURCE]
            assert form["redirect_uri"] == [query["redirect_uri"]] and form["code_verifier"]
            now = int(time())
            identity = jwt.encode(dict(sub="test-account", exp=now + 60, iat=now, iss=ISSUER, aud=issued,
                                       nonce=query["nonce"]), private, algorithm="RS256", headers={"kid": "fixture"})
            return httpx.Response(200, json=dict(access_token="issued-access", refresh_token="issued-refresh",
                                                 expires_in=3600, id_token=identity, scope=SCOPES))
        if str(request.url) == ISSUER + "/.well-known/openid-configuration":
            return httpx.Response(200, json={"jwks_uri": ISSUER + "/test/jwks"})
        assert str(request.url) == ISSUER + "/test/jwks"
        return httpx.Response(200, json={"keys": [key]})

    client_type = httpx.Client
    monkeypatch.setattr("agent.chatgpt_oauth.webbrowser.open", browser)
    monkeypatch.setattr(httpx, "Client", lambda **opts: client_type(transport=httpx.MockTransport(transport), **opts))
    session = Session(tmp_path / "oauth")
    session.login()
    assert session.require_connection()["subject"] == "test-account"
    assert session.path.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize(("operation", "answer"), [
    ("choose_action", {"action_id": "7", "reasoning_summary": "Recorded vote."}),
    ("message", {"decision": "send", "message": "What evidence do you have?", "recipient": None,
                 "chat_evidence": []}),
])
@pytest.mark.parametrize("timeout", [12, 6])
def test_chatgpt_plan_requests_are_structured_and_do_not_log_credentials(
    tmp_path, monkeypatch, operation, answer, timeout
):
    schema = object_schema({"answer": {"type": "string"}}, reasoning=False)
    session = local_session(tmp_path)
    path = tmp_path / "seat.jsonl"
    events = EventLog(path, mode="practice")
    monkeypatch.setattr(console_worker, "SEAT_LOG", events)

    def transport(request):
        assert str(request.url) == RESOURCE + "/responses"
        assert request.headers["authorization"] == "Bearer fixture-access"
        body = json.loads(request.content)
        assert body["model"] == MODEL
        assert body["store"] is False and body["stream"] is True
        assert body["reasoning"]["effort"] == "medium"
        assert body["instructions"] == "Werewolf decisions"
        assert body["input"][-1]["content"] == "Retry with the given options."
        assert body["text"]["format"]["schema"] == schema
        response = {"model": MODEL, "usage": {"input_tokens": 100, "output_tokens": 21},
                    "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(answer)}]}]}
        return httpx.Response(200, text="data: " + json.dumps({"type": "response.completed", "response": response}) + "\n\n")

    provider = console_worker.RecordedChatGPT(session=session, transport=httpx.MockTransport(transport))
    messages = [{"role": "system", "content": "Werewolf decisions"},
                {"role": "user", "content": "Choose."}, {"role": "user", "content": "Retry with the given options."}]
    assert provider.complete_structured(messages, operation, schema, timeout=timeout) == answer
    assert all(secret not in path.read_text() for secret in ("fixture-access", "fixture-refresh", "Authorization"))
    usage, exchange = map(json.loads, path.read_text().splitlines())
    assert usage["billing"] == "chatgpt_plan" and usage["input"] == 100
    assert exchange["operation"] == operation and "usd_high" not in usage
    seat = Seat("mock")
    seat.update(usage)
    assert (seat.price(), seat.tokens_in, seat.tokens_out) == ("ChatGPT plan", 100, 21)


def test_check_refreshes_rotating_tokens_and_reads_account_catalog_without_inference(tmp_path):
    session = local_session(tmp_path, expires_at=0)
    methods = []

    def transport(request):
        methods.append(request.method)
        if str(request.url) == TOKEN_URL:
            assert b"grant_type=refresh_token" in request.content
            return httpx.Response(200, json={"access_token": "new-access", "refresh_token": "new-refresh",
                                            "expires_in": 3600, "scope": PERMISSION})
        assert str(request.url) == RESOURCE + "/models"
        assert request.headers["authorization"] == "Bearer new-access"
        return httpx.Response(200, json={"models": [{"slug": MODEL, "visibility": "list"}]})

    provider = console_worker.RecordedChatGPT(session=session, transport=httpx.MockTransport(transport))
    assert provider.model_available()
    assert methods == ["POST", "GET"]
    assert session.require_connection()["refresh_token"] == "new-refresh"
    assert session.path.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize(("status", "body", "error"), [
    (429, "server message containing a fixture secret", "HTTP 429"),
    (200, 'data: {"type":"response.incomplete"}\n\n', "did not complete"),
    (200, 'data: {"type":"response.output_text.delta","delta":"{}"}\n\n', "before completion"),
])
def test_chatgpt_http_and_stream_errors_do_not_switch_providers(tmp_path, status, body, error):
    requests = []

    def transport(request):
        requests.append(str(request.url))
        return httpx.Response(status, text=body)

    provider = console_worker.RecordedChatGPT(session=local_session(tmp_path), transport=httpx.MockTransport(transport))
    with pytest.raises(ProviderError, match=error) as caught:
        provider.complete_structured([{"role": "system", "content": "Choose."}], "choose_action", {})
    assert "fixture secret" not in str(caught.value)
    assert requests == [RESOURCE + "/responses"]


def test_worker_factory_selects_chatgpt_without_a_deepseek_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv(console_worker.PROVIDER_ENV, "chatgpt")
    assert isinstance(console_worker.create_recorded_agent().provider, console_worker.RecordedChatGPT)
