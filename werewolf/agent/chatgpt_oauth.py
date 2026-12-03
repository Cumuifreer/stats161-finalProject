"""Local Sign in with ChatGPT session for the Werewolf Agent."""

import argparse
from base64 import urlsafe_b64encode
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
from secrets import compare_digest, token_urlsafe
from tempfile import NamedTemporaryFile
from time import monotonic, time
from urllib.parse import parse_qs, urlencode, urlsplit
from uuid import uuid4
import webbrowser

MODEL = "gpt-6.2-sol"
ISSUER = "https://auth.openai.com"
TOKEN_URL = ISSUER + "/api/accounts/oauth/token"
RESOURCE = "https://api.openai.com/v1"
PERMISSION = "chatgpt.tokens.use.direct"
SCOPES = "openid profile email offline_access resource.invoke " + PERMISSION
LOGIN = "python -m agent.chatgpt_oauth login"


class Session:
    def __init__(self, directory=None):
        self.directory = directory if directory is not None else Path.home() / ".config/werewolf-agent"
        self.path = self.directory / "chatgpt.json"

    def _read(self, path):
        try:
            with path.open(encoding="utf-8") as stream:
                record = json.load(stream)
                if not isinstance(record, dict):
                    raise ValueError("Invalid ChatGPT authorization record")
                return record
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            raise ValueError(f"ChatGPT authorization is unreadable. Run {LOGIN}") from None

    def _write(self, path, content):
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.directory, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(content, stream)
                stream.close()
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)

    def _lock(self, timeout):
        try:
            from filelock import FileLock
        except ImportError:
            raise ValueError("Install the chatgpt optional dependencies with pip install -e '.[chatgpt]'") from None
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        return FileLock(self.directory / "chatgpt.lock", timeout=timeout)

    def require_connection(self):
        record = self._read(self.path)
        scopes = record.get("scopes")
        if (not isinstance(scopes, list) or PERMISSION not in scopes
                or not all(isinstance(record.get(k), str) and record[k]
                           for k in ("access_token", "refresh_token", "client_id", "subject"))
                or type(record.get("expires_at")) not in (float, int)):
            raise ValueError(f"Authorize ChatGPT plan usage first. Run {LOGIN}")
        return record

    @staticmethod
    def _exchange(client, timeout, **grant):
        response = client.post(TOKEN_URL, data={"resource": RESOURCE, **grant}, timeout=timeout)
        if response.status_code != 200:
            raise ValueError(f"ChatGPT authorization failed (HTTP {response.status_code}). Run {LOGIN}")
        result = response.json()
        if not all(result.get(field) for field in ("access_token", "refresh_token", "expires_in")):
            raise ValueError("ChatGPT returned incomplete authorization")
        return result

    @staticmethod
    def _credentials(result, previous):
        scopes = result.get("scope", " ".join(previous.get("scopes", ()))).split()
        return previous | dict(access_token=result["access_token"], refresh_token=result["refresh_token"],
                               id_token=result.get("id_token") or previous.get("id_token"),
                               expires_at=time() + int(result["expires_in"]), scopes=scopes)

    def access_token(self, client, timeout):
        deadline = monotonic() + timeout
        record = self.require_connection()
        if record["expires_at"] <= time() + 30:
            # Benchmark workers share the account's rotating refresh token.
            with self._lock(timeout):
                record = self.require_connection()
                if record["expires_at"] <= time() + 30:
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise TimeoutError("ChatGPT authorization timed out")
                    result = self._exchange(client, remaining, grant_type="refresh_token",
                                            client_id=record["client_id"], refresh_token=record["refresh_token"])
                    record = self._credentials(result, record)
                    self._write(self.path, record)
        if PERMISSION not in record["scopes"]:
            raise ValueError(f"ChatGPT plan authorization is missing. Run {LOGIN}")
        return record["access_token"]

    def login(self):
        try:
            import httpx
            import jwt
        except ImportError:
            raise ValueError("Install the chatgpt optional dependencies with pip install -e '.[chatgpt]'") from None
        with self._lock(3.):
            host_path = self.directory / "host.json"
            host = self._read(host_path).get("id")
            if not host:
                host = uuid4().urn
                self._write(host_path, {"id": host})
            previous = self._read(self.path)

        state, nonce, verifier = token_urlsafe(32), token_urlsafe(32), token_urlsafe(64)
        callback = {}

        class Callback(BaseHTTPRequestHandler):
            def do_GET(self):
                request = urlsplit(self.path)
                fields = parse_qs(request.query)
                received_state = fields.get("state", [""])[0].encode()
                if request.path != "/auth/callback" or not compare_digest(received_state, state.encode()):
                    self.send_error(400, "Invalid authorization callback")
                    return
                callback.update({field: values[0] for field, values in fields.items()})
                success = "code" in callback and "error" not in callback
                self.send_response(200 if success else 400)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(b"Authorization received. Return to the terminal." if success else b"Authorization declined.")

            def log_message(self, *_):
                pass  # The callback contains a one-time authorization code.

        with HTTPServer(("127.0.0.1", 0), Callback) as server:
            server.timeout = 1.
            redirect = f"http://127.0.0.1:{server.server_port}/auth/callback"
            client_id = previous.get("client_id")
            query = dict(client_id=client_id or "dynamic_agent_client", response_type="code", redirect_uri=redirect,
                         ext_agent_host_id=host, scope=SCOPES, resource=RESOURCE, state=state, nonce=nonce,
                         code_challenge_method="S256",
                         code_challenge=urlsafe_b64encode(sha256(verifier.encode()).digest()).decode().rstrip("="))
            if not client_id:
                query["agent_name_hint"] = "Werewolf Agent"
            elif previous.get("id_token"):
                query["id_token_hint"] = previous["id_token"]
            if client_id and PERMISSION not in previous.get("scopes", ()):
                query["prompt"] = "consent"
            if not webbrowser.open(ISSUER + "/api/accounts/authorize?" + urlencode(query)):
                raise ValueError("Could not open a browser for ChatGPT authorization")
            print("Approve ChatGPT plan usage in your browser.", flush=True)
            deadline = monotonic() + 180.
            while not callback and monotonic() < deadline:
                server.handle_request()
        if not callback.get("code") or callback.get("error"):
            raise ValueError("ChatGPT authorization was declined or timed out")
        issued = callback.get("client_id") or client_id
        if not issued or issued == "dynamic_agent_client" or (client_id and issued != client_id):
            raise ValueError("ChatGPT authorization returned an unexpected client ID")
        with httpx.Client(follow_redirects=False, trust_env=False) as client:
            result = self._exchange(client, 10., grant_type="authorization_code", client_id=issued,
                                    code=callback["code"], code_verifier=verifier, redirect_uri=redirect)
            config = client.get(ISSUER + "/.well-known/openid-configuration", timeout=10.)
            config.raise_for_status()
            jwks = config.json()["jwks_uri"]
            if not jwks.startswith(ISSUER + "/"):
                raise ValueError("Unexpected ChatGPT token signing key endpoint")
            keys = client.get(jwks, timeout=10.)
            keys.raise_for_status()
            identity = result["id_token"]
            try:
                kid = jwt.get_unverified_header(identity)["kid"]
                key = next((key for key in jwt.PyJWKSet.from_dict(keys.json()).keys if key.key_id == kid), None)
                if key is None:
                    raise ValueError("Missing ChatGPT token signing key")
                claims = jwt.decode(identity, key.key, algorithms=["RS256"], audience=issued, issuer=ISSUER,
                                    options={"require": ["sub", "exp", "iat", "nonce"]})
            except (jwt.PyJWTError, KeyError):
                raise ValueError("ChatGPT returned an invalid identity token") from None
        if claims["nonce"] != nonce or (client_id and claims["sub"] != previous["subject"]):
            raise ValueError("ChatGPT identity does not match this authorization")
        record = self._credentials(result, dict(client_id=issued, subject=claims["sub"]))
        with self._lock(3.):
            self._write(self.path, record)
        self.require_connection()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("login", "status"))
    args = parser.parse_args()
    try:
        import httpx
    except ImportError:
        parser.exit(1, "Install the chatgpt optional dependencies with pip install -e '.[chatgpt]'\n")
    session = Session()
    try:
        if args.command == "login":
            session.login()
        else:
            session.require_connection()
    except (OSError, ValueError, httpx.HTTPError, KeyError) as error:
        parser.exit(1, f"{error if isinstance(error, ValueError) else 'ChatGPT authorization failed'}\n")
    print("ChatGPT plan usage authorized for Werewolf Agent.")


if __name__ == "__main__":
    main()
