#!/bin/sh
set -eu

cd "$(dirname "$0")"

if ! command -v node >/dev/null || ! command -v npm >/dev/null; then
    printf '%s\n' 'Install native ARM64 Node.js 24 with npm first.' >&2
    exit 1
fi

if [ ! -x .venv/bin/python ]; then
    python3.12 -m venv .venv
fi
python=.venv/bin/python
"$python" -c '
import platform
import sys

if sys.platform != "darwin" or platform.machine() != "arm64" or sys.version_info[:2] != (3, 12):
    sys.exit("Use native ARM64 Python 3.12 on macOS for .venv.")
'
node -e '
if (process.platform !== "darwin" || process.arch !== "arm64") {
    console.error("Use native ARM64 Node.js on macOS.");
    process.exit(1);
}
'

"$python" -m pip install -e '.[live,llm,bc,console,chatgpt]' -c release-constraints.txt
asset_dir=$("$python" -c '
from dotenv import load_dotenv
from pokemon_agent.release_assets import asset_root

load_dotenv(".env")
print(asset_root())
')
"$python" -m pokemon_agent.release_assets install --directory "$asset_dir"
npm ci --no-audit --no-fund
npm ci --no-audit --no-fund --prefix "$asset_dir/fixtures/quicksilver/pokemon/sim"

if [ ! -e .env ] && [ ! -L .env ]; then
    (umask 077; cp -n .env.example .env)
fi
printf '%s\n' 'Configure the Official Agent and TypeSafe keys in .env. For ChatGPT, sign in once with .venv/bin/python -m pokemon_agent.chatgpt_oauth login, then run .venv/bin/python -m pokemon_agent.testing_console.'
