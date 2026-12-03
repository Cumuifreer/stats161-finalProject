#!/bin/bash
# Open the Werewolf console and select the match to play.
cd "$(dirname "$0")/.." || exit 1
exec python -m agent.testing_console "$@"
