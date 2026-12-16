#!/bin/sh
# Install only the CLI. Keep existing commands, credentials and listeners intact.
set -eu

if command -v t3-share >/dev/null 2>&1; then
    printf 'Using existing t3-share at %s. No changes made.\n' "$(command -v t3-share)"
    exit 0
fi
if ! command -v uv >/dev/null 2>&1; then
    echo 'Install uv from https://docs.astral.sh/uv/getting-started/installation/ and retry.' >&2
    exit 1
fi

skill=$(CDPATH= cd -P "$(dirname "$0")/.." && pwd)
bin=$(uv tool dir --bin)
if [ -e "$bin/t3-share" ] || [ -L "$bin/t3-share" ]; then
    printf 'Existing command at %s/t3-share left unchanged.\n' "$bin"
    if [ ! -f "$bin/t3-share" ] || [ ! -x "$bin/t3-share" ]; then
        echo 'The existing path is not a working executable. Check it before retrying.' >&2
        exit 1
    fi
else
    uv tool install --python 3.13 "$skill"
    "$bin/t3-share" --help >/dev/null
fi
if ! command -v t3-share >/dev/null 2>&1; then
    printf 'Add %s to PATH in your T3 environment, then reopen the terminal.\n' "$bin"
fi
