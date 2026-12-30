#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="$DIR/config.json"
EXAMPLE="$DIR/config.example.json"

if [[ ! -f "$CONFIG" ]]; then
  if [[ -f "$EXAMPLE" ]]; then
    cp "$EXAMPLE" "$CONFIG"
    echo "Created $CONFIG from config.example.json — edit censor/final endpoints and models before using it." >&2
  else
    echo "Missing $CONFIG and $EXAMPLE" >&2
    exit 1
  fi
fi

exec go run ./cmd/prompt-shredder -config "$CONFIG" "$@"
