#!/bin/bash
# Run on the PC (WSL). Copies a packed campaign from a board into results.
# Usage: scripts/fetch_from_board.sh <ssh host> <board name k1|k3> <file printed by './ozbench <board> pack'>
set -euo pipefail
H="${1:?ssh host}"; B="${2:?board k1|k3}"; F="${3:?packed file name}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
D="$ROOT/results/$B"
mkdir -p "$D"
scp "$H:$F" "$D/"
tar xzf "$D/$(basename "$F")" -C "$D"
sha256sum "$D/$(basename "$F")"
echo "unpacked in $D"
