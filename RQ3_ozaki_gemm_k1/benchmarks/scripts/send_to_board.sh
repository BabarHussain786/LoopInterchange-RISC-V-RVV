#!/bin/bash
# Run on the PC (WSL). Packs src, kernels, benchmarks and third_party and copies them
# to a board. Usage: scripts/send_to_board.sh <ssh host, e.g. k3>
set -euo pipefail
H="${1:?ssh host (for example k3)}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
T=/tmp/ozbench_app.tgz
tar czf "$T" -C "$ROOT" --exclude=_to_delete --exclude=build --exclude='*.pdf' --exclude='*.docx' \
    src kernels benchmarks third_party
sha256sum "$T"
scp "$T" "$H:~/ozbench_app.tgz"
echo "copied. On the board run:"
echo "  mkdir -p ~/ozbench_app && tar xzf ~/ozbench_app.tgz -C ~/ozbench_app && cd ~/ozbench_app/benchmarks"
