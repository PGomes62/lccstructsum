#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
case "${1:-inference}" in
    inference) exec podman build --target inference -t strucsum:v1.2 . ;;
    eval|evaluation) exec podman build --target evaluation -t strucsum-eval:v1.2 . ;;
    all)
        podman build --target inference -t strucsum:v1.2 .
        exec podman build --target evaluation -t strucsum-eval:v1.2 . ;;
    *) echo 'Uso: ./build.sh [inference|eval|all]' >&2; exit 2 ;;
esac
