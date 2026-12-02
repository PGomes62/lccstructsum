#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/container-common.sh"
mkdir -p .cache/strucsum
# Cache dos checkpoints de avaliação persiste entre containers.
# Argumentos adicionais sobrescrevem o run-dir padrão do wrapper.
exec podman run "${podman_args[@]}" --pull=never \
    -v "$PWD/.cache/strucsum:/cache:rw,z" \
    strucsum-eval:v1.2 --run-dir results/extensao_local "$@"
