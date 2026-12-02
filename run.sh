#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/container-common.sh"
exec podman run "${podman_args[@]}" --pull=never strucsum:v1.2 "$@"
