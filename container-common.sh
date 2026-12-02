#!/usr/bin/env bash
# Fonte comum aos wrappers. Execute run.sh, evaluate.sh ou test-container.sh.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ $(id -u) == 0 ]]; then
    echo 'Execute como usuário normal (Podman rootless), sem sudo.' >&2
    exit 1
fi
command -v podman >/dev/null || { echo 'Instale com: sudo dnf install podman' >&2; exit 1; }
for f in config.json config_baseline.json; do
    [[ -f "$f" ]] || { echo "Arquivo ausente: $f" >&2; exit 1; }
done
[[ -d data ]] || { echo 'Pasta data/ ausente.' >&2; exit 1; }
mkdir -p results
podman_args=(--rm --userns=keep-id --user "$(id -u):$(id -g)" --workdir /app
    --env HOME=/tmp
    -v "$PWD/data:/app/data:ro,z"
    -v "$PWD/results:/app/results:rw,z"
    -v "$PWD/config.json:/app/config.json:ro,z"
    -v "$PWD/config_baseline.json:/app/config_baseline.json:ro,z")
# Rede padrão isolada. Modo host é opcional para LM Studio em localhost.
case "${STRUCSUM_NETWORK:-default}" in
    default) ;;
    host) podman_args+=(--network=host) ;;
    *) echo 'STRUCSUM_NETWORK deve ser default ou host.' >&2; exit 2 ;;
esac
if [[ -n ${LM_API_TOKEN:-} ]]; then
    podman_args+=(--env LM_API_TOKEN)
fi
