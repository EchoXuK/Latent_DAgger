#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} != sim ]]; then
    echo "Usage: $0 sim [--transport tcp|unix|inproc] [options]" >&2
    exit 2
fi
shift
module=deploy.controller.g1_deploy_onnx
args=()
for arg in "$@"; do
    case "$arg" in
        --inproc) module=deploy.run_sim2sim; continue ;;
        inproc|--transport=inproc) module=deploy.run_sim2sim ;;
    esac
    args+=("$arg")
done
exec .venv/bin/python -m "$module" "${args[@]}"
