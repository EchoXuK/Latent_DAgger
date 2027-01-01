#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-}
case "$mode" in
    sim)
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
        ;;
    real)
        shift
        exec .venv/bin/python -m deploy.controller.g1_deploy_real "$@"
        ;;
    *)
        echo "Usage: $0 {sim|real} [options]" >&2
        echo "  sim : [--transport tcp|unix|inproc] [options]" >&2
        echo "  real: [--iface enp46s0] [--dry-run] [--camera-url URL] [options]" >&2
        exit 2
        ;;
esac
