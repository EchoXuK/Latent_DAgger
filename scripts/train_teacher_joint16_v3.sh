#!/usr/bin/env bash
# GPU_ID=N MODE=smoke trainreg run -- bash scripts/train_teacher_joint16_v3.sh --confirm-registered
set -euo pipefail
export JOINT16_V2=1 JOINT16_V3=1
exec bash "$(dirname "$0")/train_teacher_joint16.sh" "$@"
