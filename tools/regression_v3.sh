#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
: "${R:?set R to a results directory}" "${PYTHON:?set PYTHON to the project interpreter}"
export PYTHONPATH=src:.
dest="$R/verified"
mkdir -p "$dest"
: > "$dest/status"
export BLINKMIMIC_LEGACY_ZERO="$PWD/../blinkmimic/box_carry_three_stage_v2/augmented_zero_stand" BLINKMIMIC_LEGACY_SCRIPTS="$PWD/../blinkmimic/scripts"
legacy_logs=${BLINKMIMIC_TEST_LOGS:-$PWD/logs}
for checkpoint in direct_body_p2_deploy_s0 alternating_p2_deploy_s0 alternating_p2_deploy_b1b2_s0; do
    if [[ ! -r "$legacy_logs/$checkpoint/last.pt" ]]; then
        export BLINKMIMIC_SKIP_PROTECTED=1
    fi
done
if [[ -r logs/direct_body_p2_deploy_s0/last.pt && -r logs/stage2a_teacher_s0_v3a/full_I003500.pt &&
      -r logs/teacher_joint16_s0/full_I008000.pt && -r logs/teacher_joint16_2h_s0/last.pt ]]; then
    export P2_REAL_CHECKPOINTS=1
fi
check_case() {
    name=$1
    shift
    status=0
    "$PYTHON" -u "$@" > "$dest/$name.log" 2>&1 || status=$?
    echo "$name $status" | tee -a "$dest/status"
}
(
    export CUDA_VISIBLE_DEVICES=""
    for f in test_joint16 test_phase1_routeb test_phase1_wm test_stage2_alignment_yaw test_stage3_approach_fixes test_stage4_loaded05_fixes test_stage6_transient_regrasp test_student_joint16 test_tri_latent test_reset; do
        check_case "$f" "tools/$f.py"
    done
    check_case test_v3 -m unittest tools.test_v3 -v
    check_case p56 -m unittest tools.test_v3_p56 -v
    check_case carry_v3 -m unittest tools.test_v3_carry -v
    check_case jacobian tools/audit_v3_equivariance.py
) &
cpu=$!
check_case deploy -m unittest deploy.tests.test_deploy_sim2sim -v
check_case cmd_gen tools/test_cmd_gen.py --device cuda:0 --full
check_case repair_stage3 tools/test_repair_stage3.py --gpu
check_case carry_camera tools/test_carry_camera.py --dedup
check_case env tools/test_env.py --motion_dir "${WALK_MOTION_DIR:-results/p34_v3/walk30}"
check_case tri_gpu tools/test_tri_latent.py --device cuda:0
wait "$cpu"
test "$(grep -c ' 0$' "$dest/status")" = 20
