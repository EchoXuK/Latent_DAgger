# Training presets (flags of `python -m blinkmimic.train`). With no flags, train.py is the SuperMimic baseline; every
# change is a flag, so all methods share simulator, MDP and evaluator.
BLINKMIMIC_UPDATE="--pi_ema 0.995 --no_sync --fused_adam --compile_more --lr 4e-4 --wm_batches 5 --wm_hidden 1024,1024,1024 --fail_reset 0.3 --contact_reward 0.25 --wm_structured --wm_mirror 0.5 --pi_opt muon --wm_opt muon --pi_ref_skip --wm_only_iters 0 --bin_fix --ref_contact_fix --ckpt_minutes 0 --cuda_graph --graph_early --pi_batch 2048 --pi_lr_mult 4 --lr_decay_ret 0.75 --lr_decay_len 300 --iterations 3500 --ckpt_every 100 --ckpt_light --lr_decay_by 1400"
declare -A PRESET=(
  # SuperMimic (paper hyperparameters, mjlab reimplementation)
  [supermimic]=""
  # InstantTrack (main configuration of InstantTrack v1.0, same code base)
  [instanttrack]="--pi_ema 0.995 --no_sync --fused_adam --fused_rot --compile_more --lr 4e-4 --wm_batches 5 --wm_hidden 1024,1024,1024 --fail_reset 0.3 --contact_reward 0.25"
  # this release: InstantTrack + structured world model, mirror augmentation, Muon on policy and world model,
  # reference-action skip, evaluation-guided reset allocation (--eprobe_*), policy batch 2048 with a 4x policy learning
  # rate decayed to 1x over 300 iterations (once the training return reaches 0.75, at iteration 1400 at the latest),
  # CUDA graphs for the updates, the collection step and the probe sweep; 3500 iterations, a policy checkpoint every 100
  [main]="$BLINKMIMIC_UPDATE --fused_rot --collect_graph --reset_masked --eprobe_share 0.15 --eprobe_graph --eprobe_async 20 --eprobe_start 1000 --eprobe_every 125 --eprobe_decay 0.7"
  # Per-world box geometry is set by eager resets. Evaluation runs separately from collection.
  [box_carry]="$BLINKMIMIC_UPDATE --fused_rot"
  [direct_body]="${BLINKMIMIC_UPDATE/--pi_ref_skip/} --fused_rot --policy_mode tri_latent --tri_variant direct_body --num_envs 3027 --buffer_steps 320 --actor_updates 1 --critic_cadence actor --wrist_sampling importance --warmup_steps 64 --wm_window 8 --wm_batch 2048 --hist 10 --horizon 32 --depth_chunk 512 --log_every 100 --iterations 25176 --ckpt_every 100000 --ckpt_minutes 5 --rolling_full --full_at_updates 8582 18828 25176"
  [tri_latent]="--num_envs 1024 --buffer_steps 1000 --hist 10 --pi_batch 1024 --wm_hidden 1024,1024,1024 --wm_structured --bin_fix --fail_reset 0.3 --contact_reward 0.25 --ref_contact_fix --no_sync --fused_adam --fused_rot --compile_more --cuda_graph --graph_early --iterations 8000 --ckpt_every 2000 --ckpt_minutes 10"
)
unset BLINKMIMIC_UPDATE
