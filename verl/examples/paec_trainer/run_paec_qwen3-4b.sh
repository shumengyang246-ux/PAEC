#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
: "${TRAIN_DATA:?Set TRAIN_DATA to the processed DAPO-Math-17K training parquet}"
: "${VAL_DATA:?Set VAL_DATA to the processed held-out validation parquet}"
TRAIN_DATA=$(realpath -- "$TRAIN_DATA")
VAL_DATA=$(realpath -- "$VAL_DATA")
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3-4B}
SEED=${SEED:-42}
N_GPUS_PER_NODE=${N_GPUS_PER_NODE:-4}
TRAINER_LOGGER=${TRAINER_LOGGER:-"['console']"}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-run_paec_qwen3-4b_seed${SEED}}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
export PYTHONFAULTHANDLER=1
export PYTHONNOUSERSITE=1
export VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL:-WARN}
# Authenticate W&B separately if enabling it; never put API keys here.
cd "$ROOT/verl"

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    algorithm.norm_adv_by_std_in_grpo=True \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.2 \
    \
    data.train_files="${TRAIN_DATA}" \
    data.val_files="${VAL_DATA}" \
    data.train_batch_size=96 \
    actor_rollout_ref.rollout.n=8 \
    data.max_prompt_length=1024 \
    data.max_response_length=3072 \
    data.filter_overlong_prompts=True \
    data.truncation="left" \
    data.return_raw_chat=False \
    data.validation_shuffle=False \
    \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=5 \
    actor_rollout_ref.actor.optim.weight_decay=0.1 \
    actor_rollout_ref.actor.ppo_mini_batch_size=24 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=4096 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=4096 \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=4096 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=8e-4 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    \
    +actor_rollout_ref.actor.use_peak_prob_p_mask=True \
    +actor_rollout_ref.actor.peak_prob_p=0.85 \
    +actor_rollout_ref.actor.peak_prob_topk=10000 \
    +actor_rollout_ref.actor.use_position_sensitive_soft_mask=True \
    +actor_rollout_ref.actor.soft_mask_quantile=0.8 \
    +actor_rollout_ref.actor.soft_mask_sharpness=15.0 \
    +actor_rollout_ref.actor.soft_mask_beta=0.3 \
    \
    +actor_rollout_ref.actor.use_paec=True \
    +actor_rollout_ref.actor.paec_beta=0.004 \
    +actor_rollout_ref.actor.paec_alpha=0.0008 \
    +actor_rollout_ref.actor.paec_h0_init_steps=4 \
    \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.multi_turn.enable=False \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=4096 \
    actor_rollout_ref.rollout.max_model_len=9216 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.top_k=-1 \
    \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.7 \
    actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=32 \
    \
    reward_model.reward_manager=naive \
    custom_reward_function.path="${ROOT}/verl/verl/trainer/ppo/my_train_reward.py" \
    custom_reward_function.name=compute_score \
    trainer.logger="${TRAINER_LOGGER}" \
    trainer.project_name='grpo_paec_qwen3-4b' \
    trainer.n_gpus_per_node="${N_GPUS_PER_NODE}" \
    trainer.nnodes=1 \
    trainer.val_before_train=True \
    trainer.save_freq=10 \
    trainer.test_freq=10 \
    trainer.eval_compatible_validation.enabled=True \
    trainer.eval_compatible_validation.eval_script_path="${ROOT}/eval/eval.py" \
    trainer.eval_compatible_validation.dataset_path="${VAL_DATA}" \
    trainer.eval_compatible_validation.max_samples=30 \
    trainer.eval_compatible_validation.n=32 \
    trainer.eval_compatible_validation.temperature=0.6 \
    trainer.eval_compatible_validation.top_p=0.7 \
    trainer.eval_compatible_validation.top_k=-1 \
    trainer.eval_compatible_validation.max_tokens=8192 \
    trainer.eval_compatible_validation.benchmark_name=aime23 \
    trainer.eval_compatible_validation.seed="${SEED}" \
    trainer.total_training_steps=500 \
    data.seed="${SEED}" \
    actor_rollout_ref.actor.fsdp_config.seed="${SEED}" \
    actor_rollout_ref.actor.data_loader_seed="${SEED}" \
    +actor_rollout_ref.rollout.seed="${SEED}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.resume_mode=disable \
    trainer.default_local_dir="${ROOT}/checkpoints/${EXPERIMENT_NAME}" \
    "$@"
