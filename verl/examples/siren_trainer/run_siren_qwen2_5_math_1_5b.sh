#!/usr/bin/env bash
set -euo pipefail

WORK_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
VERL_ROOT=${VERL_ROOT:-${WORK_ROOT}/verl}
PYTHON_BIN=${PYTHON_BIN:-python3}
MODEL_PATH=${MODEL_PATH:-${WORK_ROOT}/models/Qwen2.5-Math-1.5B}
TRAIN_DATA=${TRAIN_DATA:-${WORK_ROOT}/data/DAPO-Math-17k-Processed/en/DAPO-math-17k-en-pro.parquet}
VAL_DATA=${VAL_DATA:-${WORK_ROOT}/data/benchmark/AIME23/val.parquet}
SEED=${SEED:-42}

ENTROPY_COEFF=${ENTROPY_COEFF:-0.005}
ENTROPY_TOPP=${ENTROPY_TOPP:-0.8}
ENTROPY_TOPK=${ENTROPY_TOPK:-10000}
ENTROPY_QUANTILE=${ENTROPY_QUANTILE:-0.8}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-siren_qwen2_5_math_1_5b_seed${SEED}}
TRAINER_LOGGER=${TRAINER_LOGGER:-"['console']"}

if [[ ! -f "${TRAIN_DATA}" ]]; then
    echo "Missing PAEC training dataset: ${TRAIN_DATA}" >&2
    exit 2
fi
if [[ ! -f "${VAL_DATA}" ]]; then
    echo "Missing AIME23 validation dataset: ${VAL_DATA}" >&2
    exit 2
fi
if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
    echo "Missing model: ${MODEL_PATH}" >&2
    exit 2
fi

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
export PYTHONFAULTHANDLER=1
export PYTHONNOUSERSITE=1
export PYTHONHASHSEED=${PYTHONHASHSEED:-${SEED}}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL:-WARN}
export HYDRA_FULL_ERROR=${HYDRA_FULL_ERROR:-1}

cd "${VERL_ROOT}"

"${PYTHON_BIN}" -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    algorithm.norm_adv_by_std_in_grpo=True \
    data.train_files="${TRAIN_DATA}" \
    data.val_files="${VAL_DATA}" \
    data.train_batch_size=96 \
    data.max_prompt_length=512 \
    data.max_response_length=3072 \
    data.filter_overlong_prompts=True \
    data.truncation=left \
    data.return_raw_chat=True \
    data.validation_shuffle=False \
    data.seed="${SEED}" \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=5 \
    actor_rollout_ref.actor.optim.weight_decay=0.1 \
    actor_rollout_ref.actor.clip_ratio=0.2 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.2 \
    actor_rollout_ref.actor.ppo_mini_batch_size=24 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=4096 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.fsdp_config.seed="${SEED}" \
    +actor_rollout_ref.actor.use_peak_prob_p_mask=True \
    +actor_rollout_ref.actor.peak_prob_p="${ENTROPY_TOPP}" \
    +actor_rollout_ref.actor.peak_prob_topk="${ENTROPY_TOPK}" \
    +actor_rollout_ref.actor.use_position_sensitive_soft_mask=False \
    +actor_rollout_ref.actor.use_paec=False \
    +actor_rollout_ref.actor.use_siren=True \
    +actor_rollout_ref.actor.siren_entropy_coeff="${ENTROPY_COEFF}" \
    +actor_rollout_ref.actor.siren_mask_quantile="${ENTROPY_QUANTILE}" \
    actor_rollout_ref.actor.data_loader_seed="${SEED}" \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=4096 \
    actor_rollout_ref.rollout.name=vllm \
    +actor_rollout_ref.rollout.seed="${SEED}" \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=4096 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=4096 \
    actor_rollout_ref.rollout.multi_turn.enable=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.7 \
    actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=32 \
    reward_model.reward_manager=naive \
    custom_reward_function.path="${VERL_ROOT}/verl/trainer/ppo/my_train_reward.py" \
    custom_reward_function.name=compute_score \
    trainer.logger="${TRAINER_LOGGER}" \
    trainer.project_name=siren \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.n_gpus_per_node="${N_GPUS_PER_NODE:-4}" \
    trainer.nnodes=1 \
    trainer.val_before_train=False \
    trainer.resume_mode=disable \
    trainer.save_freq=10 \
    trainer.test_freq=10 \
    trainer.eval_compatible_validation.enabled=True \
    trainer.eval_compatible_validation.eval_script_path="${WORK_ROOT}/eval/eval.py" \
    trainer.eval_compatible_validation.dataset_path="${VAL_DATA}" \
    trainer.eval_compatible_validation.benchmark_name=aime23 \
    trainer.eval_compatible_validation.max_samples=30 \
    trainer.eval_compatible_validation.n=32 \
    trainer.eval_compatible_validation.temperature=0.6 \
    trainer.eval_compatible_validation.top_p=0.7 \
    trainer.eval_compatible_validation.top_k=-1 \
    trainer.eval_compatible_validation.max_tokens=8192 \
    trainer.eval_compatible_validation.seed="${SEED}" \
    trainer.total_epochs=30 \
    trainer.total_training_steps=720 \
    trainer.default_local_dir="${VERL_ROOT}/checkpoints/${EXPERIMENT_NAME}" \
    "$@"
