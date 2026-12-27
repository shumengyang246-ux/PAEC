# PAEC: Position-Aware Entropy Calibration for LLM Reasoning in RLVR

**Accepted at the 2026 3rd International Conference on Machine Learning, Computational Intelligence and Pattern Recognition (MLCIPR 2026).**

Official implementation of the paper by **Shumeng Yang**, Yisu Liu, and Jiayi Zheng.

## Overview

Reinforcement learning with verifiable rewards (RLVR) can concentrate a language model's policy on a few reasoning trajectories. PAEC selectively maintains exploration at positions where the policy is locally uncertain, rather than applying the same entropy incentive to every token.

PAEC has two components:

1. **Position-aware soft mask.** Renormalize the next-token distribution within its top-p nucleus; combine normalized nucleus entropy with the competition between the two highest-probability candidates. A detached, response-level quantile threshold and sigmoid produce continuous token weights.
2. **Lower-bound entropy penalty.** Pool the nucleus entropies using the soft weights. Use the mean weighted entropy during the first four training updates as the anchor H₀, and penalize only squared shortfalls below that anchor.

The training loss is **L_PAEC = L_GRPO − α H̄ + λ_ent max(0, H₀ − H̄)²**, where H̄ denotes batch-level weighted nucleus entropy. The mask's score and threshold are detached from the gradient.

## Main results

Reported test-set results from the accepted manuscript, using **Qwen2.5-Math-1.5B** and three training seeds. Values are percentages; each cell is Maj@K / Avg@K. The final columns are unweighted six-benchmark macro-averages.

| Method | AIME24 (32) | AIME25 (32) | AIME26 (32) | MATH500 (8) | AMC23 (16) | MinervaMath (8) | Maj | Avg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-Math-1.5B | 16.6 / 9.2 | 13.3 / 4.8 | 10.0 / 6.3 | 45.8 / 32.7 | 57.5 / 36.2 | 8.8 / 6.3 | 25.3 | 15.9 |
| GRPO | 17.8 / 13.6 | 14.4 / 9.5 | 7.8 / 5.5 | 73.1 / 68.9 | 60.0 / 56.8 | 19.4 / 17.0 | 32.1 | 28.6 |
| Global Entropy Reg | 23.3 / 16.1 | 16.7 / 8.6 | 12.1 / 7.9 | 72.7 / 68.5 | 60.0 / 55.6 | 19.9 / 16.5 | 34.1 | 28.9 |
| Clip-cov | 22.2 / 15.9 | 21.1 / 10.7 | 12.0 / 7.6 | 73.6 / 69.2 | 62.5 / 55.7 | 22.2 / 19.7 | 35.6 | 29.8 |
| KL-cov | 18.9 / 13.2 | 18.9 / 9.4 | 12.2 / 6.8 | 72.9 / 69.2 | 60.8 / 56.4 | 20.9 / 19.2 | 34.1 | 29.0 |
| AER | 23.3 / 14.9 | 23.3 / 14.3 | 15.6 / 9.1 | 70.8 / 66.6 | 62.5 / 58.6 | 22.8 / 20.1 | 36.4 | 30.6 |
| SIREN | 22.2 / 16.1 | 18.9 / 10.7 | 10.0 / 7.2 | 71.8 / 68.6 | 63.3 / 57.7 | 19.1 / 18.4 | 34.2 | 29.8 |
| **PAEC (ours)** | 22.2 / 16.6 | 21.1 / 11.1 | 17.8 / 9.7 | 73.1 / 68.8 | 63.3 / 58.8 | 23.2 / 20.2 | **36.8** | **30.9** |

PAEC leads the compared methods on the six-benchmark macro-average, not on every individual benchmark. Relative to GRPO, its macro-majority and macro-average scores improve by 4.7 and 2.3 percentage points, respectively.

## Repository layout

```text
PAEC/
├── eval/
│   ├── eval.py                  # AIME24/25/26, MATH500, AMC23
│   ├── eval_minervamath.py       # Out-of-domain evaluation
│   └── eval_llama.py             # Evaluation variant for Llama
└── verl/
    ├── examples/
    │   ├── paec_trainer/         # Main PAEC launchers and component experiments
    │   ├── grpo_trainer/         # GRPO and global entropy launchers
    │   ├── entropy_mechnism/     # Clip-cov and KL-cov launchers
    │   ├── aer_trainer/          # AER launcher
    │   └── siren_trainer/        # SIREN launcher
    ├── scripts/                 # Environment/install utilities
    └── verl/
        ├── workers/actor/dp_actor.py  # Core entropy scoring, mask, anchor, and loss
        ├── workers/config/actor.py    # Actor configuration
        └── trainer/
            ├── config/ppo_trainer.yaml
            └── ppo/
                ├── core_algos.py     # Policy optimization objectives
                ├── ray_trainer.py    # Training and eval-compatible validation
                └── my_train_reward.py # Rule-based math reward
```

The repository includes the local VeRL runtime source snapshot (version `0.8.0.dev`) needed by the implementation, not all upstream examples, documentation, tests, or unrelated experiments. It retains the project's upstream license and attribution.

## Environment and installation

The paper's main experiments used four NVIDIA H100 80GB GPUs; the launcher supports changing the GPU count. Use a Linux environment, Python 3.10 or later, compatible CUDA/PyTorch, Ray, vLLM and FlashAttention. Start from a [VeRL-supported GPU environment](https://verl.readthedocs.io/en/latest/start/install.html) and install the included snapshot rather than a separate VeRL release:

```bash
git clone https://github.com/shumengyang246-ux/PAEC.git
cd PAEC
python -m pip install -e './verl[gpu,vllm,math]'
```

The published scripts were adapted for portable paths and manuscript-level defaults; the full GPU training stack and reported results have not been rerun as part of this release. The exact original environment and seed list were not recorded in the local source snapshot.

The dependency ranges in `verl/setup.py` and requirements files come from the local snapshot; resolve compatible CUDA/PyTorch/vLLM builds for your platform. Exact dependency lockfile and trained checkpoints are not included.

## Training

Prepare DAPO-Math-17K training data and an independent AIME23 validation set in VeRL parquet format (including `prompt`, `data_source`, and `reward_model.ground_truth`). Obtain the base model [Qwen/Qwen2.5-Math-1.5B](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B).

From the repository root:

```bash
export TRAIN_DATA="$(realpath data/dapo-math-17k-train.parquet)"
export VAL_DATA="$(realpath data/aime23-val.parquet)"
export MODEL_PATH="Qwen/Qwen2.5-Math-1.5B" # or an absolute local model path
export CUDA_VISIBLE_DEVICES=0,1,2,3
export N_GPUS_PER_NODE=4
export SEED=42
bash verl/examples/paec_trainer/run_paec.sh
```

The default launch script aligns with the manuscript's reported PAEC settings. A local model directory is recommended for repeated runs. If using W&B, authenticate in your own environment (e.g. `wandb login`) and set `TRAINER_LOGGER="['console','wandb']"`; the launchers default to console logging. Never commit a W&B key.

### Main configuration

| Setting | Value |
|---|---:|
| Base model | Qwen2.5-Math-1.5B |
| Training steps | 720 |
| Train batch / PPO minibatch | 96 / 24 |
| Rollouts per prompt | 8 |
| Max prompt / response tokens | 512 / 3072 |
| Learning rate | 1e-6 |
| Nucleus p / maximum candidates | 0.85 / 10000 |
| Soft mask score quantile ρ | 0.8 |
| Sharpness κ | 15.0 |
| Top-two competition weight β | 0.3 |
| Entropy coefficient α (`paec_alpha`) | 0.0008 |
| Lower-bound penalty λ_ent (`paec_beta` in code) | 0.004 |
| Anchor initialization updates | 4 |
| Checkpoint / validation interval | 10 updates |

Use `SOFT_MASK_BETA=0.0` to launch the normalized-entropy-only version from the original local script. The other PAEC settings can be configured via Hydra overrides. Run the component experiment launchers in `verl/examples/paec_trainer/` or the named baseline launchers as appropriate. The additional Qwen3-4B and Llama files are supplemental code, not part of the paper's main comparison.

Select the checkpoint with the highest held-out AIME23 Avg@32 for each training seed; do not use the final test sets for selection. Export FSDP checkpoints to Hugging Face format using VeRL's model-merging utilities before offline evaluation.

## Evaluation

Provide the five benchmark files locally; the evaluation scripts accept explicit paths. From the repository root:

```bash
python eval/eval.py \
  --model_path /path/to/exported/model \
  --aime24_path data/AIME24/data/aime2024.parquet \
  --aime25_path data/AIME25/aime2025.jsonl \
  --aime26_path data/AIME26/aime2026.jsonl \
  --math500_path data/MATH-500/math500.jsonl \
  --amc23_path data/AMC23/AMC23.parquet \
  --temperature 0.6 --seed 42 \
  --output_dir results_five_benchmarks

python eval/eval_minervamath.py \
  --model_path /path/to/exported/model \
  --dataset_path data/minervamath/test.jsonl \
  --output_dir eval_results/minervamath
```

Evaluation uses vLLM, Math-Verify (with a fallback answer parser), temperature 0.6, top-p 0.7, and the benchmark-specific sample budgets shown above. Maj@K measures majority-vote accuracy; Avg@K measures the mean correctness of individual samples. Scripts output per-benchmark summaries and per-question details. Dataset files, model weights, training logs, and checkpoints must be obtained separately.

## Citation

If you find PAEC useful, please cite the accepted paper (bibliographic details can be updated when the proceedings are available):

```bibtex
@inproceedings{yang2026paec,
  title     = {PAEC: Position-Aware Entropy Calibration for LLM Reasoning in RLVR},
  author    = {Yang, Shumeng and Liu, Yisu and Zheng, Jiayi},
  booktitle = {2026 3rd International Conference on Machine Learning, Computational Intelligence and Pattern Recognition (MLCIPR 2026)},
  year      = {2026}
}
```

## Acknowledgements and licenses

This research implementation builds on [VeRL](https://github.com/verl-project/verl), [vLLM](https://github.com/vllm-project/vllm), Qwen, and the mathematics benchmark and reward-verification projects used in the paper. The original repository license remains in [LICENSE](LICENSE); the vendored VeRL code retains the [Apache License 2.0](verl/LICENSE) and its original copyright headers. Respective model and dataset licenses apply separately.

For questions, please open a GitHub issue or contact the corresponding author.

