# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Single Process Actor

"""

import logging
import os

import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.tensor import DTensor

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, get_policy_loss_fn, kl_penalty
from verl.utils.attention_utils import index_first_axis, pad_input, rearrange, unpad_input
from verl.utils.device import get_device_id, get_device_name
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.profiler import GPUMemoryLogger
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import prepare_dynamic_batch, restore_dynamic_batch
from verl.utils.torch_dtypes import PrecisionType
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import gather_outputs_and_unpad, ulysses_pad, ulysses_pad_and_slice_inputs
from verl.workers.actor import BasePPOActor
from verl.workers.config import ActorConfig

__all__ = ["DataParallelPPOActor"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def compute_top_p_entropy_and_sample_prob(
    logits: torch.Tensor,
    labels: torch.Tensor,
    topk: int = 10000,
    p: float = 0.8,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute top-p entropy and statistics required by the PAEC soft mask.

    Args:
        logits: Tensor of shape [..., vocab_size].
        labels: Tensor of shape [...] with sampled token ids.
        topk: Pre-selection size before top-p masking.
        p: Top-p threshold.
        eps: Numerical stability constant.

    Returns:
        entropy_topp: Shape [...].
        sample_prob_topp: Shape [...], probability of sampled token under top-p distribution.
        top1_prob_full: Shape [...], top-1 probability under full-vocab softmax.
        top2_prob_full: Shape [...], top-2 probability under full-vocab softmax.
        core_vocab_size: Shape [...], top-p core-set size |V_j^p|.
    """
    orig_shape = labels.shape
    vocab_size = logits.size(-1)

    logits_2d = logits.reshape(-1, vocab_size)
    labels_1d = labels.reshape(-1).long()

    probs = torch.softmax(logits_2d, dim=-1)
    full_top2_probs, _ = torch.topk(probs, k=min(2, vocab_size), dim=-1, sorted=True)
    top1_prob_full = full_top2_probs[:, 0]
    if vocab_size > 1:
        top2_prob_full = full_top2_probs[:, 1]
    else:
        top2_prob_full = full_top2_probs[:, 0]

    topk = min(topk, vocab_size)
    topk_probs, topk_indices = torch.topk(probs, k=topk, dim=-1, sorted=True)
    cumulative_probs = torch.cumsum(topk_probs, dim=-1)

    p_tensor = torch.full((topk_probs.size(0), 1), p, dtype=topk_probs.dtype, device=topk_probs.device)
    cutoff_idx = torch.searchsorted(cumulative_probs, p_tensor, right=False)

    range_tensor = torch.arange(topk, device=logits.device).unsqueeze(0)
    keep_in_topk = range_tensor <= cutoff_idx

    vocab_mask = torch.zeros_like(probs, dtype=torch.bool)
    vocab_mask.scatter_(dim=-1, index=topk_indices, src=keep_in_topk)

    masked_probs = probs * vocab_mask.to(probs.dtype)
    masked_probs = masked_probs / (masked_probs.sum(dim=-1, keepdim=True) + eps)

    entropy_topp = -torch.sum(masked_probs * torch.log(masked_probs + eps), dim=-1)
    sample_prob_topp = torch.gather(masked_probs, dim=-1, index=labels_1d.unsqueeze(-1)).squeeze(-1)
    core_vocab_size = cutoff_idx.squeeze(-1).to(dtype=probs.dtype) + 1.0

    return (
        entropy_topp.reshape(orig_shape),
        sample_prob_topp.reshape(orig_shape),
        top1_prob_full.reshape(orig_shape),
        top2_prob_full.reshape(orig_shape),
        core_vocab_size.reshape(orig_shape),
    )


def compute_siren_peak_entropy_mask(
    entropy_topp: torch.Tensor,
    response_mask: torch.Tensor,
    quantile: float = 0.8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select the high-entropy response positions used by SIREN.

    The threshold is computed independently for every response from its valid
    top-p entropies. 
    """

    if not 0.0 <= quantile <= 1.0:
        raise ValueError(f"siren_mask_quantile must be in [0, 1], got {quantile}.")

    valid_mask = response_mask.to(dtype=torch.bool)
    masked_entropy = entropy_topp.detach().masked_fill(~valid_mask, float("nan")).float()
    threshold = torch.nanquantile(masked_entropy, quantile, dim=-1, keepdim=True)
    threshold = torch.nan_to_num(threshold, nan=0.0)
    peak_mask = (entropy_topp.detach() >= threshold) & valid_mask

    # A non-empty response must always contribute at least one position. This
    # only matters for degenerate numerical inputs; ties are already retained.
    empty_selection = (peak_mask.sum(dim=-1, keepdim=True) == 0) & valid_mask.any(dim=-1, keepdim=True)
    if torch.any(empty_selection):
        fallback_index = masked_entropy.nan_to_num(nan=float("-inf")).argmax(dim=-1, keepdim=True)
        fallback_mask = torch.zeros_like(peak_mask).scatter_(-1, fallback_index, True) & valid_mask
        peak_mask = torch.where(empty_selection, fallback_mask, peak_mask)

    return peak_mask.to(dtype=entropy_topp.dtype), threshold


def compute_siren_anchor_penalty(
    entropy: torch.Tensor,
    anchor: float | torch.Tensor,
    coefficient: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return SIREN's two-sided anchor MSE and its derivative with respect to entropy."""

    anchor_tensor = torch.as_tensor(anchor, device=entropy.device, dtype=entropy.dtype)
    gap = entropy - anchor_tensor
    penalty = coefficient * torch.square(gap)
    entropy_gradient = 2.0 * coefficient * gap
    return penalty, entropy_gradient


def compute_position_sensitive_soft_mask(
    entropy_topp: torch.Tensor,
    top1_prob_full: torch.Tensor,
    top2_prob_full: torch.Tensor,
    core_vocab_size: torch.Tensor,
    response_mask: torch.Tensor,
    beta: float = 0.5,
    quantile: float = 0.8,
    sharpness: float = 12.0,
    mask_mode: str = "position",
    random_generator: torch.Generator | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the PAEC soft mask from position scores or a random-permutation control.

    ``random_permute`` shuffles the detached PAEC scores among valid token
    positions within each response. This preserves the per-response score and
    soft-mask weight distributions while removing their positional alignment.
    """

    if not (0.0 <= beta):
        raise ValueError(f"soft_mask_beta must be non-negative, got {beta}.")
    if mask_mode not in {"position", "random_permute"}:
        raise ValueError(
            f"Invalid soft_mask_mode={mask_mode!r}; expected 'position' or 'random_permute'."
        )
    if mask_mode == "random_permute" and random_generator is None:
        raise ValueError("random_generator is required when soft_mask_mode='random_permute'.")

    valid_mask = response_mask.to(dtype=torch.bool)
    core_vocab_size = core_vocab_size.to(dtype=entropy_topp.dtype).clamp_min(2.0)
    s1_prime = entropy_topp / torch.log(core_vocab_size + eps)
    delta = torch.log(top1_prob_full + eps) - torch.log(top2_prob_full + eps)
    s2 = 2.0 * torch.sigmoid(-delta.detach())
    score = (s1_prime.detach() + beta * s2).detach()

    mask_score = score
    if mask_mode == "random_permute":
        score_2d = score.reshape(-1, score.shape[-1])
        valid_mask_2d = valid_mask.reshape(-1, valid_mask.shape[-1])
        permuted_score_2d = score_2d.clone()
        for row_idx in range(score_2d.shape[0]):
            valid_indices = torch.nonzero(valid_mask_2d[row_idx], as_tuple=False).squeeze(-1)
            if valid_indices.numel() > 1:
                permutation = torch.randperm(
                    valid_indices.numel(), device=score.device, generator=random_generator
                )
                permuted_score_2d[row_idx, valid_indices] = score_2d[
                    row_idx, valid_indices[permutation]
                ]
        mask_score = permuted_score_2d.reshape_as(score).detach()

    score_masked = mask_score.masked_fill(~valid_mask, float("nan")).float()
    tau = torch.nanquantile(score_masked, quantile, dim=-1, keepdim=True)
    tau = torch.nan_to_num(tau, nan=0.0)
    mask = torch.sigmoid(sharpness * (mask_score - tau))
    mask = torch.nan_to_num(mask, nan=0.0) * response_mask

    # Safety clamp to avoid degenerate denominator in weighted aggregation.
    mask = torch.clamp(mask, min=0.0, max=1.0)
    mask_sum = mask.sum(dim=-1, keepdim=True)
    empty_seq = mask_sum <= eps
    if torch.any(empty_seq):
        mask = torch.where(empty_seq, response_mask, mask)

    return mask, score, tau, s1_prime, s2, delta


class DataParallelPPOActor(BasePPOActor):
    """FSDP DataParallel PPO Actor or Ref worker

    Args:
        config (ActorConfig): Actor config
        actor_module (nn.Module): Actor or ref module
        actor_optimizer (torch.optim.Optimizer, optional): Actor optimizer. Defaults to None.
    """

    def __init__(self, config: ActorConfig, actor_module: nn.Module, actor_optimizer: torch.optim.Optimizer = None):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        role = "Ref" if actor_optimizer is None else "Actor"

        self.use_remove_padding = self.config.get("use_remove_padding", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_remove_padding={self.use_remove_padding}")
        self.use_fused_kernels = self.config.get("use_fused_kernels", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_fused_kernels={self.use_fused_kernels}")

        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        self.use_dynamic_bsz = self.config.get("use_dynamic_bsz", False)

        self.use_prefix_grouper = self.config.get("use_prefix_grouper", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_prefix_grouper={self.use_prefix_grouper}")

        if self.config.entropy_from_logits_with_chunking:
            entropy_from_logits = verl_F.entropy_from_logits_with_chunking
        else:
            entropy_from_logits = verl_F.entropy_from_logits

        self.compute_entropy_from_logits = (
            torch.compile(entropy_from_logits, dynamic=True)
            if self.config.get("use_torch_compile", True)  # use torch compile by default
            else entropy_from_logits
        )

        # Selective entropy regularization controls.
        self.use_peak_prob_p_mask = self.config.get("use_peak_prob_p_mask", True)
        self.peak_prob_p = self.config.get("peak_prob_p", 0.8)
        self.peak_prob_topk = self.config.get("peak_prob_topk", 10000)
        self.use_position_sensitive_soft_mask = self.config.get("use_position_sensitive_soft_mask", True)
        self.soft_mask_beta = float(self.config.get("soft_mask_beta", 0.5))
        self.soft_mask_quantile = self.config.get("soft_mask_quantile", 0.8)
        self.soft_mask_sharpness = self.config.get("soft_mask_sharpness", 12.0)
        self.soft_mask_mode = str(self.config.get("soft_mask_mode", "position")).lower()
        if self.soft_mask_mode not in {"position", "random_permute"}:
            raise ValueError(
                f"Invalid soft_mask_mode={self.soft_mask_mode!r}; expected 'position' or 'random_permute'."
            )
        self.random_permute_seed = int(self.config.get("random_permute_seed", 0))
        self._random_permute_generators: dict[tuple[str, int | None], torch.Generator] = {}

        # PAEC entropy-budget controller.
        self.use_paec = self.config.get("use_paec", False)
        self.paec_alpha = float(self.config.get("paec_alpha", self.config.get("entropy_coeff", 0.0)))
        self.paec_beta = float(self.config.get("paec_beta", 1.0))
        self.paec_h0 = None
        self.paec_h0_ready = False
        self.paec_h0_init_steps = int(self.config.get("paec_h0_init_steps", 10))
        if self.paec_h0_init_steps <= 0:
            raise ValueError(
                f"Invalid paec_h0_init_steps={self.paec_h0_init_steps}, expected a positive integer."
            )
        self.paec_h0_init_steps_collected = 0
        self.paec_h0_init_entropy_num = 0.0
        self.paec_h0_init_entropy_den = 0.0
        self._paec_last_h0_global_step = None

        # SIREN uses the first pre-update selective entropy as a fixed anchor
        # and minimizes a two-sided MSE around it. It is intentionally separate
        # from PAEC's multi-step anchor and one-sided entropy-budget objective.
        self.use_siren = bool(self.config.get("use_siren", False))
        self.siren_entropy_coeff = float(
            self.config.get("siren_entropy_coeff", self.config.get("entropy_coeff", 0.005))
        )
        self.siren_mask_quantile = float(self.config.get("siren_mask_quantile", 0.8))
        self.siren_anchor = None
        if self.use_siren and self.use_paec:
            raise ValueError("use_siren and use_paec are mutually exclusive objectives.")
        if self.use_siren and not self.use_peak_prob_p_mask:
            raise ValueError("SIREN requires use_peak_prob_p_mask=True to compute policy-nucleus entropy.")
        if not 0.0 <= self.siren_mask_quantile <= 1.0:
            raise ValueError(
                f"Invalid siren_mask_quantile={self.siren_mask_quantile}; expected a value in [0, 1]."
            )


        if torch.distributed.get_rank() == 0:
            print(
                f"{role} peak_prob_mask={self.use_peak_prob_p_mask}, "
                f"peak_prob_p={self.peak_prob_p}, peak_prob_topk={self.peak_prob_topk}, "
                f"position_sensitive_soft_mask={self.use_position_sensitive_soft_mask}, "
                f"soft_mask_beta={self.soft_mask_beta}, soft_mask_quantile={self.soft_mask_quantile}, "
                f"soft_mask_sharpness={self.soft_mask_sharpness}, soft_mask_mode={self.soft_mask_mode}, "
                f"random_permute_seed={self.random_permute_seed}, "
                f"use_paec={self.use_paec}, paec_alpha={self.paec_alpha}, "
                f"paec_beta={self.paec_beta}, paec_h0_init_steps={self.paec_h0_init_steps}, "
                f"use_siren={self.use_siren}, siren_entropy_coeff={self.siren_entropy_coeff}, "
                f"siren_mask_quantile={self.siren_mask_quantile}"
            )

        if self.use_fused_kernels and self.use_peak_prob_p_mask:
            if torch.distributed.get_rank() == 0:
                print("WARN: fused kernels do not expose logits; disabling top-p entropy masking features.")
            self.use_peak_prob_p_mask = False
            self.use_position_sensitive_soft_mask = False

        self.device_name = get_device_name()
        self.param_dtype = PrecisionType.to_dtype(self.config.fsdp_config.get("dtype", "bfloat16"))
        if self.param_dtype == torch.float16:
            from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler

            self.scaler = ShardedGradScaler(growth_interval=400)
        else:
            self.scaler = None

        # Sum of squared probabilities computation (for optimal_token_baseline)
        # Only initialize if calculate_sum_pi_squared config is enabled
        if self.config.get("calculate_sum_pi_squared", False):
            self.calculate_sum_pi_squared_from_logits = (
                torch.compile(verl_F.calculate_sum_pi_squared_from_logits, dynamic=True)
                if self.config.get("use_torch_compile", True)
                else verl_F.calculate_sum_pi_squared_from_logits
            )
            assert not (self.use_fused_kernels or self.use_prefix_grouper), (
                "calculate_sum_pi_squared is not supported with "
                f"{self.use_fused_kernels=} or {self.use_prefix_grouper=} for now."
            )

    def _get_random_permute_generator(self, device: torch.device) -> torch.Generator | None:
        if self.soft_mask_mode != "random_permute":
            return None

        device = torch.device(device)
        key = (device.type, device.index)
        generator = self._random_permute_generators.get(key)
        if generator is None:
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            generator = torch.Generator(device=device)
            generator.manual_seed(self.random_permute_seed + rank)
            self._random_permute_generators[key] = generator
        return generator

    @staticmethod
    def _all_reduce_sum_if_needed(x: torch.Tensor) -> torch.Tensor:
        """Return the sum of ``x`` over all data-parallel actor ranks."""
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(x, op=torch.distributed.ReduceOp.SUM)
        return x

    def _compute_global_masked_entropy_stats(
        self,
        micro_batches,
        temperature: float,
        pad_token_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute detached global numerator and denominator for a PPO mini-batch.

        PAEC defines one masked entropy ratio over every trajectory in the
        optimizer batch. Dynamic micro-batches are only a memory-management
        detail and must not each introduce their own ratio or hinge penalty.
        This no-grad pre-pass obtains the global ratio before the gradient pass.
        """
        device = torch.device(self.device_name, get_device_id())
        entropy_num_local = torch.zeros((), device=device, dtype=torch.float32)
        entropy_den_local = torch.zeros((), device=device, dtype=torch.float32)

        # The random-permutation control must use the same masks in this
        # statistics pass and in the following gradient pass.
        random_generator = self._get_random_permute_generator(device)
        random_generator_state = random_generator.get_state() if random_generator is not None else None

        try:
            with torch.no_grad():
                for micro_batch in micro_batches:
                    micro_batch = micro_batch.to(device)
                    model_inputs = {
                        **micro_batch.batch,
                        **micro_batch.non_tensor_batch,
                        "pad_token_id": pad_token_id,
                    }
                    response_mask = model_inputs["response_mask"]
                    outputs = self._forward_micro_batch(
                        model_inputs,
                        temperature=temperature,
                        calculate_entropy=True,
                    )
                    entropy = outputs["entropys"]
                    entropy_mask = response_mask

                    sample_prob_topp = outputs.get("sample_probs_topp")
                    top1_prob_full = outputs.get("top1_probs_full")
                    top2_prob_full = outputs.get("top2_probs_full")
                    core_vocab_size = outputs.get("core_vocab_sizes")
                    if self.use_siren:
                        entropy_mask, _ = compute_siren_peak_entropy_mask(
                            entropy_topp=entropy,
                            response_mask=response_mask,
                            quantile=self.siren_mask_quantile,
                        )
                    elif (
                        self.use_peak_prob_p_mask
                        and self.use_position_sensitive_soft_mask
                        and sample_prob_topp is not None
                        and top1_prob_full is not None
                        and top2_prob_full is not None
                        and core_vocab_size is not None
                    ):
                        entropy_mask, *_ = compute_position_sensitive_soft_mask(
                            entropy_topp=entropy,
                            top1_prob_full=top1_prob_full,
                            top2_prob_full=top2_prob_full,
                            core_vocab_size=core_vocab_size,
                            response_mask=response_mask,
                            beta=self.soft_mask_beta,
                            quantile=self.soft_mask_quantile,
                            sharpness=self.soft_mask_sharpness,
                            mask_mode=self.soft_mask_mode,
                            random_generator=random_generator,
                        )

                    entropy_num_local += torch.sum(entropy.float() * entropy_mask.float())
                    entropy_den_local += torch.sum(entropy_mask.float())
        finally:
            if random_generator is not None and random_generator_state is not None:
                random_generator.set_state(random_generator_state)

        entropy_num_global = self._all_reduce_sum_if_needed(entropy_num_local)
        entropy_den_global = self._all_reduce_sum_if_needed(entropy_den_local)
        return entropy_num_global, entropy_den_global

    def _forward_micro_batch(
        self, micro_batch: dict[str, torch.Tensor], temperature: float, calculate_entropy: bool = False
    ) -> dict[str, torch.Tensor]:
        """
        Returns:
            dict[str, torch.Tensor]:
                log_probs: (bs, response_len)
                if calculate_entropy is True:
                    entropys: (bs, response_len)
                    sample_probs_topp: (bs, response_len), optional
                if calculate_sum_pi_squared is False:
                    sum_pi_squared: (bs, response_len)
        """
        calculate_sum_pi_squared = self.config.get("calculate_sum_pi_squared", False)
        sum_pi_squared_checkpointing = self.config.get("sum_pi_squared_checkpointing", False)
        sample_prob_topp = None
        top1_prob_full = None
        top2_prob_full = None
        core_vocab_size = None
        # PrefixGrouper path for shared-prefix optimization
        if self.use_prefix_grouper:
            can_use_pg = (
                not self.use_remove_padding
                and not self.use_ulysses_sp
                and not self.use_fused_kernels
                and not self.use_dynamic_bsz
            )
            if can_use_pg and "response_mask" in micro_batch and "uid" in micro_batch:
                from verl.trainer.ppo.prefix_grouper_utils import forward_micro_batch_with_prefix_grouper

                return forward_micro_batch_with_prefix_grouper(
                    micro_batch=micro_batch,
                    model=self.actor_module,
                    temperature=temperature,
                    calculate_entropy=calculate_entropy,
                    device_name=self.device_name,
                    param_dtype=self.param_dtype,
                    use_chunking_entropy=self.config.get("entropy_from_logits_with_chunking", False),
                )

        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch.keys():
            from verl.utils.model import extract_multi_modal_inputs

            multi_modal_inputs = extract_multi_modal_inputs(micro_batch["multi_modal_inputs"])

        with torch.autocast(device_type=self.device_name, dtype=self.param_dtype):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)  # (bsz, 4, seqlen) -> (4, bsz, seqlen)

            if self.use_remove_padding:
                input_ids_rmpad, indices, cu_seqlens, *_ = unpad_input(
                    input_ids.unsqueeze(-1), attention_mask
                )  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                if position_ids.dim() == 3:
                    position_ids_rmpad = (
                        index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices)
                        .transpose(0, 1)
                        .unsqueeze(1)
                    )  # (4, bsz, seqlen) -> (4, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(
                        rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                    ).transpose(0, 1)

                is_mask_all_zero = attention_mask.sum() == 0
                if is_mask_all_zero:
                    input_ids_rmpad = torch.zeros(
                        (1, self.ulysses_sequence_parallel_size),
                        device=input_ids.device,
                        dtype=input_ids.dtype,
                    )
                    if position_ids.dim() == 3:
                        position_ids_rmpad = torch.zeros(
                            (position_ids.shape[0], 1, self.ulysses_sequence_parallel_size),
                            device=position_ids.device,
                            dtype=position_ids.dtype,
                        )
                    else:
                        position_ids_rmpad = torch.zeros(
                            (1, self.ulysses_sequence_parallel_size),
                            device=position_ids.device,
                            dtype=position_ids.dtype,
                        )

                if "image_bound" in multi_modal_inputs:
                    from verl.utils.dataset.vision_utils import process_multi_modal_inputs_for_minicpmo

                    multi_modal_inputs = process_multi_modal_inputs_for_minicpmo(
                        input_ids, attention_mask, position_ids, cu_seqlens, multi_modal_inputs
                    )

                # for compute the log_prob
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

                # pad and slice the inputs if sp > 1
                if self.use_ulysses_sp:
                    is_vlm_model = hasattr(
                        getattr(self.actor_module, "module", self.actor_module).config, "vision_config"
                    )
                    if is_vlm_model:
                        # vlm model's inputs will be sliced after embedding
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    else:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled,
                        position_ids_rmpad=None,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                output = self.actor_module(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,
                    position_ids=position_ids_rmpad,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                    entropy_rmpad = output.entropy.squeeze(0)  # (total_nnz,)

                else:
                    logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                    logits_rmpad.div_(temperature)

                    # if use_sp: ((total_nnz / sp) + pad) ; if not use_sp: (batch, seqlen)
                    inplace_backward = True
                    if calculate_entropy:
                        inplace_backward = False
                    log_probs = logprobs_from_logits(
                        logits=logits_rmpad,
                        labels=input_ids_rmpad_rolled,
                        inplace_backward=inplace_backward,
                    )

                    # compute entropy
                    if calculate_entropy:
                        # ((total_nnz / sp) + pad)
                        if self.use_peak_prob_p_mask:
                            (
                                entropy_rmpad,
                                sample_prob_topp_rmpad,
                                top1_prob_full_rmpad,
                                top2_prob_full_rmpad,
                                core_vocab_size_rmpad,
                            ) = compute_top_p_entropy_and_sample_prob(
                                logits=logits_rmpad,
                                labels=input_ids_rmpad_rolled,
                                topk=self.peak_prob_topk,
                                p=self.peak_prob_p,
                            )
                        else:
                            entropy_rmpad = (
                                self.compute_entropy_from_logits(logits_rmpad)
                                if not self.config.entropy_checkpointing
                                else torch.utils.checkpoint.checkpoint(self.compute_entropy_from_logits, logits_rmpad)
                            )

                    # Compute sum_pi_squared if requested (for optimal_token_baseline)
                    if calculate_sum_pi_squared:
                        sum_pi_squared_rmpad = (
                            self.calculate_sum_pi_squared_from_logits(logits_rmpad)
                            if not sum_pi_squared_checkpointing
                            else torch.utils.checkpoint.checkpoint(
                                self.calculate_sum_pi_squared_from_logits, logits_rmpad
                            )
                        )

                # gather log_prob if sp > 1
                if self.use_ulysses_sp:
                    # gather and unpad for the ulysses sp
                    log_probs = gather_outputs_and_unpad(
                        log_probs,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )
                    if calculate_entropy:
                        entropy_rmpad = gather_outputs_and_unpad(
                            entropy_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                        if self.use_peak_prob_p_mask:
                            sample_prob_topp_rmpad = gather_outputs_and_unpad(
                                sample_prob_topp_rmpad,
                                gather_dim=0,
                                unpad_dim=0,
                                padding_size=pad_size,
                            )
                            top1_prob_full_rmpad = gather_outputs_and_unpad(
                                top1_prob_full_rmpad,
                                gather_dim=0,
                                unpad_dim=0,
                                padding_size=pad_size,
                            )
                            top2_prob_full_rmpad = gather_outputs_and_unpad(
                                top2_prob_full_rmpad,
                                gather_dim=0,
                                unpad_dim=0,
                                padding_size=pad_size,
                            )
                            core_vocab_size_rmpad = gather_outputs_and_unpad(
                                core_vocab_size_rmpad,
                                gather_dim=0,
                                unpad_dim=0,
                                padding_size=pad_size,
                            )
                    if calculate_sum_pi_squared:
                        sum_pi_squared_rmpad = gather_outputs_and_unpad(
                            sum_pi_squared_rmpad, gather_dim=0, unpad_dim=0, padding_size=pad_size
                        )

                if is_mask_all_zero:
                    log_probs = log_probs[:0]
                    if calculate_entropy:
                        entropy_rmpad = entropy_rmpad[:0]
                        if self.use_peak_prob_p_mask:
                            sample_prob_topp_rmpad = sample_prob_topp_rmpad[:0]
                            top1_prob_full_rmpad = top1_prob_full_rmpad[:0]
                            top2_prob_full_rmpad = top2_prob_full_rmpad[:0]
                            core_vocab_size_rmpad = core_vocab_size_rmpad[:0]

                # pad back to (bsz, seqlen)
                if calculate_entropy:
                    full_entropy = pad_input(
                        hidden_states=entropy_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                    if self.use_peak_prob_p_mask:
                        full_sample_prob_topp = pad_input(
                            hidden_states=sample_prob_topp_rmpad.unsqueeze(-1),
                            indices=indices,
                            batch=batch_size,
                            seqlen=seqlen,
                        )
                        full_top1_prob_full = pad_input(
                            hidden_states=top1_prob_full_rmpad.unsqueeze(-1),
                            indices=indices,
                            batch=batch_size,
                            seqlen=seqlen,
                        )
                        full_top2_prob_full = pad_input(
                            hidden_states=top2_prob_full_rmpad.unsqueeze(-1),
                            indices=indices,
                            batch=batch_size,
                            seqlen=seqlen,
                        )
                        full_core_vocab_size = pad_input(
                            hidden_states=core_vocab_size_rmpad.unsqueeze(-1),
                            indices=indices,
                            batch=batch_size,
                            seqlen=seqlen,
                        )
                if calculate_sum_pi_squared:
                    full_sum_pi_squared = pad_input(
                        hidden_states=sum_pi_squared_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=indices,
                    batch=batch_size,
                    seqlen=seqlen,
                )

                # only return response part:
                if calculate_entropy:
                    entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                    if self.use_peak_prob_p_mask:
                        sample_prob_topp = full_sample_prob_topp.squeeze(-1)[:, -response_length - 1 : -1]
                        top1_prob_full = full_top1_prob_full.squeeze(-1)[:, -response_length - 1 : -1]
                        top2_prob_full = full_top2_prob_full.squeeze(-1)[:, -response_length - 1 : -1]
                        core_vocab_size = full_core_vocab_size.squeeze(-1)[:, -response_length - 1 : -1]
                if calculate_sum_pi_squared:
                    # (bsz, response_length)
                    sum_pi_squared = full_sum_pi_squared.squeeze(-1)[:, -response_length - 1 : -1]
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)

            else:  # not using rmpad and no ulysses sp
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                output = self.actor_module(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs[:, -response_length - 1 : -1]
                    entropy = output.entropy[:, -response_length - 1 : -1]  # (bsz, response_length)

                else:
                    logits = output.logits

                    logits.div_(temperature)
                    logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
                    log_probs = logprobs_from_logits(logits, micro_batch["responses"])
                    if calculate_entropy:
                        if self.use_peak_prob_p_mask:
                            (
                                entropy,
                                sample_prob_topp,
                                top1_prob_full,
                                top2_prob_full,
                                core_vocab_size,
                            ) = compute_top_p_entropy_and_sample_prob(
                                logits=logits,
                                labels=micro_batch["responses"],
                                topk=self.peak_prob_topk,
                                p=self.peak_prob_p,
                            )
                        elif not self.config.entropy_checkpointing:
                            entropy = verl_F.entropy_from_logits(logits)  # (bsz, response_length)
                        else:
                            entropy = torch.utils.checkpoint.checkpoint(verl_F.entropy_from_logits, logits)
                    # Compute sum_pi_squared if requested (for optimal_token_baseline)
                    if calculate_sum_pi_squared:
                        sum_pi_squared = (
                            self.calculate_sum_pi_squared_from_logits(logits)
                            if not sum_pi_squared_checkpointing
                            else torch.utils.checkpoint.checkpoint(self.calculate_sum_pi_squared_from_logits, logits)
                        )

            outputs = {"log_probs": log_probs}
            if calculate_entropy:
                outputs["entropys"] = entropy
                if sample_prob_topp is not None:
                    outputs["sample_probs_topp"] = sample_prob_topp
                    outputs["top1_probs_full"] = top1_prob_full
                    outputs["top2_probs_full"] = top2_prob_full
                    outputs["core_vocab_sizes"] = core_vocab_size
            if calculate_sum_pi_squared:
                outputs["sum_pi_squared"] = sum_pi_squared
            return outputs

    def _optimizer_step(self):
        assert self.config.grad_clip is not None
        if self.scaler is not None:
            self.scaler.unscale_(self.actor_optimizer)
        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        elif isinstance(self.actor_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)

        if isinstance(grad_norm, DTensor):
            grad_norm = grad_norm.full_tensor()

        # if grad_norm is not finite, skip the update
        if self.scaler is not None:
            self.scaler.step(self.actor_optimizer)
            self.scaler.update()
        else:
            if not torch.isfinite(grad_norm):
                print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")
                self.actor_optimizer.zero_grad()
            else:
                self.actor_optimizer.step()
        return grad_norm

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob(self, data: DataProto, calculate_entropy: bool = False) -> dict[str, torch.Tensor]:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            dict[str, torch.Tensor]: a dict containing keys
                - ``log_probs``: tensor of shape [batch_size, response_length]. torch.float32.
                - ``entropys``: tensor of shape [batch_size, response_length]. torch.float32.
                - ``sum_pi_squared``: tensor of shape [batch_size, response_length]. torch.float32.
        """
        calculate_sum_pi_squared = self.config.get("calculate_sum_pi_squared", False)

        # set to eval
        self.actor_module.eval()

        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]
        pad_token_id = data.meta_info.get("pad_token_id", 0)
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []
        if self.use_prefix_grouper:
            select_keys += [k for k in ["prompts", "response_mask"] if k in data.batch]
            if "uid" in data.non_tensor_batch:
                non_tensor_select_keys.append("uid")

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        if use_dynamic_bsz:
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, batch_idx_list = prepare_dynamic_batch(data, max_token_len=max_token_len)
        else:
            micro_batches = data.split(micro_batch_size)

        log_probs_lst = []
        entropy_lst = []
        sample_prob_topp_lst = []
        top1_prob_full_lst = []
        top2_prob_full_lst = []
        core_vocab_size_lst = []
        sum_pi_squared_lst = []
        for micro_batch in micro_batches:
            micro_batch = micro_batch.to(get_device_id())
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch, "pad_token_id": pad_token_id}
            with torch.no_grad():
                outputs = self._forward_micro_batch(
                    model_inputs, temperature=temperature, calculate_entropy=calculate_entropy
                )
            log_probs_lst.append(outputs["log_probs"])
            if calculate_entropy:
                entropy_lst.append(outputs["entropys"])
                if "sample_probs_topp" in outputs:
                    sample_prob_topp_lst.append(outputs["sample_probs_topp"])
                    top1_prob_full_lst.append(outputs["top1_probs_full"])
                    top2_prob_full_lst.append(outputs["top2_probs_full"])
                    core_vocab_size_lst.append(outputs["core_vocab_sizes"])
            if calculate_sum_pi_squared:
                sum_pi_squared_lst.append(outputs["sum_pi_squared"])

        log_probs = torch.concat(log_probs_lst, dim=0)
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)
            sample_probs_topp = torch.concat(sample_prob_topp_lst, dim=0) if len(sample_prob_topp_lst) > 0 else None
            top1_probs_full = torch.concat(top1_prob_full_lst, dim=0) if len(top1_prob_full_lst) > 0 else None
            top2_probs_full = torch.concat(top2_prob_full_lst, dim=0) if len(top2_prob_full_lst) > 0 else None
            core_vocab_sizes = torch.concat(core_vocab_size_lst, dim=0) if len(core_vocab_size_lst) > 0 else None
        if calculate_sum_pi_squared:
            sum_pi_squared = torch.concat(sum_pi_squared_lst, dim=0)

        if use_dynamic_bsz:
            log_probs = restore_dynamic_batch(log_probs, batch_idx_list)
            if calculate_entropy:
                entropys = restore_dynamic_batch(entropys, batch_idx_list)
                if sample_probs_topp is not None:
                    sample_probs_topp = restore_dynamic_batch(sample_probs_topp, batch_idx_list)
                    top1_probs_full = restore_dynamic_batch(top1_probs_full, batch_idx_list)
                    top2_probs_full = restore_dynamic_batch(top2_probs_full, batch_idx_list)
                    core_vocab_sizes = restore_dynamic_batch(core_vocab_sizes, batch_idx_list)
            if calculate_sum_pi_squared:
                sum_pi_squared = restore_dynamic_batch(sum_pi_squared, batch_idx_list)

        outputs = {"log_probs": log_probs}
        if calculate_entropy:
            outputs["entropys"] = entropys
            if sample_probs_topp is not None:
                outputs["sample_probs_topp"] = sample_probs_topp
                outputs["top1_probs_full"] = top1_probs_full
                outputs["top2_probs_full"] = top2_probs_full
                outputs["core_vocab_sizes"] = core_vocab_sizes
        if calculate_sum_pi_squared:
            outputs["sum_pi_squared"] = sum_pi_squared
        return outputs

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        # make sure we are in training mode
        self.actor_module.train()

        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        pad_token_id = data.meta_info.get("pad_token_id", 0)

        select_keys = [
            "responses",
            "response_mask",
            "input_ids",
            "attention_mask",
            "position_ids",
            "old_log_probs",
            "advantages",
        ]
        if self.use_prefix_grouper and "prompts" in data.batch.keys():
            select_keys.append("prompts")
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        # Include pre-computed IS weights if present in batch
        # Weights are computed centrally in trainer and added to batch when algorithm.rollout_is=True
        if "rollout_is_weights" in data.batch.keys():
            select_keys.append("rollout_is_weights")
        # Include rollout_log_probs for computing rollout_corr metrics in bypass mode
        if "rollout_log_probs" in data.batch.keys():
            select_keys.append("rollout_log_probs")

        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
        non_tensor_select_keys = []
        if has_multi_modal_inputs:
            non_tensor_select_keys.append("multi_modal_inputs")
        if self.use_prefix_grouper and "uid" in data.non_tensor_batch.keys():
            non_tensor_select_keys.append("uid")

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        mini_batches = data.split(self.config.ppo_mini_batch_size)

        # Estimate the initial anchor once per outer RLVR batch, before any
        # optimizer update changes the policy used for this batch.
        paec_anchor_entropy_this_step = None
        if self.use_paec and not self.paec_h0_ready:
            if self.config.use_dynamic_bsz:
                anchor_max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                anchor_micro_batches, _ = prepare_dynamic_batch(data, max_token_len=anchor_max_token_len)
            else:
                anchor_micro_batches = data.split(self.config.ppo_micro_batch_size_per_gpu)

            anchor_num_global, anchor_den_global = self._compute_global_masked_entropy_stats(
                micro_batches=anchor_micro_batches,
                temperature=temperature,
                pad_token_id=pad_token_id,
            )
            if anchor_den_global > 0 and torch.isfinite(anchor_num_global) and torch.isfinite(anchor_den_global):
                anchor_entropy = anchor_num_global / (anchor_den_global + 1e-8)
                if torch.isfinite(anchor_entropy):
                    paec_anchor_entropy_this_step = float(anchor_entropy.detach().item())
                    current_global_step = data.meta_info.get("global_steps")
                    is_new_global_step = (
                        current_global_step is None or current_global_step != self._paec_last_h0_global_step
                    )
                    if is_new_global_step:
                        self.paec_h0_init_entropy_num += paec_anchor_entropy_this_step
                        self.paec_h0_init_entropy_den += 1.0
                        self.paec_h0_init_steps_collected += 1
                        self._paec_last_h0_global_step = current_global_step
                        self.paec_h0 = self.paec_h0_init_entropy_num / self.paec_h0_init_entropy_den
                        if self.paec_h0_init_steps_collected >= self.paec_h0_init_steps:
                            self.paec_h0_ready = True

        # SIREN's self-anchor is exactly the selective entropy of the initial
        # pre-update policy (paper Eq. 10-11), so it is captured once.
        siren_anchor_entropy_this_step = None
        if self.use_siren and self.siren_anchor is None:
            if self.config.use_dynamic_bsz:
                anchor_max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                anchor_micro_batches, _ = prepare_dynamic_batch(data, max_token_len=anchor_max_token_len)
            else:
                anchor_micro_batches = data.split(self.config.ppo_micro_batch_size_per_gpu)

            anchor_num_global, anchor_den_global = self._compute_global_masked_entropy_stats(
                micro_batches=anchor_micro_batches,
                temperature=temperature,
                pad_token_id=pad_token_id,
            )
            if anchor_den_global > 0 and torch.isfinite(anchor_num_global) and torch.isfinite(anchor_den_global):
                anchor_entropy = anchor_num_global / (anchor_den_global + 1e-8)
                if torch.isfinite(anchor_entropy):
                    self.siren_anchor = float(anchor_entropy.detach().item())
                    siren_anchor_entropy_this_step = self.siren_anchor

        on_policy = len(mini_batches) == 1 and self.config.ppo_epochs == 1

        metrics = {
            "actor/pg_loss": 0.0,
            "actor/kl_loss": 0.0,
        }

        batch_entropy_num_global = None
        batch_entropy_den_global = None

        for ppo_epoch in range(self.config.ppo_epochs):
            for batch_idx, mini_batch in enumerate(mini_batches):
                if self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = prepare_dynamic_batch(mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = (
                        self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    )
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                self.actor_optimizer.zero_grad()

                entropy_coeff = float(self.config.entropy_coeff)
                if self.use_paec:
                    entropy_reg_coeff = self.paec_alpha
                elif self.use_siren:
                    # SIREN minimizes anchor MSE; it does not also maximize H.
                    entropy_reg_coeff = 0.0
                else:
                    entropy_reg_coeff = entropy_coeff
                calculate_entropy = (
                    self.config.calculate_entropy
                    or (entropy_reg_coeff != 0)
                    or self.use_paec
                    or self.use_siren
                )
                use_global_masked_entropy = self.use_paec or self.use_siren or (
                    entropy_reg_coeff != 0
                    and self.use_peak_prob_p_mask
                    and self.use_position_sensitive_soft_mask
                )

                global_entropy_num = None
                global_entropy_den = None
                global_weighted_entropy = None
                global_entropy_penalty = None
                global_entropy_num_grad_coeff = None
                if calculate_entropy and use_global_masked_entropy:
                    global_entropy_num, global_entropy_den = self._compute_global_masked_entropy_stats(
                        micro_batches=micro_batches,
                        temperature=temperature,
                        pad_token_id=pad_token_id,
                    )
                    if global_entropy_den > 0 and torch.isfinite(global_entropy_num) and torch.isfinite(
                        global_entropy_den
                    ):
                        global_weighted_entropy = global_entropy_num / (global_entropy_den + 1e-8)
                        entropy_objective_grad = global_weighted_entropy.new_tensor(-entropy_reg_coeff)
                        global_entropy_penalty = global_weighted_entropy.new_zeros(())
                        if self.use_siren and self.siren_anchor is not None:
                            global_entropy_penalty, entropy_objective_grad = compute_siren_anchor_penalty(
                                entropy=global_weighted_entropy,
                                anchor=self.siren_anchor,
                                coefficient=self.siren_entropy_coeff,
                            )
                        elif self.use_paec and self.paec_h0_ready and self.paec_h0 is not None:
                            h_anchor = global_weighted_entropy.new_tensor(self.paec_h0)
                            entropy_gap = torch.clamp(h_anchor - global_weighted_entropy, min=0.0)
                            global_entropy_penalty = self.paec_beta * torch.square(entropy_gap)
                            entropy_objective_grad -= 2.0 * self.paec_beta * entropy_gap

                        # FSDP/DDP averages gradients over ranks. Multiplying by
                        # world size converts the local numerator gradients back
                        # into the gradient of the global N / D objective.
                        dp_world_size = (
                            torch.distributed.get_world_size()
                            if torch.distributed.is_available() and torch.distributed.is_initialized()
                            else 1
                        )
                        global_entropy_num_grad_coeff = (
                            entropy_objective_grad / (global_entropy_den + 1e-8) * dp_world_size
                        ).detach()

                        if (self.use_paec or self.use_siren) and ppo_epoch == 0:
                            if batch_entropy_num_global is None:
                                batch_entropy_num_global = torch.zeros_like(global_entropy_num)
                                batch_entropy_den_global = torch.zeros_like(global_entropy_den)
                            batch_entropy_num_global += global_entropy_num
                            batch_entropy_den_global += global_entropy_den

                for micro_batch in micro_batches:
                    micro_batch = micro_batch.to(get_device_id())
                    micro_batch_metrics = {}
                    model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch, "pad_token_id": pad_token_id}
                    response_mask = model_inputs["response_mask"]
                    old_log_prob = model_inputs["old_log_probs"]
                    advantages = model_inputs["advantages"]

                    loss_agg_mode = self.config.loss_agg_mode

                    if self.config.use_dynamic_bsz:
                        loss_scale_factor = response_mask.shape[0] / self.config.ppo_mini_batch_size
                    else:
                        loss_scale_factor = 1 / self.gradient_accumulation

                    # all return: (bsz, response_length)
                    outputs = self._forward_micro_batch(
                        model_inputs, temperature=temperature, calculate_entropy=calculate_entropy
                    )
                    log_prob = outputs["log_probs"]
                    entropy = outputs["entropys"] if calculate_entropy else None
                    sample_prob_topp = outputs.get("sample_probs_topp", None) if calculate_entropy else None
                    top1_prob_full = outputs.get("top1_probs_full", None) if calculate_entropy else None
                    top2_prob_full = outputs.get("top2_probs_full", None) if calculate_entropy else None
                    core_vocab_size = outputs.get("core_vocab_sizes", None) if calculate_entropy else None

                    # for fully_async_policy
                    if hasattr(self.config, "use_rollout_log_probs") and self.config.use_rollout_log_probs:
                        old_log_prob = model_inputs["old_log_probs"]
                    else:
                        if on_policy:
                            old_log_prob = log_prob.detach()
                        else:
                            old_log_prob = model_inputs["old_log_probs"]

                    loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
                    # vanilla -> verl.trainer.ppo.core_algos.compute_policy_loss_vanilla

                    # Extract pre-computed rollout correction weights if present
                    # Weights are computed centrally in trainer and added when algorithm.rollout_is=True
                    rollout_is_weights = model_inputs.get("rollout_is_weights", None)

                    # gpg -> verl.trainer.ppo.core_algos.compute_policy_loss_gpg
                    # clip_cov -> verl.trainer.ppo.core_algos.compute_policy_loss_clip_cov
                    policy_loss_fn = get_policy_loss_fn(loss_mode)

                    # Compute policy loss (any function is expected to return 2 values)
                    pg_loss, pg_metrics = policy_loss_fn(
                        old_log_prob=old_log_prob,
                        log_prob=log_prob,
                        advantages=advantages,
                        response_mask=response_mask,
                        loss_agg_mode=loss_agg_mode,
                        config=self.config,
                        rollout_is_weights=rollout_is_weights,
                    )
                    micro_batch_metrics.update(pg_metrics)

                    # Skip if using bypass_mode loss (metrics already computed in pg_metrics)
                    rollout_log_prob = model_inputs.get("rollout_log_probs", None)
                    if loss_mode != "bypass_mode" and rollout_log_prob is not None:
                        # Compute metrics using CURRENT policy π_θ vs π_rollout
                        # Tracks evolving off-policy gap as π_θ updates during mini-batch training
                        from verl.trainer.ppo.rollout_corr_helper import compute_rollout_corr_metrics_from_logprobs

                        rollout_corr_metrics = compute_rollout_corr_metrics_from_logprobs(
                            log_prob=log_prob,
                            rollout_log_prob=rollout_log_prob,
                            response_mask=response_mask,
                        )
                        micro_batch_metrics.update(rollout_corr_metrics)

                    policy_loss = pg_loss
                    if calculate_entropy and entropy is not None:
                        entropy_agg = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
                        micro_batch_metrics["actor/entropy"] = entropy_agg.detach().item()

                        weighted_entropy = entropy_agg
                        entropy_num = torch.sum(entropy * response_mask)
                        entropy_den = torch.sum(response_mask)
                        soft_mask = None
                        score = None
                        tau = None
                        s1_prime = None
                        s2 = None
                        delta = None
                        if self.use_siren:
                            soft_mask, tau = compute_siren_peak_entropy_mask(
                                entropy_topp=entropy,
                                response_mask=response_mask,
                                quantile=self.siren_mask_quantile,
                            )
                            entropy_num = torch.sum(entropy * soft_mask)
                            entropy_den = torch.sum(soft_mask)
                            weighted_entropy = entropy_num / (entropy_den + 1e-8)
                            micro_batch_metrics["actor/siren_mask_mean"] = (
                                torch.sum(soft_mask) / response_mask.sum().clamp_min(1.0)
                            ).detach().item()
                            micro_batch_metrics["actor/siren_quantile_tau_mean"] = (
                                torch.nanmean(tau).detach().item()
                            )
                        elif (
                            self.use_peak_prob_p_mask
                            and self.use_position_sensitive_soft_mask
                            and sample_prob_topp is not None
                            and top1_prob_full is not None
                            and top2_prob_full is not None
                            and core_vocab_size is not None
                        ):
                            soft_mask, score, tau, s1_prime, s2, delta = compute_position_sensitive_soft_mask(
                                entropy_topp=entropy,
                                top1_prob_full=top1_prob_full,
                                top2_prob_full=top2_prob_full,
                                core_vocab_size=core_vocab_size,
                                response_mask=response_mask,
                                beta=self.soft_mask_beta,
                                quantile=self.soft_mask_quantile,
                                sharpness=self.soft_mask_sharpness,
                                mask_mode=self.soft_mask_mode,
                                random_generator=self._get_random_permute_generator(entropy.device),
                            )
                            entropy_num = torch.sum(entropy * soft_mask)
                            entropy_den = torch.sum(soft_mask)
                            weighted_entropy = entropy_num / (entropy_den + 1e-8)

                            micro_batch_metrics["actor/mask_mean"] = (
                                torch.sum(soft_mask) / response_mask.sum().clamp_min(1.0)
                            ).detach().item()
                            micro_batch_metrics["actor/mask_quantile_tau_mean"] = torch.nanmean(tau).detach().item()
                            micro_batch_metrics["actor/s1_prime_mean"] = (
                                torch.sum(s1_prime * response_mask) / response_mask.sum().clamp_min(1.0)
                            ).detach().item()
                            micro_batch_metrics["actor/s2_mean"] = (
                                torch.sum(s2 * response_mask) / response_mask.sum().clamp_min(1.0)
                            ).detach().item()
                            micro_batch_metrics["actor/delta_mean"] = (
                                torch.sum(delta * response_mask) / response_mask.sum().clamp_min(1.0)
                            ).detach().item()
                            micro_batch_metrics["actor/score_mean"] = (
                                torch.sum(score * response_mask) / response_mask.sum().clamp_min(1.0)
                            ).detach().item()

                        paec_anchor_penalty = None
                        if use_global_masked_entropy and global_entropy_num_grad_coeff is not None:
                            # This surrogate has exactly the first-order gradient
                            # of f(N / D), where N and D cover every trajectory
                            # in the PPO mini-batch and D is detached by design.
                            # The later loss_scale_factor is cancelled so that
                            # raw numerator contributions add across micro-batches.
                            policy_loss += (
                                global_entropy_num_grad_coeff.to(entropy_num) * entropy_num
                                / max(float(loss_scale_factor), 1e-12)
                            )
                            weighted_entropy = global_weighted_entropy
                            if self.use_paec:
                                paec_anchor_penalty = global_entropy_penalty
                            elif self.use_siren:
                                paec_anchor_penalty = global_entropy_penalty
                        elif entropy_reg_coeff != 0:
                            # Compatibility fallback for ordinary global entropy
                            # regularization and unsupported actor paths.
                            policy_loss -= weighted_entropy * entropy_reg_coeff

                        micro_batch_metrics["actor/weighted_entropy"] = weighted_entropy.detach().item()
                        micro_batch_metrics["actor/entropy_reg_coeff"] = float(entropy_reg_coeff)

                        if self.use_paec:
                            micro_batch_metrics["actor/paec_anchor_penalty"] = (
                                paec_anchor_penalty.detach().item() if paec_anchor_penalty is not None else 0.0
                            )
                            if self.paec_h0 is not None:
                                h_anchor = weighted_entropy.new_tensor(self.paec_h0)
                                micro_batch_metrics["actor/paec_entropy_gap_to_anchor"] = (
                                    weighted_entropy.detach() - h_anchor.detach()
                                ).item()
                        elif self.use_siren:
                            micro_batch_metrics["actor/siren_anchor_penalty"] = (
                                paec_anchor_penalty.detach().item() if paec_anchor_penalty is not None else 0.0
                            )
                            if self.siren_anchor is not None:
                                h_anchor = weighted_entropy.new_tensor(self.siren_anchor)
                                micro_batch_metrics["actor/siren_entropy_gap_to_anchor"] = (
                                    weighted_entropy.detach() - h_anchor.detach()
                                ).item()

                    if self.config.use_kl_loss:
                        ref_log_prob = model_inputs["ref_log_prob"]
                        # compute kl loss
                        kld = kl_penalty(
                            logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type
                        )
                        kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        metrics["actor/kl_loss"] += kl_loss.detach().item() * loss_scale_factor
                        micro_batch_metrics["actor/kl_coef"] = self.config.kl_loss_coef

                    if self.config.use_dynamic_bsz:
                        # relative to the dynamic bsz
                        loss = policy_loss * loss_scale_factor
                    else:
                        loss = policy_loss * loss_scale_factor
                    if self.scaler is not None:
                        self.scaler.scale(loss).backward()
                    else:
                        loss.backward()

                    metrics["actor/pg_loss"] += pg_loss.detach().item() * loss_scale_factor
                    append_to_dict(metrics, micro_batch_metrics)

                grad_norm = self._optimizer_step()
                mini_batch_metrics = {"actor/grad_norm": grad_norm.detach().item()}

                if self.use_paec:
                    step_metrics = {
                        "actor/paec_alpha": float(self.paec_alpha),
                        "actor/paec_beta": float(self.paec_beta),
                        "actor/paec_h0_ready": float(self.paec_h0_ready),
                        "actor/paec_h0_init_steps_target": float(self.paec_h0_init_steps),
                        "actor/paec_h0_init_steps_collected": float(self.paec_h0_init_steps_collected),
                        "actor/paec_h0_init_entropy_num": float(self.paec_h0_init_entropy_num),
                        "actor/paec_h0_init_entropy_den": float(self.paec_h0_init_entropy_den),
                        "actor/random_permute_mask": float(self.soft_mask_mode == "random_permute"),
                        "actor/random_permute_seed": float(self.random_permute_seed),
                    }
                    if self.paec_h0 is not None:
                        step_metrics["actor/paec_h0"] = float(self.paec_h0)

                    if global_weighted_entropy is not None:
                        step_metrics["actor/paec_entropy_step"] = global_weighted_entropy.detach().item()
                        step_metrics["actor/paec_global_entropy_num"] = global_entropy_num.detach().item()
                        step_metrics["actor/paec_global_entropy_den"] = global_entropy_den.detach().item()
                        if self.paec_h0 is not None:
                            h_anchor_tensor = torch.as_tensor(
                                self.paec_h0,
                                device=global_weighted_entropy.device,
                                dtype=global_weighted_entropy.dtype,
                            )
                            step_metrics["actor/paec_entropy_gap_to_anchor"] = float(
                                (global_weighted_entropy - h_anchor_tensor).detach().item()
                            )

                    step_metrics["actor/paec_h0_ready"] = float(self.paec_h0_ready)
                    step_metrics["actor/paec_h0_init_steps_collected"] = float(self.paec_h0_init_steps_collected)
                    step_metrics["actor/paec_h0_init_entropy_num"] = float(self.paec_h0_init_entropy_num)
                    step_metrics["actor/paec_h0_init_entropy_den"] = float(self.paec_h0_init_entropy_den)
                    if self.paec_h0 is not None:
                        step_metrics["actor/paec_h0"] = float(self.paec_h0)
                    append_to_dict(metrics, step_metrics)

                if self.use_siren:
                    step_metrics = {
                        "actor/siren_entropy_coeff": float(self.siren_entropy_coeff),
                        "actor/siren_mask_quantile": float(self.siren_mask_quantile),
                    }
                    if self.siren_anchor is not None:
                        step_metrics["actor/siren_anchor"] = float(self.siren_anchor)
                    if global_weighted_entropy is not None:
                        step_metrics["actor/siren_entropy_step"] = global_weighted_entropy.detach().item()
                        step_metrics["actor/siren_global_entropy_num"] = global_entropy_num.detach().item()
                        step_metrics["actor/siren_global_entropy_den"] = global_entropy_den.detach().item()
                        if self.siren_anchor is not None:
                            step_metrics["actor/siren_entropy_gap_to_anchor"] = float(
                                global_weighted_entropy.detach().item() - self.siren_anchor
                            )
                    append_to_dict(metrics, step_metrics)

                append_to_dict(metrics, mini_batch_metrics)

        if (self.use_paec or self.use_siren) and batch_entropy_num_global is not None and batch_entropy_den_global is not None:
            if batch_entropy_den_global > 0 and torch.isfinite(batch_entropy_num_global) and torch.isfinite(
                batch_entropy_den_global
            ):
                h_batch = batch_entropy_num_global / (batch_entropy_den_global + 1e-8)
                if torch.isfinite(h_batch):
                    h_batch_val = float(h_batch.detach().item())
                    metric_name = "actor/paec_entropy_batch" if self.use_paec else "actor/siren_entropy_batch"
                    append_to_dict(metrics, {metric_name: h_batch_val})

        if self.use_paec:
            end_metrics = {
                "actor/paec_alpha": float(self.paec_alpha),
                "actor/paec_beta": float(self.paec_beta),
                "actor/paec_h0_ready": float(self.paec_h0_ready),
                "actor/paec_h0_init_steps_target": float(self.paec_h0_init_steps),
                "actor/paec_h0_init_steps_collected": float(self.paec_h0_init_steps_collected),
                "actor/paec_h0_init_entropy_num": float(self.paec_h0_init_entropy_num),
                "actor/paec_h0_init_entropy_den": float(self.paec_h0_init_entropy_den),
                "actor/random_permute_mask": float(self.soft_mask_mode == "random_permute"),
                "actor/random_permute_seed": float(self.random_permute_seed),
            }
            if self.paec_h0 is not None:
                end_metrics["actor/paec_h0"] = float(self.paec_h0)
            if paec_anchor_entropy_this_step is not None:
                end_metrics["actor/paec_anchor_entropy_batch"] = paec_anchor_entropy_this_step
            append_to_dict(metrics, end_metrics)

        if self.use_siren:
            end_metrics = {
                "actor/siren_entropy_coeff": float(self.siren_entropy_coeff),
                "actor/siren_mask_quantile": float(self.siren_mask_quantile),
            }
            if self.siren_anchor is not None:
                end_metrics["actor/siren_anchor"] = float(self.siren_anchor)
            if siren_anchor_entropy_this_step is not None:
                end_metrics["actor/siren_anchor_entropy_batch"] = siren_anchor_entropy_this_step
            append_to_dict(metrics, end_metrics)

        self.actor_optimizer.zero_grad()
        return metrics
