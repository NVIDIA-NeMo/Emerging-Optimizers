# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import functools
from typing import Any, ClassVar, override

import torch
from absl import logging
from torch.optim.optimizer import ParamsT

from emerging_optimizers import utils
from emerging_optimizers.mixin import WeightDecayT
from emerging_optimizers.registry import register_optimizer
from emerging_optimizers.scalar_optimizers.base import (
    SingleMomentumOptimizer,
    TwoMomentsOptimizer,
)
from emerging_optimizers.scalar_optimizers.update_functions import (
    _schedulers,
    calculate_laprop_update,
    calculate_lion_update,
    calculate_signum_update,
    calculate_sim_ademamix_update,
)
from emerging_optimizers.utils import validate_common_hparams


__all__ = [
    "LaProp",
    "Lion",
    "Signum",
    "SimplifiedAdEMAMix",
    "SingleMomentumOptimizer",
    "TwoMomentsOptimizer",
]


@register_optimizer("lion")
class Lion(SingleMomentumOptimizer):
    """Lion optimizer (Chen et al., 2023): sign-based update with a single first-moment EMA."""

    def __init__(
        self,
        params: ParamsT,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.01,
        *,
        weight_decay_method: WeightDecayT = "decoupled",
    ) -> None:
        validate_common_hparams(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(
            params,
            defaults=dict(lr=lr, betas=betas, weight_decay=weight_decay),
            update_fn=calculate_lion_update,
            update_kwarg_names=("betas",),
            weight_decay_method=weight_decay_method,
        )


@register_optimizer("signum")
class Signum(SingleMomentumOptimizer):
    """Sign-SGD / Signum optimizer (Bernstein et al., 2018): sign of a bias-corrected single-moment EMA."""

    def __init__(
        self,
        params: ParamsT,
        lr: float = 1e-3,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
        *,
        correct_bias: bool = True,
        nesterov: bool = False,
        use_shape_scaling: bool = False,
        weight_decay_method: WeightDecayT = "decoupled",
    ) -> None:
        validate_common_hparams(lr=lr, momentum=momentum, weight_decay=weight_decay)
        super().__init__(
            params,
            defaults=dict(
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay,
                correct_bias=correct_bias,
                nesterov=nesterov,
                use_shape_scaling=use_shape_scaling,
            ),
            update_fn=calculate_signum_update,
            update_kwarg_names=("momentum", "correct_bias", "nesterov", "use_shape_scaling"),
            weight_decay_method=weight_decay_method,
        )


@register_optimizer("laprop")
class LaProp(TwoMomentsOptimizer):
    """LaProp optimizer (Ziyin et al., 2020): Adam with the gradient normalized before the first-moment update."""

    def __init__(
        self,
        params: ParamsT,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        *,
        correct_bias: bool = True,
        frob_normalize: bool = False,
        weight_decay_method: WeightDecayT = "decoupled",
    ) -> None:
        validate_common_hparams(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        if frob_normalize and weight_decay != 0.0:
            logging.error("LaProp with frob_normalize=True is intended to be used with weight_decay=0.0.")
        self.frob_normalize = frob_normalize
        super().__init__(
            params,
            defaults=dict(
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                correct_bias=correct_bias,
            ),
            update_fn=calculate_laprop_update,
            update_kwarg_names=("betas", "eps", "correct_bias"),
            weight_decay_method=weight_decay_method,
        )

    @override
    def pre_step_inplace(self, p: torch.Tensor, group: dict) -> Any:
        return utils.fnorm(p.data.float()) if self.frob_normalize else None

    @override
    def post_step_inplace(self, p: torch.Tensor, group: dict, ctx: Any) -> None:
        if self.frob_normalize:
            pre_norm = ctx
            p.data.mul_(pre_norm / utils.fnorm(p.data.float()).clamp_min(group["eps"]))


@register_optimizer("sim_ademamix")
class SimplifiedAdEMAMix(TwoMomentsOptimizer):
    """Simplified AdEMAMix: two-buffer variant mixing alpha-scaled current gradient into a theory-style first-moment EMA.

    Besides the two moment buffers, each parameter keeps a scalar ``exp_avg_weight_sum``, the total weight that
    ``exp_avg`` assigns to past gradients. It is the exact first moment bias correction when ``beta_fast`` is warmed
    up with ``num_beta_fast_warmup_steps``.
    """

    state_keys: ClassVar[tuple[str, ...]] = ("exp_avg", "exp_avg_sq", "exp_avg_weight_sum")

    def __init__(
        self,
        params: ParamsT,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9999, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        *,
        correct_bias: bool = True,
        num_beta_fast_warmup_steps: int | None = None,
        min_beta_fast: float = 0.9,
        alpha: float = 2.0,
        weight_decay_method: WeightDecayT = "decoupled",
    ) -> None:
        validate_common_hparams(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        if not 0.0 <= min_beta_fast < 1.0:
            raise ValueError(f"Invalid min_beta_fast: {min_beta_fast}")
        if num_beta_fast_warmup_steps is not None and num_beta_fast_warmup_steps <= 0:
            raise ValueError(f"Invalid num_beta_fast_warmup_steps: {num_beta_fast_warmup_steps}")
        super().__init__(
            params,
            defaults=dict(
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                correct_bias=correct_bias,
                num_beta_fast_warmup_steps=num_beta_fast_warmup_steps,
                min_beta_fast=min_beta_fast,
                alpha=alpha,
            ),
            update_fn=calculate_sim_ademamix_update,
            update_kwarg_names=(
                "betas",
                "eps",
                "correct_bias",
                "num_beta_fast_warmup_steps",
                "min_beta_fast",
                "alpha",
            ),
            weight_decay_method=weight_decay_method,
        )

    @override
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Loads the optimizer state, keeping ``exp_avg_weight_sum`` in fp32.

        ``torch.optim.Optimizer.load_state_dict`` casts floating point state to the parameter dtype, which would
        leave the weight sum of a ``bfloat16`` or ``float16`` parameter in low precision after a resume. The saved
        value is restored as fp32 instead.

        Args:
            state_dict: Optimizer state, as returned by :meth:`state_dict`.
        """
        super().load_state_dict(state_dict)
        saved_state = state_dict["state"]
        for group, saved_group in zip(self.param_groups, state_dict["param_groups"]):
            for p, saved_id in zip(group["params"], saved_group["params"]):
                saved = saved_state.get(saved_id, {}).get("exp_avg_weight_sum")
                if saved is not None:
                    self.state[p]["exp_avg_weight_sum"] = torch.as_tensor(
                        saved, dtype=torch.float32, device=p.device
                    ).clone()

    @torch.no_grad()  # type: ignore[misc]
    @override
    def _init_group(
        self,
        group: dict,
        skip_non_grad_params: bool = True,
    ) -> None:
        """Performs lazy state initialization, including the scalar first moment weight sum.

        Args:
            group: Parameter group dictionary.
            skip_non_grad_params: Whether to skip parameters with no gradients.
        """
        for p in group["params"]:
            if skip_non_grad_params and p.grad is None:
                continue  # pragma: no cover
            state = self.state[p]
            if len(state) == 0:
                state["exp_avg"] = torch.zeros_like(p.data)
                state["exp_avg_sq"] = torch.zeros_like(p.data)
                state["step"] = 0
            if "exp_avg_weight_sum" not in state:
                # Also rebuilds the weight sum for a state saved before it was tracked.
                state["exp_avg_weight_sum"] = torch.tensor(
                    _scheduled_ema_weight_sum(state["step"], group), dtype=torch.float32, device=p.device
                )


def _scheduled_ema_weight_sum(num_steps: int, group: dict) -> float:
    """Returns the total weight a theory-style EMA assigns to past gradients after ``num_steps`` steps.

    Args:
        num_steps: Number of optimizer steps taken so far.
        group: Parameter group dictionary holding the ``beta_fast`` schedule.

    Returns:
        The weight sum :math:`c_t = \\beta_{\\text{fast}, t} c_{t-1} + 1` with :math:`c_0 = 0`.
    """
    return _ema_weight_sum(num_steps, group["betas"][0], group["num_beta_fast_warmup_steps"], group["min_beta_fast"])


@functools.lru_cache(maxsize=128)
def _ema_weight_sum(
    num_steps: int, beta_fast_final: float, num_warmup_steps: int | None, min_beta_fast: float
) -> float:
    """Computes :func:`_scheduled_ema_weight_sum`, cached so parameters sharing a step and schedule reuse it.

    Only the warmup steps are replayed one by one. Once ``beta_fast`` is constant, ``k`` more steps take
    :math:`c` to :math:`\\beta^k c + (1 - \\beta^k) / (1 - \\beta)` in closed form.
    """
    weight_sum = 0.0
    num_replayed = 0
    if num_warmup_steps is not None:
        # The scheduler returns beta_fast_final from step num_warmup_steps on.
        num_replayed = max(0, min(num_steps, num_warmup_steps - 1))
        for step in range(1, num_replayed + 1):
            beta_fast = _schedulers._linear_half_life_warmup_scheduler(
                step, beta_end=beta_fast_final, beta_start=min_beta_fast, num_warmup_steps=num_warmup_steps
            )
            weight_sum = beta_fast * weight_sum + 1.0
    num_constant = num_steps - num_replayed
    if num_constant > 0:
        decay = beta_fast_final**num_constant
        weight_sum = decay * weight_sum + (1.0 - decay) / (1.0 - beta_fast_final)
    return weight_sum
