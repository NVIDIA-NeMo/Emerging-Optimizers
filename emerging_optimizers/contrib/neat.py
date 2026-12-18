# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
from collections.abc import Callable
from typing import TYPE_CHECKING, override


if TYPE_CHECKING:
    from typing import overload

import torch
from torch.optim.optimizer import ParamsT

from emerging_optimizers.utils import fnorm, validate_common_hparams


__all__ = ["NEAT"]


class NEAT(torch.optim.Optimizer):
    r"""Nash-Equilibrium Adaptive Training with momentum conflict correction.

    For a gradient :math:`g_t` and the previous momentum :math:`m_{t-1}`, NEAT
    measures conflict as :math:`\max(0, -\cos(g_t, m_{t-1}))` and reduces the
    component of the gradient projected onto that momentum. The corrected
    gradient is then accumulated with an exponential moving average.

    Args:
        params: Iterable of parameters to optimize or dicts defining parameter groups.
        lr: Learning rate.
        beta: Momentum decay.
        weight_decay: Decoupled weight decay coefficient.
        alpha: Conflict correction strength.
    """

    def __init__(
        self,
        params: ParamsT,
        lr: float = 1e-3,
        beta: float = 0.9,
        weight_decay: float = 0.0,
        *,
        alpha: float = 0.25,
    ) -> None:
        validate_common_hparams(lr=lr, momentum=beta, weight_decay=weight_decay)
        if alpha < 0.0:
            raise ValueError(f"Invalid alpha: {alpha}")
        super().__init__(
            params,
            defaults=dict(lr=lr, beta=beta, weight_decay=weight_decay, alpha=alpha),
        )

    if TYPE_CHECKING:

        @overload
        def step(self, closure: None = ...) -> None: ...

        @overload
        def step(self, closure: Callable[[], float]) -> float: ...

    @torch.no_grad()  # type: ignore[misc]
    @override
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        """Performs a single optimization step.

        Args:
            closure: Unsupported; must be ``None``.
        """
        if closure is not None:
            raise ValueError("closure is not supported")

        for group in self.param_groups:
            lr = group["lr"]
            beta = group["beta"]
            weight_decay = group["weight_decay"]
            alpha = group["alpha"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise ValueError("NEAT does not support sparse gradients")

                grad = p.grad.detach()
                state = self.state[p]
                if len(state) == 0:
                    state["momentum"] = torch.zeros_like(p, dtype=torch.float32)
                elif state["momentum"].dtype != torch.float32:
                    state["momentum"] = state["momentum"].float()

                momentum = state["momentum"]
                grad_float = grad.float()
                opponent = momentum

                dot = torch.sum(grad_float * opponent)
                grad_norm = fnorm(grad_float)
                opponent_norm = fnorm(opponent)
                norm_product = grad_norm * opponent_norm
                conflict = torch.clamp(
                    -dot
                    / torch.where(
                        norm_product > 0.0,
                        norm_product,
                        torch.ones_like(norm_product),
                    ),
                    min=0.0,
                )
                opponent_norm_square = opponent_norm.square()
                projection = (
                    dot
                    / torch.where(
                        opponent_norm_square > 0.0,
                        opponent_norm_square,
                        torch.ones_like(opponent_norm_square),
                    )
                    * opponent
                )
                corrected_grad = grad_float - alpha * conflict * projection
                momentum.mul_(beta).add_(corrected_grad, alpha=1.0 - beta)

                if weight_decay != 0.0:
                    p.mul_(1.0 - lr * weight_decay)
                p.add_(momentum, alpha=-lr)

        return None
