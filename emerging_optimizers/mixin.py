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

from collections.abc import Mapping
from typing import Any, Literal

import torch


WeightDecayT = Literal["decoupled", "independent", "l2", "palm"]


def _validate_common_hparams(
    *,
    lr: float | None = None,
    weight_decay: float | None = None,
    momentum: float | None = None,
    betas: tuple[float, ...] | None = None,
    eps: float | None = None,
    shampoo_beta: float | None = None,
    param_group: Mapping[str, Any] | None = None,
) -> None:
    """Validates common optimizer hyperparameters or a parameter-group dict."""
    if param_group is not None:
        _validate_common_hparams(
            lr=param_group.get("lr"),
            weight_decay=param_group.get("weight_decay"),
            momentum=param_group.get("momentum"),
            betas=param_group.get("betas"),
            eps=param_group.get("eps"),
            shampoo_beta=param_group.get("shampoo_beta"),
        )
        return
    if lr is not None and lr < 0.0:
        raise ValueError(f"Invalid learning rate: {lr}")
    if weight_decay is not None and weight_decay < 0.0:
        raise ValueError(f"Invalid weight_decay value: {weight_decay}")
    if momentum is not None and not 0.0 <= momentum < 1.0:
        raise ValueError(f"Invalid momentum: {momentum}")
    if betas is not None:
        for i, b in enumerate(betas):
            if not 0.0 <= b < 1.0:
                raise ValueError(f"Invalid beta at index {i}: {b}")
    if eps is not None and eps < 0.0:
        raise ValueError(f"Invalid epsilon value: {eps}")
    if shampoo_beta is not None and not 0.0 <= shampoo_beta < 1.0:
        raise ValueError(f"Invalid shampoo_beta: {shampoo_beta}")


class WeightDecayMixin:
    """Mixin for weight decay

    Supports different types of weight decay:

    - "decoupled": weight decay is applied directly to params without changing gradients
    - "independent": similar as decoupled weight decay, but without tying weight decay and learning rate
    - "l2": classic L2 regularization
    - "palm": weight decay is applied directly to params with lr^2 scaling
    """

    @torch.compiler.disable  # type: ignore[untyped-decorator]
    def add_param_group(self, param_group: dict[str, Any]) -> None:
        """Validate common hyperparameters on a newly added parameter group before registering it."""
        if isinstance(param_group, dict):
            _validate_common_hparams(param_group=param_group)
        super().add_param_group(param_group)  # type: ignore[misc]

    def _apply_weight_decay_inplace(
        self,
        p: torch.Tensor,
        grad: torch.Tensor,
        lr: float,
        weight_decay: float,
    ) -> None:
        """Depends on the weight decay option, p or grad will be updated in place"""
        if weight_decay == 0.0:
            return

        weight_decay_method = getattr(self, "weight_decay_method", "l2")
        if weight_decay_method == "decoupled":
            p.add_(p, alpha=(-weight_decay * lr))
        elif weight_decay_method == "independent":
            p.add_(p, alpha=-weight_decay)
        elif weight_decay_method == "l2":
            grad.add_(p, alpha=weight_decay)
        elif weight_decay_method == "palm":
            p.add_(p, alpha=(-(weight_decay * lr * lr)))
        else:
            raise ValueError(f"Invalid weight decay method: {weight_decay_method}")
