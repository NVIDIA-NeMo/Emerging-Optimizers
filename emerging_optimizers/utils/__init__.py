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
from contextlib import contextmanager
from typing import Generator, Literal

import torch

from .linalg import *


__all__ = [
    "fp32_matmul_precision",
    "FP32MatmulPrecT",
    "get_pg_size",
    "get_pg_rank",
    "validate_common_hparams",
]

FP32MatmulPrecT = Literal["highest", "high", "medium"]


@contextmanager
def fp32_matmul_precision(precision: FP32MatmulPrecT = "highest") -> Generator[None, None, None]:
    """Context manager for setting the precision of matmuls.

    Args:
        precision: Precision of matmuls (defaults to "highest")
    """
    prev_val = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(prev_val)


def get_pg_size(group: torch.distributed.ProcessGroup | None = None) -> int:
    """Get world size for a distributed group with fallback"""
    if not torch.distributed.is_initialized() or group is None:
        return 1
    return group.size()


def get_pg_rank(group: torch.distributed.ProcessGroup | None = None) -> int:
    """Get rank for a distributed group with fallback"""
    if not torch.distributed.is_initialized() or group is None:
        return 0
    return group.rank()


def validate_common_hparams(
    *,
    lr: float | None = None,
    weight_decay: float | None = None,
    momentum: float | None = None,
    betas: tuple[float, ...] | None = None,
    eps: float | None = None,
    shampoo_beta: float | None = None,
) -> None:
    """Validate common optimizer hyperparameters."""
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
