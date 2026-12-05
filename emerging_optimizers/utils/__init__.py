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
from typing import Generator, Literal, cast

import torch

from .eig import *


__all__ = ["fp32_matmul_precision", "get_fp32_matmul_precision", "FP32MatmulPrecT", "get_pg_size", "get_pg_rank"]

FP32MatmulPrecT = Literal["highest", "high", "medium"]

_FP32_MATMUL_PREC_STACK: list[FP32MatmulPrecT] = []


def get_fp32_matmul_precision() -> FP32MatmulPrecT:
    """Return the active float32 matmul precision without calling Dynamo-untraceable globals.

    When inside :func:`fp32_matmul_precision`, returns the innermost requested setting.
    Under ``torch.compile`` outside an active context manager, Dynamo cannot trace
    ``torch.get_float32_matmul_precision()`` because it returns a non-Tensor string, so this
    reads ``torch._C._get_cublas_allow_tf32()`` (which Dynamo constant-folds) and returns
    ``"highest"`` when TF32 is disabled or ``"high"`` when TF32 is enabled. Standalone global
    ``"medium"`` shares ``allow_tf32=True`` and cannot be distinguished from ``"high"`` inside a
    compiled graph without an enclosing :func:`fp32_matmul_precision` scope.
    """
    if _FP32_MATMUL_PREC_STACK:
        return _FP32_MATMUL_PREC_STACK[-1]
    if torch.compiler.is_compiling():
        return "high" if torch._C._get_cublas_allow_tf32() else "highest"
    return cast(FP32MatmulPrecT, torch.get_float32_matmul_precision())


@contextmanager
def fp32_matmul_precision(precision: FP32MatmulPrecT = "highest") -> Generator[None, None, None]:
    """Context manager for setting the precision of matmuls.

    Args:
        precision: Precision of matmuls (defaults to "highest")
    """
    _FP32_MATMUL_PREC_STACK.append(precision)
    prev_val: str | None = None
    try:
        # When called inside an already-tracing torch.compile region, avoid reading/mutating the
        # global string setting: Dynamo rejects get_float32_matmul_precision(), and AOTAutograd
        # strips set_float32_matmul_precision() nodes before Inductor lowers aten.mm anyway.
        if not torch.compiler.is_compiling():
            prev_val = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision(precision)
        yield
    finally:
        try:
            if prev_val is not None:
                torch.set_float32_matmul_precision(prev_val)
        finally:
            _FP32_MATMUL_PREC_STACK.pop()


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
