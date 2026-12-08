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
import torch

from emerging_optimizers import triton_kernels


__all__ = ["fnorm"]


def fnorm(x: torch.Tensor, batched: bool = False) -> torch.Tensor:
    """Frobenius norm of a float32 tensor, or of each matrix of a 3D batch if ``batched``, accumulated in float64."""
    if x.dtype != torch.float32:
        raise TypeError(f"Input tensor must be float32, got {x.dtype}")
    if batched and x.dim() != 3:
        raise TypeError(f"Batched input tensor must be 3D, got {x.dim()}D")
    if x.is_cuda and triton_kernels.HAS_TRITON_340:  # type: ignore[attr-defined]
        x = x.contiguous()
        batch = x.size(0) if batched else 1
        length = x[0].numel() if batched else x.numel()
        norm: torch.Tensor = triton_kernels.batched_fnorm(x, batch, length)  # type: ignore[attr-defined]
        return norm if batched else norm.squeeze(0)
    dim = (-2, -1) if batched else None
    return torch.linalg.vector_norm(x, dim=dim, dtype=torch.float64).float()
