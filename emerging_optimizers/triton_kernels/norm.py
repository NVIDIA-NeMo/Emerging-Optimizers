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
# type: ignore

import torch
import triton
import triton.language as tl
from absl import logging


__all__ = ["fnorm"]


_BLOCK = 1024
_FINAL_BLOCK = 256
_MAX_GRID_Y = 65535
_LARGE_NUMEL = 1 << 22
_SINGLE_CHUNK_MAX_LENGTH = 4096
_MAX_PROGRAMS = 1024


@triton.jit
def fnorm_kernel(
    x_ptr,
    out_ptr,
    partial_ptr,
    count_ptr,
    L,
    CHUNK,
    NUM_CHUNKS,
    BLOCK: tl.constexpr,
    FINAL_BLOCK: tl.constexpr,
    SINGLE_CHUNK: tl.constexpr,
):
    pid_b = tl.program_id(axis=0)
    pid_c = tl.program_id(axis=1)

    row_ptr = x_ptr + pid_b.to(tl.int64) * L
    start = pid_c.to(tl.int64) * CHUNK
    end = tl.minimum(start + CHUNK, L)

    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float64)
    for pos in tl.range(start, end, BLOCK):
        idx = pos + offs
        x = tl.load(row_ptr + idx, mask=idx < end, other=0.0).to(tl.float64)
        acc += x * x

    sum_sq = tl.sum(acc, axis=0)
    if SINGLE_CHUNK:
        tl.store(out_ptr + pid_b, tl.sqrt(sum_sq).to(tl.float32))
    else:
        row_partial_ptr = partial_ptr + pid_b.to(tl.int64) * NUM_CHUNKS
        tl.store(row_partial_ptr + pid_c, sum_sq)
        num_arrived = tl.atomic_add(count_ptr + pid_b, 1, sem="acq_rel", scope="gpu")
        if num_arrived == NUM_CHUNKS - 1:
            final_offs = tl.arange(0, FINAL_BLOCK)
            total = tl.zeros((FINAL_BLOCK,), dtype=tl.float64)
            for final_pos in tl.range(0, NUM_CHUNKS, FINAL_BLOCK):
                final_idx = final_pos + final_offs
                total += tl.load(row_partial_ptr + final_idx, mask=final_idx < NUM_CHUNKS, other=0.0)
            tl.store(out_ptr + pid_b, tl.sqrt(tl.sum(total, axis=0)).to(tl.float32))


def _launch_config(batch: int, length: int) -> tuple[int, int]:
    if length <= _SINGLE_CHUNK_MAX_LENGTH:
        return 16, length
    if batch * length < _LARGE_NUMEL:
        return 4, 1024
    return 16, 16384


def _batched_fnorm(
    x: torch.Tensor,
    batch: int,
    length: int,
    num_warps: int | None = None,
    min_chunk: int | None = None,
    max_programs: int = _MAX_PROGRAMS,
) -> torch.Tensor:
    if num_warps is None or min_chunk is None:
        num_warps, min_chunk = _launch_config(batch, length)

    num_chunks = min(triton.cdiv(length, min_chunk), max(1, max_programs // batch), _MAX_GRID_Y)
    chunk = triton.cdiv(triton.cdiv(length, num_chunks), _BLOCK) * _BLOCK
    num_chunks = triton.cdiv(length, chunk)

    out = torch.empty((batch,), dtype=torch.float32, device=x.device)
    if num_chunks == 1:
        partials = count = out
    else:
        partials = torch.empty((batch, num_chunks), dtype=torch.float64, device=x.device)
        count = torch.zeros((batch,), dtype=torch.int32, device=x.device)
    fnorm_kernel[(batch, num_chunks)](
        x,
        out,
        partials,
        count,
        length,
        chunk,
        num_chunks,
        BLOCK=_BLOCK,
        FINAL_BLOCK=_FINAL_BLOCK,
        SINGLE_CHUNK=num_chunks == 1,
        num_warps=num_warps,
    )
    return out


def fnorm(x: torch.Tensor) -> torch.Tensor:
    """Frobenius norm of a float32 tensor, or of each matrix of a 3D batch, accumulated in float64."""
    if x.dtype != torch.float32:
        raise TypeError(f"Input tensor must be float32, got {x.dtype}")
    if x.dim() < 1 or x.dim() > 3:
        raise TypeError(f"Input tensor must be 1D, 2D or 3D (batched 2D), got {x.dim()}D")
    x = x.contiguous()

    # If input is entirely 0 in fp32, zero division can still happen even norm is computed in double.
    # Checking values are expensive, so only check in debug.
    if logging.level_debug() and x.numel() > 0:
        logging.debug("x range [%.3e, %.3e]", x.min(), x.max())

    is_batched = x.dim() == 3
    batch = x.size(0) if is_batched else 1
    length = x[0].numel() if is_batched and batch > 0 else x.numel()
    if batch == 0 or length == 0:
        return x.new_zeros((batch,) if is_batched else ())

    norm = _batched_fnorm(x, batch, length)
    return norm if is_batched else norm.squeeze(0)
