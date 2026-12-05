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
from itertools import chain, cycle, islice, repeat
from typing import Any, Iterator, Literal, Sequence

import torch
from absl import logging

from emerging_optimizers import triton_kernels
from emerging_optimizers.utils import get_fp32_matmul_precision, get_pg_size


__all__ = ["newton_schulz", "newton_schulz_tp", "NSCoeffT", "get_coefficient_iterator", "CoeffIterMode"]

CoeffIterMode = Literal["cycle", "repeat_last", "repeat_penultimate"]

NSCoeffT = Literal["simple", "quintic", "polar_express", "cans", "aol", "deepseekv4", "custom", "cubic5"]

_COEFFICIENT_SETS = {
    # Values are rounded to closest representable in single precision.
    "simple": [
        (3.4445, -4.7750, 2.0315),
    ],
    "quintic": [
        # optimized for a quintic iteration.
        # Source: https://leloykun.github.io/ponder/muon-opt-coeffs/#how-do-we-optimize-the-coefficients
        # Numbers from: https://github.com/KellerJordan/modded-nanogpt/blob/0674386070ceb4dcd207e1aca747ffcea6c15250/train_gpt_medium.py#L45
        (4.0848, -6.8946, 2.9270),
        (3.9505, -6.3029, 2.6377),
        (3.7418, -5.5913, 2.3037),
        (2.8769, -3.1427, 1.2046),
        (2.8366, -3.0525, 1.2012),
    ],
    "polar_express": [
        # Polar Express iteration from: https://arxiv.org/abs/2505.16932
        # We include PolarExpress' division by 1.01^polynomial_degree (as stated in their Algorithm 1) in the coefficient list.
        # This is a safety factor for numerical stability.
        (8.2051, -22.9019, 16.4607),
        (4.0664, -2.8612, 0.5184),
        (3.9096, -2.8234, 0.5250),
        (3.2856, -2.4153, 0.4853),
        (2.2779, -1.6198, 0.3985),
        (1.8726, -1.2307, 0.3585),
        (1.8564, -1.2132, 0.3568),
        # Guarded copy of the final tuple: (a / 1.01, b / 1.01**3, c / 1.01**5), rounded to 4 decimals.
        # Used for extra iterations before the unguarded final step.
        (1.8564, -1.2132, 0.3568),
        (1.8750, -1.2500, 0.3750),
    ],
    "cans": [
        # CANS from: http://arxiv.org/abs/2506.10935
        # CANS iteration (Remez + adaptive interval) based coefficients.
        # Source (for generating CANS coefficients): https://github.com/GrishKate/accelerating_orthogonalization/blob/main/polynomials.py
        (8.4703, -25.1081, 18.6293),
        (4.1828, -3.1087, 0.5806),
        (3.9619, -2.9541, 0.5630),
        (3.2866, -2.4647, 0.5074),
        (2.2737, -1.6447, 0.4162),
    ],
    "aol": [
        # from https://github.com/thib-s/flash-newton-schulz/blob/main/newton_schulz_triton.py#L511
        (4.0098, -7.0585, 2.4635),
        (3.4585, -5.5479, 2.5959),
        (2.7573, -3.2939, 1.4254),
        (2.7215, -3.0494, 1.3169),
    ],
    "deepseekv4":
    # From DeepSeekV4: https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/resolve/main/DeepSeek_V4.pdf
    [(3.4445, -4.7750, 2.0315)] * 8 + [(2.0, -1.5, 0.5)] * 2,
    "cubic5": [
        # Relaxed cubic Newton-Schulz schedule for Muon.
        # Source: https://arxiv.org/abs/2606.00371
        # The coefficients were optimized for the relaxed singular-value band with
        # an effective BF16 lower bound l0 = 7e-3.  Setting c=0 selects the cubic
        # path in the Newton-Schulz step and avoids the Gram-square matmul.
        (3.3656576, -3.3420992, 0.0),
        (2.5744352, -1.4957376, 0.0),
        (2.5368962, -1.4312570, 0.0),
        (2.4418906, -1.2764040, 0.0),
        (2.2230472, -0.9630650, 0.0),
    ],
}

_COEFFICIENT_ITER_MODES: dict[NSCoeffT, CoeffIterMode] = {
    "polar_express": "repeat_penultimate",
    "cans": "repeat_last",
    "deepseekv4": "repeat_last",
}


def get_coefficient_iterator(
    steps: int,
    coefficient_sets: Sequence[tuple[float, float, float]],
    mode: CoeffIterMode = "cycle",
) -> Iterator[tuple[float, float, float]]:
    """Iterate through coefficient sets with configurable end behavior using itertools.

    Args:
        steps: The number of tuples to yield.
        coefficient_sets: A sequence of (a, b, c) coefficient tuples.
        mode: Iteration mode:
            - "cycle": After the last element, restart from the beginning.
            - "repeat_last": After the last element, keep yielding the last tuple.
            - "repeat_penultimate": Consume the prefix, repeat the penultimate tuple for
              extra steps, and finish with the last tuple. Short schedules truncate the prefix.

    Yields:
        Tuples (a, b, c) from coefficient_sets according to the specified mode.

    Raises:
        ValueError: If coefficient_sets is empty.
        ValueError: If "repeat_penultimate" is used with fewer than two coefficient tuples.
        ValueError: If an invalid mode is provided.
    """
    if not torch.compiler.is_compiling():
        logging.debug("Iterating through %s steps with %s mode.", steps, mode)
        logging.debug("Coefficient sets: %s", coefficient_sets)

    if not coefficient_sets:
        raise ValueError("coefficient_sets must be non-empty.")

    base: Iterator[tuple[float, float, float]]
    if mode == "cycle":
        base = cycle(coefficient_sets)
    elif mode == "repeat_last":
        # Chain the original list with an infinite repeat of the last item
        base = chain(coefficient_sets, repeat(coefficient_sets[-1]))
    elif mode == "repeat_penultimate":
        if len(coefficient_sets) < 2:
            raise ValueError("repeat_penultimate requires at least two coefficient tuples.")
        base = chain(
            coefficient_sets[:-2],
            repeat(coefficient_sets[-2], max(0, steps - len(coefficient_sets) + 1)),
            coefficient_sets[-1:],
        )
    else:
        raise ValueError(f"Invalid mode: {mode}. Expected 'cycle', 'repeat_last', or 'repeat_penultimate'.")

    # Materialize as a tuple iterator so torch.compile can unroll the short schedule instead of
    # skipping newton_schulz on C-implemented itertools.islice.__iter__.
    return iter(tuple(islice(base, steps)))


def distributed_normalize_p2(
    x: torch.Tensor, eps: float, group: torch.distributed.ProcessGroup, normalize_in_double: bool = False
) -> torch.Tensor:
    """Normalize a tensor by its distributed Frobenius norm.

    When ``normalize_in_double`` is set, the squared sum is accumulated in float64 so that tiny
    entries do not underflow to zero when squared in float32.
    """
    x_sq = x.double() if normalize_in_double else x
    x_sq_sum = (x_sq * x_sq).sum()
    torch.distributed.all_reduce(x_sq_sum, op=torch.distributed.ReduceOp.SUM, group=group)
    norm = torch.sqrt(x_sq_sum).to(x.dtype)
    if not normalize_in_double:
        norm.clamp_min_(eps)
    return x / norm


def newton_schulz(
    x: torch.Tensor,
    steps: int,
    coefficient_type: NSCoeffT = "quintic",
    custom_coefficient_sets: list[tuple[float, float, float]] | None = None,
    eps: float = 1e-15,
    transpose: bool | None = None,
    tp_group: torch.distributed.ProcessGroup | None = None,
    use_syrk: bool = False,
    normalize_in_double: bool = False,
) -> torch.Tensor:
    """Use Newton-Schulz iteration to compute the zeroth power / orthogonalization of x.

    Newton-Schulz iteration to compute the zeroth power / orthogonalization of x. We opt to use a
    quintic iteration whose coefficients are selected to maximize the slope at zero and minimize variance.
    For the purpose of minimizing steps, it turns out to be empirically effective to keep increasing the
    slope at zero even beyond the point where the iteration no longer converges all the way to one everywhere
    on the interval. This iteration therefore does not produce :math:`UV^T` but rather something like :math:`US'V^T`
    where :math:`S'` is diagonal with noisy values around 1, which turns out not to hurt model performance
    at all relative to :math:`UV^T`, where :math:`USV^T = G` is the SVD.


    Parameter ``coefficient_type`` can be one of the following
      - "simple": Default coefficient set.
      - "quintic": Quintic iteration with optimized coefficients.
      - "polar_express": Polar Express iteration with optimized coefficients.
      - "cans": CANS iteration with Remez + adaptive interval coefficients.
      - "aol": AOL coefficient set.
      - "deepseekv4": DeepSeekV4 coefficient set.
      - "cubic5": Relaxed cubic five-step schedule.
      - "custom": Custom coefficient sets.

    Arguments:
        x: The tensor to be orthogonalized. Must be 2D ``(M, N)`` or 3D ``(B, M, N)`` (batched).
        steps: Number of Newton-Schulz iterations.
        coefficient_type: Type of coefficient set to use for the Newton-Schulz iteration.
        custom_coefficient_sets: Custom coefficient sets to use for the Newton-Schulz iteration.
        eps: Small constant to avoid division by zero.
        transpose: Whether to transpose the tensor to perform whitening on the smaller dimension.
            If None, will be determined based on the size of the tensor.
        tp_group: The process group for communication if input is distributed.
        use_syrk: Whether to use the Triton kernel for the Newton-Schulz iteration.
        normalize_in_double: Whether to reduce the Frobenius norm in float64. This keeps the squared
            sum out of float32 underflow for inputs with very small entries, at the cost of a float64
            reduction. Without customized kernels, manually handle scaling without triggering a device to host
            sync are usually more expensive than using double.

    Returns:
        The orthogonalization of x.
    """
    if x.ndim < 2 or x.ndim > 3:
        raise TypeError(f"Input tensor x must be 2d or 3d (batched 2d), got {x.ndim}d")
    if x.dtype != torch.float32:
        raise TypeError(f"Input tensor x must be in float32, got {x.dtype}")

    # transpose tensor to perform whitening on the smaller dimension
    if transpose is None:
        transpose = x.size(-2) > x.size(-1)
    if transpose:
        x = x.mT

    # Ensure spectral norm is at most 1 by normalizing with the Frobenius norm. Reducing in float64
    # (``normalize_in_double``) keeps the squared sum out of float32 underflow for tiny-norm inputs.
    if tp_group is not None:
        X = distributed_normalize_p2(x, eps, tp_group, normalize_in_double)
    else:
        if not normalize_in_double:
            X = torch.nn.functional.normalize(x, p=2, dim=(-2, -1), eps=eps)  # type: ignore[arg-type]
        else:
            # eps is ignored when normalize in double so that zero division can happen if norm is exact 0.
            # However, if norm is 0 in double precision, it means the entire input is 0, which usually
            # suggests something wrong has happened in training. So we don't guard it here.
            norm = torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True, dtype=torch.float64).to(x.dtype)
            X = x / norm

    if coefficient_type in _COEFFICIENT_SETS:
        coefficient_sets = _COEFFICIENT_SETS[coefficient_type]
    elif coefficient_type == "custom":
        if custom_coefficient_sets is None:
            raise ValueError("custom_coefficient_sets must be provided when coefficient_type is 'custom'.")
        coefficient_sets = custom_coefficient_sets
    else:
        raise ValueError(f"Invalid coefficient type: {coefficient_type}")

    if coefficient_type == "cubic5" and steps != len(coefficient_sets):
        raise ValueError(
            f"cubic5 is a fixed {len(coefficient_sets)}-step schedule; got steps={steps}. "
            "Use steps=5, or pass explicit custom coefficients."
        )

    iter_mode = _COEFFICIENT_ITER_MODES.get(coefficient_type, "cycle")
    coeff_iter = get_coefficient_iterator(steps, coefficient_sets, mode=iter_mode)

    ns_step_fn = newton_schulz_step if X.ndim == 2 else batched_newton_schulz_step
    # Perform the NS iterations
    if get_fp32_matmul_precision() == "medium":
        # PyTorch doesn't really have FP32 I/O BF16 compute kernels for precision "medium"
        # We explicitly convert to BF16 and back to FP32.
        # NOTE: There is a small difference to calling FP32 I/O BF16 compute kernels because the final result
        # is converted to BF16 before converting back to FP32. The rest should be the same as long as epilogue
        # is always in FP32.
        if use_syrk:
            if X.size(-1) % 8 != 0 or X.size(-2) % 8 != 0:
                if not torch.compiler.is_compiling():
                    logging.log_first_n(
                        logging.ERROR,
                        "[SYRK-SKIP] skipping SYRK for shape %s because GEMM M or N is not 16-byte "
                        "aligned, which is incompatible with TMA.",
                        8,
                        tuple(X.shape),
                    )
            else:
                ns_step_fn = newton_schulz_step_tsyrk if X.ndim == 2 else batched_newton_schulz_step_tsyrk
        X = X.to(torch.bfloat16)
        if not torch.compiler.is_compiling():
            logging.log_first_n(logging.INFO, "Using BF16 I/O kernels for Newton-Schulz iteration.", 1)

    for a, b, c in coeff_iter:
        X = ns_step_fn(X, a, b, c, tp_group=tp_group)

    # Convert back to FP32. This is a noop if X is already in FP32.
    X = X.to(torch.float32)

    # undo transpose if necessary
    if transpose:
        X = X.mT
    return X


def newton_schulz_tp(
    x: torch.Tensor,
    steps: int,
    coefficient_type: NSCoeffT,
    tp_group: torch.distributed.ProcessGroup,
    partition_dim: int | None = None,
    tp_mode: Literal["duplicated", "distributed"] = "duplicated",
    use_syrk: bool = False,
) -> torch.Tensor:
    """Tensor Parallel Newton-Schulz iteration.

    This function uses partition_dim to determine along which dimension the input tensor is sharded. Transpose is
    set based on the partition_dim. If partition_dim is None, the input tensor is not sharded and the function will
    fall back to the non-TP path. It also falls back to the non-TP path if tp_group has size 1.

    Warning:
        If partition_dim is the smaller dim of the input tensor, `distributed` mode will run Newton-Schulz along the
        long dimension which wastes compute.
        Although we reuse the partition_dim name, the default value is None which means no partition instead of -1.

    Note:
        This function is designed to provide tensor parallel support for most common use of Newton-Schulz.
        Many arguments, e.g. custom coefficient sets and custom eps, are not supported.

    ``tp_mode`` can be one of the following:
        - "duplicated": The input tensor is duplicated and orthogonalized on each rank.
        - "distributed": The input tensor is partitioned along the partition_dim and orthogonalized on each rank.

    Args:
        x: The tensor to be orthogonalized. Must has partition_dim and tensor_model_parallel set by TransformerEngine.
        steps: Number of Newton-Schulz iterations.
        coefficient_type: Type of coefficient set to use for the Newton-Schulz iteration.
        partition_dim: The dimension to partition the tensor.
        tp_group: The process group for communication if input is distributed.
        tp_mode: The mode to use for the Newton-Schulz iteration.
        use_syrk: Whether to use the Triton SYRK kernel for the Newton-Schulz iteration. Forwarded to the
            underlying ``newton_schulz`` in every path (non-TP fallback, ``duplicated``, ``distributed``); it only
            takes effect when the fp32 matmul precision is ``"medium"`` (see ``newton_schulz``).
            Falls back to GEMM when either matrix dimension is not a multiple of 8.
    """
    if partition_dim is not None:
        if tp_mode not in ("duplicated", "distributed"):
            raise ValueError(f"Invalid tp_mode: {tp_mode}")
        if tp_mode == "distributed" and partition_dim not in (0, 1):
            raise ValueError(f"Invalid partition_dim: {partition_dim}")

    tp_size = get_pg_size(tp_group)
    if partition_dim is None or tp_size == 1:
        # Fallback path for non TP params.
        return newton_schulz(x, steps, coefficient_type, use_syrk=use_syrk)

    kwargs: Any = {
        "steps": steps,
        "coefficient_type": coefficient_type,
        "use_syrk": use_syrk,
    }

    if tp_mode == "duplicated":
        x_shards = [torch.empty_like(x) for _ in range(tp_size)]
        torch.distributed.all_gather(x_shards, x, tp_group)
        global_x = torch.cat(x_shards, dim=partition_dim)

        orthogonalized_x = newton_schulz(global_x, tp_group=None, **kwargs)
        output = orthogonalized_x.chunk(tp_size, dim=partition_dim)[tp_group.rank()]
    else:
        output = newton_schulz(x, **kwargs, transpose=partition_dim == 0, tp_group=tp_group)

    return output


def newton_schulz_step(
    X: torch.Tensor, a: float, b: float, c: float, tp_group: torch.distributed.ProcessGroup | None = None
) -> torch.Tensor:
    """Perform a single Newton-Schulz iteration step.

    This function performs a single Newton-Schulz iteration step. It supports distributed input that's sharded
    along the smaller (orthogonalize) dimension.

    Warning:
        If distributed, this function doesn't have the information to verify that X is sharded along the smaller
        (orthogonalize) dimension. It is user's responsibility to ensure that X is sharded correctly.

    Arguments:
        X: The tensor to be orthogonalized.
        a: The a coefficient.
        b: The b coefficient.
        c: The c coefficient.
        tp_group: The process group to use for the all-reduce.

    Returns:
        The orthogonalization of X.
    """
    A = X @ X.mT
    if tp_group is not None:
        A = A.to(torch.float32)
        torch.distributed.all_reduce(A, op=torch.distributed.ReduceOp.SUM, group=tp_group)
        A = A.to(X.dtype)
    if c != 0.0:
        B = torch.addmm(A, A, A, alpha=c, beta=b)
        X = torch.addmm(X, B, X, alpha=1.0, beta=a)
    else:
        X = torch.addmm(X, A, X, alpha=b, beta=a)
    return X


def batched_newton_schulz_step(
    X: torch.Tensor, a: float, b: float, c: float, tp_group: torch.distributed.ProcessGroup | None = None
) -> torch.Tensor:
    """Perform a single Newton-Schulz iteration step on a batched (3d) input.

    Equivalent to :func:`newton_schulz_step` but accepts ``X`` of shape ``(B, M, N)`` and applies the
    iteration independently to each batch element via :func:`torch.baddbmm`.

    Note:
        This standalone function is created for 3d because :func:`torch.baddbmm` may not select the same kernel for
        2d input as :func:`torch.addmm`, which may cause mismatches.

    Arguments:
        X: The batched tensor to be orthogonalized, shape ``(B, M, N)``.
        a: The a coefficient.
        b: The b coefficient.
        c: The c coefficient.
        tp_group: The process group to use for the all-reduce.

    Returns:
        The orthogonalization of X, same shape as input.
    """
    A = X @ X.mT
    if tp_group is not None:
        A = A.to(torch.float32)
        torch.distributed.all_reduce(A, op=torch.distributed.ReduceOp.SUM, group=tp_group)
        A = A.to(X.dtype)
    if c != 0.0:
        B = torch.baddbmm(A, A, A, alpha=c, beta=b)
        X = torch.baddbmm(X, B, X, alpha=1.0, beta=a)
    else:
        X = torch.baddbmm(X, A, X, alpha=b, beta=a)
    return X


def newton_schulz_step_tsyrk(
    X: torch.Tensor, a: float, b: float, c: float, tp_group: torch.distributed.ProcessGroup | None = None
) -> torch.Tensor:
    """Perform a single Newton-Schulz iteration step.

    This function performs a single Newton-Schulz iteration step using the Triton kernel for extended syrk.

    Arguments:
        X: The tensor to be orthogonalized. Must be bfloat16.
        a: The a coefficient.
        b: The b coefficient.
        c: The c coefficient.
        tp_group: The process group to use for the all-reduce.

    Returns:
        The orthogonalization of X.
    """
    assert triton_kernels.HAS_TRITON_340, (  # type: ignore[attr-defined]
        "Triton version doesn't support tensor descriptor API. Minimum required version is 3.4.0."
    )
    A = triton_kernels.tsyrk_ex(X)  # type: ignore[attr-defined]
    if tp_group is not None:
        A = A.to(torch.float32)
        torch.distributed.all_reduce(A, op=torch.distributed.ReduceOp.SUM, group=tp_group)
        A = A.to(X.dtype)
    if c != 0.0:
        B = triton_kernels.tsyrk_ex(A, A, alpha=c, beta=b)  # type: ignore[attr-defined]
        X = torch.addmm(X, B, X, alpha=1.0, beta=a)
    else:
        X = torch.addmm(X, A, X, alpha=b, beta=a)
    return X


def batched_newton_schulz_step_tsyrk(
    X: torch.Tensor, a: float, b: float, c: float, tp_group: torch.distributed.ProcessGroup | None = None
) -> torch.Tensor:
    """Perform a single Newton-Schulz iteration step on a batched (3d) input using the batched SYRK kernel.

    Equivalent to :func:`batched_newton_schulz_step` but computes the two symmetric products
    (``X @ X.mT`` and ``A @ A``, since ``A`` is symmetric) with the batched Triton SYRK kernel,
    which only computes the lower triangle and mirrors it. The final ``B @ X`` product is a general
    matmul and stays on :func:`torch.baddbmm`.

    Arguments:
        X: The batched tensor to be orthogonalized, shape ``(B, M, N)``. Must be bfloat16.
        a: The a coefficient.
        b: The b coefficient.
        c: The c coefficient.
        tp_group: The process group to use for the all-reduce.

    Returns:
        The orthogonalization of X, same shape as input.
    """
    assert triton_kernels.HAS_TRITON_340, (  # type: ignore[attr-defined]
        "Triton version doesn't support tensor descriptor API. Minimum required version is 3.4.0."
    )
    A = triton_kernels.batched_tsyrk_ex(X)  # type: ignore[attr-defined]
    if tp_group is not None:
        A = A.to(torch.float32)
        torch.distributed.all_reduce(A, op=torch.distributed.ReduceOp.SUM, group=tp_group)
        A = A.to(X.dtype)
    if c != 0.0:
        B = triton_kernels.batched_tsyrk_ex(A, A, alpha=c, beta=b)  # type: ignore[attr-defined]
        X = torch.baddbmm(X, B, X, alpha=1.0, beta=a)
    else:
        X = torch.baddbmm(X, A, X, alpha=b, beta=a)
    return X
