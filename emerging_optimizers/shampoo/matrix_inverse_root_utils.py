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
from torch import Tensor


__all__ = ["inv_root_from_eigens", "mat_inv_4th_root_via_scaled_cans", "mat_inv_sqrt_via_scaled_cans"]


def mat_inv_sqrt_via_scaled_cans(
    x: Tensor,
    eps: float = 1e-12,
) -> Tensor:
    """Compute inverse square roots with scaled coupled CANS Newton-Schulz.

    CANS polynomial-based inverse-root computation from https://arxiv.org/abs/2506.10935.

    This implementation applies the CANS orthogonalization polynomials to the coupled
    Newton-Schulz iteration for a symmetric positive-definite matrix. It uses a fixed
    ten-step schedule and normalizes with the matrix infinity norm rather than the exact
    spectral norm. The infinity norm is an inexpensive upper bound, but can conservatively
    scale matrices whose rows contain substantial cancellation and consequently slow
    convergence for their smallest eigenvalues.

    The tabulated coefficients fold a 1% spectral safety margin into the polynomial. Starting
    from the unscaled CANS pairs ``(beta, alpha)``, steps zero through eight keep ``beta`` and
    use ``alpha / 1.01``. The final pair additionally absorbs the output normalization and is
    computed as ``(beta / sqrt(1.01), alpha / 1.01**1.5)``. This is algebraically equivalent
    in exact arithmetic to normalizing by ``1.01 * inf_norm`` and applying the original
    coefficients.

    Args:
        x: A 2D symmetric positive-definite FP32 matrix or 3D batch of matrices.
        eps: Lower bound used when normalizing the matrices.

    Returns:
        The approximate inverse square root as an FP32 tensor with the same shape as ``x``.

    Raises:
        TypeError: If ``x`` is not a square FP32 matrix or batch of square FP32 matrices.
        RuntimeError: If the active FP32 matmul precision is ``"medium"``.
    """
    # All constant arithmetic, including the 1.01 safety factor, is folded into these coefficients.
    _CANS_COEFFS = (
        (5.1825037, -5.12683),
        (2.5861208, -0.6415388),
        (2.5673642, -0.6391058),
        (2.52056, -0.6330226),
        (2.4107592, -0.61868155),
        (2.1883347, -0.5893091),
        (1.8595761, -0.5449991),
        (1.5890201, -0.5075812),
        (1.5051655, -0.4957799),
        (1.4925557, -0.49259266),
    )

    if x.dim() not in (2, 3) or x.shape[-2] != x.shape[-1]:
        raise TypeError(f"x must be a square matrix or batch of square matrices, got shape {tuple(x.shape)}")
    if x.dtype != torch.float32:
        raise TypeError(f"x must be in float32, got {x.dtype}")
    if torch.get_float32_matmul_precision() == "medium":
        raise RuntimeError("`medium` (bf16 compute) is insufficient for CANS, use `high` or `highest`")

    is_batched = x.dim() == 3
    if not is_batched:
        x = x.unsqueeze(0)

    inf_norm = torch.linalg.matrix_norm(x, ord=float("inf"), dim=(-2, -1), keepdim=True).clamp_min_(eps)
    y = x / inf_norm

    z = torch.eye(x.shape[-1], device=x.device)
    z = z.expand(x.shape[0], -1, -1)

    p = y
    for beta, alpha in _CANS_COEFFS[:-1]:
        z = torch.baddbmm(z, p, z, beta=beta, alpha=alpha)
        y = torch.baddbmm(y, y, p, beta=beta, alpha=alpha)
        p = z @ y

    beta, alpha = _CANS_COEFFS[-1]
    z = torch.baddbmm(z, p, z, beta=beta, alpha=alpha)

    z.mul_(torch.rsqrt(inf_norm))
    result = (z + z.mT) * 0.5
    return result if is_batched else result.squeeze(0)


def mat_inv_4th_root_via_scaled_cans(
    x: Tensor,
    eps: float = 1e-12,
) -> Tensor:
    """Compute inverse fourth roots with a scaled coupled CANS-style Newton-Schulz schedule.

    Runs the coupled iteration ``Z <- q(M) Z``, ``M <- q(M)^4 M`` with per-step degree-one
    polynomials ``q(m) = beta + alpha * m``, so ``Z`` converges to the inverse fourth root of the
    normalized input. The ten-step schedule was derived by a greedy per-step interval-ratio
    optimization for normalized eigenvalues in ``[1e-7, 1]``.
    Like :func:`mat_inv_sqrt_via_scaled_cans`, it normalizes with the matrix infinity norm rather
    than the exact spectral norm. The infinity norm is an inexpensive upper bound, but can
    conservatively scale matrices whose rows contain substantial cancellation and consequently
    slow convergence for their smallest eigenvalues.

    The tabulated coefficients fold a 1% spectral safety margin into the polynomial. Starting
    from the designed pairs ``(beta, alpha)``, steps zero through eight keep ``beta`` and use
    ``alpha / 1.01``. The final pair additionally absorbs the geometric recentering of the
    residual interval and the margin's share of the output normalization and is computed as
    ``(beta * rho**-0.125 / 1.01**0.25, alpha * rho**-0.125 / 1.01**1.25)`` with ``rho`` the
    final interval ratio. Only the data-dependent ``inf_norm**-0.25`` is applied explicitly.

    Args:
        x: A 2D symmetric positive-definite FP32 matrix or 3D batch of matrices.
        eps: Lower bound used when normalizing the matrices.

    Returns:
        The approximate inverse fourth root as an FP32 tensor with the same shape as ``x``.

    Raises:
        TypeError: If ``x`` is not a square FP32 matrix or batch of square FP32 matrices.
        RuntimeError: If the active FP32 matmul precision is ``"medium"``.
    """
    _CANS_4TH_ROOT_COEFFS = (
        (1.8599552, -1.8054311),
        (1.8535346, -1.7744838),
        (1.8398551, -1.709963),
        (1.8140982, -1.593575),
        (1.7653855, -1.3908052),
        (1.6739717, -1.0661273),
        (1.5188181, -0.65553737),
        (1.342475, -0.35367113),
        (1.2592417, -0.25681123),
        (1.2469802, -0.24699478),
    )

    if x.dim() not in (2, 3) or x.shape[-2] != x.shape[-1]:
        raise TypeError(f"x must be a square matrix or batch of square matrices, got shape {tuple(x.shape)}")
    if x.dtype != torch.float32:
        raise TypeError(f"x must be in float32, got {x.dtype}")
    if torch.get_float32_matmul_precision() == "medium":
        raise RuntimeError("`medium` (bf16 compute) is insufficient for CANS, use `high` or `highest`")

    is_batched = x.dim() == 3
    if not is_batched:
        x = x.unsqueeze(0)

    inf_norm = torch.linalg.matrix_norm(x, ord=float("inf"), dim=(-2, -1), keepdim=True).clamp_min_(eps)
    m = x / inf_norm

    z = torch.eye(x.shape[-1], device=x.device)
    z = z.expand(x.shape[0], -1, -1)

    for beta, alpha in _CANS_4TH_ROOT_COEFFS[:-1]:
        z = torch.baddbmm(z, m, z, beta=beta, alpha=alpha)
        t = alpha * m
        t.diagonal(dim1=-2, dim2=-1).add_(beta)
        s = t @ t
        m = (s @ s) @ m

    beta, alpha = _CANS_4TH_ROOT_COEFFS[-1]
    z = torch.baddbmm(z, m, z, beta=beta, alpha=alpha)

    z = z * inf_norm.pow(-0.25)
    result = (z + z.mT) * 0.5
    return result if is_batched else result.squeeze(0)


def inv_root_from_eigens(
    eigvals: Tensor,
    eigvecs: Tensor,
    p_inv_root: float,
    eps: float,
) -> Tensor:
    """Compute a Tikhonov-regularized inverse root ``A^(-1/p_inv_root)`` from an eigendecomposition.

    For ``A = V diag(w) V^T``, each eigenvalue ``w`` is mapped to ``w^(1/p) / (w^(2/p) + eps^(2/p))``
    with ``p = p_inv_root``. This approaches ``w^(-1/p)`` for ``w >> eps`` and goes to zero for
    ``w << eps``. Negative eigenvalues are clamped to zero first.

    Args:
        eigvals: Eigenvalues of a symmetric positive semi-definite matrix, shape ``(n,)``.
        eigvecs: Corresponding eigenvectors as columns, shape ``(n, n)``, as returned by
            :func:`torch.linalg.eigh`.
        p_inv_root: Inverse root order ``p``.
        eps: Tikhonov regularization scale, in units of the eigenvalues.

    Returns:
        The regularized inverse root, shape ``(n, n)``.
    """
    # Eigh can sometime return negative values for numerical 0; clamping to 0 removes them
    eigvals = eigvals.clamp_min(0)

    # Tikhonov regularization
    exp = 1.0 / p_inv_root
    inv_root_scale = eigvals**exp / (eigvals ** (2 * exp) + eps ** (2 * exp))
    return (eigvecs * inv_root_scale) @ eigvecs.mT
