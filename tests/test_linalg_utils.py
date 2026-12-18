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
from unittest.mock import patch

import torch
from _comparison import assert_close_to_identity, assert_equal
from absl import flags, logging
from absl.testing import absltest, parameterized

from emerging_optimizers import utils
from emerging_optimizers.utils.linalg import (
    conjugate,
    eigh_with_fallback,
    mat_inv_4th_root_via_scaled_cans,
    mat_inv_sqrt_via_scaled_cans,
    orthogonal_iteration,
    sym_inv_root_from_eigens,
)


flags.DEFINE_enum("device", "cpu", ["cpu", "cuda"], "Device to run tests on")
flags.DEFINE_integer("seed", None, "Random seed for reproducible tests")
FLAGS = flags.FLAGS


def setUpModule() -> None:
    if FLAGS.seed is not None:
        logging.info("Setting random seed to %d", FLAGS.seed)
        torch.manual_seed(FLAGS.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(FLAGS.seed)


def _inv_root_reference(a: torch.Tensor, p_inv_root: float, eps: float) -> torch.Tensor:
    u, s, vh = torch.linalg.svd(a)
    return (u * s.clamp_min(eps) ** (-1.0 / p_inv_root)) @ vh


class LinalgUtilsTest(parameterized.TestCase):
    @parameterized.product(
        shape=[(4, 4), (2, 4, 4)],
        fp32_matmul_prec=["high", "highest"],
    )
    def test_mat_inv_sqrt_via_scaled_cans_smoke(
        self,
        shape: tuple[int, ...],
        fp32_matmul_prec: utils.FP32MatmulPrecT,
    ) -> None:
        x = torch.randn(*shape, device=FLAGS.device)
        matrix = x @ x.mT + 0.1 * torch.eye(shape[-1], device=FLAGS.device)
        previous_precision = torch.get_float32_matmul_precision()

        with utils.fp32_matmul_precision(fp32_matmul_prec):
            inverse_root = mat_inv_sqrt_via_scaled_cans(matrix)

        self.assertEqual(inverse_root.shape, matrix.shape)
        self.assertEqual(inverse_root.dtype, torch.float32)
        self.assertEqual(torch.get_float32_matmul_precision(), previous_precision)

    @parameterized.product(shape=[(8, 8), (16, 16), (2, 8, 8), (3, 16, 16)])
    def test_mat_inv_sqrt_via_scaled_cans_accuracy_tridiag_toeplitz(self, shape: tuple[int, ...]) -> None:
        # Generate a symmetric positive-definite tridiagonal Toeplitz matrix, then scale each
        # batched copy by a positive integer to exercise matrices with different norms.
        matrix_size = shape[-1]
        base_matrix = 2.0 * torch.eye(matrix_size, device=FLAGS.device)
        base_matrix.diagonal(offset=1).fill_(0.25)
        base_matrix.diagonal(offset=-1).fill_(0.25)
        if len(shape) == 2:
            matrix = base_matrix
        else:
            batch_scale = torch.arange(
                1,
                shape[0] + 1,
                device=FLAGS.device,
                dtype=base_matrix.dtype,
            ).view(-1, 1, 1)
            matrix = base_matrix.unsqueeze(0) * batch_scale

        inverse_root = mat_inv_sqrt_via_scaled_cans(matrix)
        whitened_matrix = inverse_root @ matrix @ inverse_root
        matrix_root = torch.linalg.inv(inverse_root)
        reconstructed_matrix = matrix_root @ matrix_root

        for whitened_matrix_slice in whitened_matrix.reshape(-1, matrix_size, matrix_size):
            assert_close_to_identity(whitened_matrix_slice, off_diag_atol=2e-4, diag_atol=2e-4)
        torch.testing.assert_close(reconstructed_matrix, matrix, atol=2e-4, rtol=2e-4)

    @parameterized.parameters((4, 3), (2, 2, 4, 4))
    def test_mat_inv_sqrt_via_scaled_cans_rejects_non_square_shape(self, *shape: int) -> None:
        with self.assertRaisesRegex(TypeError, "must be a square matrix"):
            mat_inv_sqrt_via_scaled_cans(torch.ones(shape, device=FLAGS.device))

    def test_mat_inv_sqrt_via_scaled_cans_rejects_non_fp32_tensor(self) -> None:
        with self.assertRaisesRegex(TypeError, "must be in float32"):
            mat_inv_sqrt_via_scaled_cans(torch.eye(4, device=FLAGS.device, dtype=torch.bfloat16))

    def test_mat_inv_sqrt_via_scaled_cans_rejects_medium_fp32_matmul_precision(self) -> None:
        with (
            utils.fp32_matmul_precision("medium"),
            self.assertRaisesRegex(RuntimeError, "`medium`.*insufficient for CANS"),
        ):
            mat_inv_sqrt_via_scaled_cans(torch.eye(4, device=FLAGS.device))

    @parameterized.product(
        shape=[(4, 4), (2, 4, 4)],
        fp32_matmul_prec=["high", "highest"],
    )
    def test_mat_inv_4th_root_via_scaled_cans_smoke(
        self,
        shape: tuple[int, ...],
        fp32_matmul_prec: utils.FP32MatmulPrecT,
    ) -> None:
        x = torch.randn(*shape, device=FLAGS.device)
        matrix = x @ x.mT + 0.1 * torch.eye(shape[-1], device=FLAGS.device)
        previous_precision = torch.get_float32_matmul_precision()

        with utils.fp32_matmul_precision(fp32_matmul_prec):
            inverse_fourth_root = mat_inv_4th_root_via_scaled_cans(matrix)

        self.assertEqual(inverse_fourth_root.shape, matrix.shape)
        self.assertEqual(inverse_fourth_root.dtype, torch.float32)
        self.assertEqual(torch.get_float32_matmul_precision(), previous_precision)

    @parameterized.product(shape=[(8, 8), (16, 16), (2, 8, 8), (3, 16, 16)])
    def test_mat_inv_4th_root_via_scaled_cans_accuracy_tridiag_toeplitz(self, shape: tuple[int, ...]) -> None:
        # Generate a symmetric positive-definite tridiagonal Toeplitz matrix, then scale each
        # batched copy by a positive integer to exercise matrices with different norms.
        matrix_size = shape[-1]
        base_matrix = 2.0 * torch.eye(matrix_size, device=FLAGS.device)
        base_matrix.diagonal(offset=1).fill_(0.25)
        base_matrix.diagonal(offset=-1).fill_(0.25)
        if len(shape) == 2:
            matrix = base_matrix
        else:
            batch_scale = torch.arange(
                1,
                shape[0] + 1,
                device=FLAGS.device,
                dtype=base_matrix.dtype,
            ).view(-1, 1, 1)
            matrix = base_matrix.unsqueeze(0) * batch_scale

        inverse_fourth_root = mat_inv_4th_root_via_scaled_cans(matrix)
        inverse_root = inverse_fourth_root @ inverse_fourth_root
        whitened_matrix = inverse_root @ matrix @ inverse_root

        w, v = torch.linalg.eigh(matrix.double())
        reference = ((v * w.pow(-0.25).unsqueeze(-2)) @ v.mT).float()

        for whitened_matrix_slice in whitened_matrix.reshape(-1, matrix_size, matrix_size):
            assert_close_to_identity(whitened_matrix_slice, off_diag_atol=1e-3, diag_atol=1e-3)
        torch.testing.assert_close(inverse_fourth_root, reference, atol=5e-4, rtol=5e-4)

    def test_mat_inv_4th_root_via_scaled_cans_accuracy_ill_conditioned(self) -> None:
        matrix_size = 32
        q_mat, _ = torch.linalg.qr(torch.randn(matrix_size, matrix_size, device=FLAGS.device, dtype=torch.float64))
        eigenvalues = torch.logspace(0.0, -4.0, matrix_size, device=FLAGS.device, dtype=torch.float64)
        matrix64 = (q_mat * eigenvalues) @ q_mat.mT
        matrix = ((matrix64 + matrix64.mT) * 0.5).float()

        inverse_fourth_root = mat_inv_4th_root_via_scaled_cans(matrix)
        inverse_root = inverse_fourth_root @ inverse_fourth_root
        whitened_matrix = inverse_root @ matrix @ inverse_root

        w, v = torch.linalg.eigh(matrix.double())
        reference = ((v * w.pow(-0.25)) @ v.mT).float()

        assert_close_to_identity(whitened_matrix, off_diag_atol=1.5e-2, diag_atol=1.5e-2)
        torch.testing.assert_close(inverse_fourth_root, reference, atol=5e-3, rtol=5e-3)

    @parameterized.parameters(1.0, 16.0)
    def test_mat_inv_4th_root_via_scaled_cans_scaled_identity(self, scale: float) -> None:
        matrix = scale * torch.eye(16, device=FLAGS.device)

        inverse_fourth_root = mat_inv_4th_root_via_scaled_cans(matrix)

        expected = scale**-0.25 * torch.eye(16, device=FLAGS.device)
        torch.testing.assert_close(inverse_fourth_root, expected, atol=1e-3, rtol=1e-3)

    @parameterized.parameters((4, 3), (2, 2, 4, 4))
    def test_mat_inv_4th_root_via_scaled_cans_rejects_non_square_shape(self, *shape: int) -> None:
        with self.assertRaisesRegex(TypeError, "must be a square matrix"):
            mat_inv_4th_root_via_scaled_cans(torch.ones(shape, device=FLAGS.device))

    def test_mat_inv_4th_root_via_scaled_cans_rejects_non_fp32_tensor(self) -> None:
        with self.assertRaisesRegex(TypeError, "must be in float32"):
            mat_inv_4th_root_via_scaled_cans(torch.eye(4, device=FLAGS.device, dtype=torch.bfloat16))

    def test_mat_inv_4th_root_via_scaled_cans_rejects_medium_fp32_matmul_precision(self) -> None:
        with (
            utils.fp32_matmul_precision("medium"),
            self.assertRaisesRegex(RuntimeError, "`medium`.*insufficient for CANS"),
        ):
            mat_inv_4th_root_via_scaled_cans(torch.eye(4, device=FLAGS.device))

    @parameterized.product(m=[4, 9, 16], p_inv_root=[2, 4])
    def test_sym_inv_root_from_eigens_close_to_svd_reference(self, m: int, p_inv_root: int) -> None:
        x = 2 ** torch.randint(-3, 2, (m, m), device=FLAGS.device, dtype=torch.float)
        factor = x @ x.T + 0.125 * torch.eye(m, device=FLAGS.device)
        with utils.fp32_matmul_precision("highest"):
            eigvals, eigvecs = torch.linalg.eigh(factor)
            inv_root = sym_inv_root_from_eigens(eigvals, eigvecs, p_inv_root, eps=0)

        torch.testing.assert_close(
            inv_root,
            _inv_root_reference(factor, p_inv_root, 0),
            atol=1e-3,
            rtol=1e-3,
        )

    @parameterized.parameters(2, 4)
    def test_sym_inv_root_from_eigens_tikhonov_eps_effect(self, p_inv_root: int) -> None:
        eps = 2.0**-4
        eigvals = torch.ones(7, device=FLAGS.device)
        eigvecs = torch.eye(7, device=FLAGS.device)

        inv_root = sym_inv_root_from_eigens(eigvals, eigvecs, p_inv_root, eps)
        scale = 1 / (1 + eps ** (2 / p_inv_root))

        assert_close_to_identity(inv_root / scale)


# Base class for tests requiring determinism (seeding is handled by setUpModule when --seed is set)
class BaseTestCase(parameterized.TestCase):
    pass


class EigUtilsTest(BaseTestCase):
    def setUp(self) -> None:
        self.device = FLAGS.device

    @parameterized.parameters(  # type: ignore[misc]
        {"N": 4, "power_iter_steps": 1},
        {"N": 8, "power_iter_steps": 2},
        {"N": 16, "power_iter_steps": 3},
    )
    def test_update_eigenbasis_with_QR(self, N: int, power_iter_steps: int) -> None:
        """Tests the update_eigenbasis_with_QR function.

        Args:
            N: Size of the matrices to test
            power_iter_steps: Number of power iteration steps to perform
        """

        # Create test kronecker factor and eigenbasis
        kronecker_factor = torch.randn(N, N, device=self.device)
        # Make it symmetric positive definite
        kronecker_factor = kronecker_factor @ kronecker_factor.T
        # make a random orthonormal matrix
        eigenbasis = torch.randn(N, N, device=self.device)
        eigenbasis = torch.linalg.qr(eigenbasis).Q

        _, Q_new = orthogonal_iteration(
            kronecker_factor=kronecker_factor,
            eigenbasis=eigenbasis,
            power_iter_steps=power_iter_steps,
        )

        # Test 1: Check output shape
        self.assertEqual(Q_new.shape, (N, N))

        # Test 2: Check orthogonality (Q^T Q ≈ I)
        expected_identity = torch.eye(N, dtype=Q_new.dtype, device=self.device)
        torch.testing.assert_close(
            Q_new.t() @ Q_new,
            expected_identity,
            atol=1e-5,
            rtol=1e-5,
            msg="Orthogonalization failed: Q^T Q is not close enough to the identity matrix.",
        )

        # Test 3: Check that Q_new is different from input (power iteration ran)
        self.assertFalse(torch.allclose(Q_new, eigenbasis))

    def test_eigh_with_fallback_descending_order(self) -> None:
        """Tests that eigenvalues are returned in descending order."""
        x = torch.tensor(
            [[4.0, 1.0], [1.0, 2.0]],
            device=self.device,
        )
        eigenvalues, eigenvectors = eigh_with_fallback(x)
        # Eigenvalues should be in descending order
        self.assertTrue(torch.all(eigenvalues[:-1] >= eigenvalues[1:]))

    @parameterized.product(
        shape=[(8, 8), (16, 16), (31, 31)],
        force_double=[True, False],
    )
    def test_eigh_with_fallback_reconstruction_close_to_original(
        self,
        shape: tuple[int, int],
        force_double: bool,
    ) -> None:
        """Tests that eigenvectors @ diag(eigenvalues) @ eigenvectors^T reconstructs the original matrix."""
        a = torch.randint(-8, 10, shape, device=self.device) / 16.0

        # Create symmetric positive semi-definite matrix
        x = a @ a.T

        eigenvalues, eigenvectors = eigh_with_fallback(
            x,
            force_double=force_double,
        )

        self.assertEqual(eigenvalues.dtype, x.dtype)
        self.assertEqual(eigenvectors.dtype, x.dtype)

        # Reconstructing in double precision to avoid precision loss. The goal is to compare
        # output of eigh.
        reconstructed = eigenvectors.double() @ torch.diag(eigenvalues.double()) @ eigenvectors.T.double()
        if not force_double:
            atol, rtol = 1e-4, 1e-4
        else:
            atol, rtol = 1e-6, 1e-6
        torch.testing.assert_close(reconstructed.to(x.dtype), x, atol=atol, rtol=rtol)

    def test_eigh_with_fallback_diagonal_input_smoke(self) -> None:
        """Tests that eigh_with_fallback works correctly with diagonal input."""
        x = torch.randn(4, 4, device=self.device)
        eigenvalues, eigenvectors = eigh_with_fallback(x.diag().diag())
        self.assertEqual(eigenvalues.shape, (4,))
        self.assertEqual(eigenvectors.shape, (4, 4))

    @parameterized.parameters(
        {"shape": (4,)},
        {"shape": (2, 2, 3, 4)},
    )
    def test_conjugate_raises_on_non_2d_or_3d_input(self, shape: tuple[int, ...]) -> None:
        a = torch.randn(shape, device=self.device)
        with self.assertRaisesRegex(TypeError, "must be 2D matrices or 3D batched matrices"):
            conjugate(a, a)

    def test_conjugate_raises_on_dim_mismatch(self):
        a = torch.randn(3, 4, device=self.device)
        b = torch.randn(3, 4, 5, device=self.device)
        with self.assertRaisesRegex(ValueError, "must have the same number of dimensions"):
            conjugate(a, b)

        c = torch.randn(2, 4, 7, device=self.device)
        with self.assertRaisesRegex(ValueError, "must have the same batch dimension"):
            conjugate(b, c)

    def test_conjugate_match_reference(self) -> None:
        x = torch.randn(15, 17, device=self.device)
        a = x @ x.T
        _, p = torch.linalg.eigh(a)

        ref = p.T @ a @ p
        assert_equal(conjugate(a, p), ref)

    @parameterized.product(
        batch=[2, 3, 4],
        size=[(8, 8), (16, 16), (31, 15)],
        diag=[True, False],
    )
    def test_conjugate_batched_matches_loop(self, batch: int, size: tuple, diag: bool) -> None:
        x = torch.randint(-3, 4, (batch, *size), device=self.device, dtype=torch.float)
        a = x @ x.mT
        p = torch.randint(-3, 4, (batch, size[0], size[0]), device=self.device, dtype=torch.float)

        batched = conjugate(a, p, diag=diag)

        for b in range(a.shape[0]):
            assert_equal(
                batched[b],
                conjugate(a[b], p[b], diag=diag),
                msg=lambda msg, b=b: f"batched conjugate differs from per-slice reference at slice {b}\n\n{msg}",
            )

    def test_eigh_with_fallback_reraises_runtime_error_when_force_double(self) -> None:
        """Test that eigh_with_fallback re-raises when force_double=True and eigh fails."""
        x = torch.randn(4, 4, device=self.device)
        x = x @ x.T

        with patch("torch.linalg.eigh", side_effect=RuntimeError("mock eigh failure")):
            with self.assertRaisesRegex(RuntimeError, "mock eigh failure"):
                eigh_with_fallback(x, force_double=True)

    def test_eigh_with_fallback_falls_back_to_double_on_linalg_error(self) -> None:
        x = torch.randn(4, 4, device=self.device)
        x = x @ x.T
        real_eigh = torch.linalg.eigh

        def fail_unless_double(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            if a.dtype != torch.float64:
                raise torch.linalg.LinAlgError("mock eigh failure")
            return real_eigh(a)

        with patch("torch.linalg.eigh", side_effect=fail_unless_double) as mock_eigh:
            eigenvalues, eigenvectors = eigh_with_fallback(x)

        self.assertEqual(mock_eigh.call_count, 2)
        self.assertEqual(mock_eigh.call_args.args[0].dtype, torch.float64)
        self.assertEqual(eigenvalues.dtype, x.dtype)
        self.assertEqual(eigenvectors.dtype, x.dtype)
        torch.testing.assert_close(eigenvalues, real_eigh(x.double()).eigenvalues.flip(-1).to(x.dtype))


if __name__ == "__main__":
    absltest.main()
