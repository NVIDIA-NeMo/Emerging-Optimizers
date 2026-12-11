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
from _comparison import assert_close_to_identity
from absl import flags, logging
from absl.testing import absltest, parameterized

from emerging_optimizers import utils
from emerging_optimizers.shampoo.matrix_inverse_root_utils import (
    inv_root_from_eigens,
    mat_inv_4th_root_via_scaled_cans,
    mat_inv_sqrt_via_scaled_cans,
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


class MatrixInverseRootUtilsTest(parameterized.TestCase):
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
    def test_inv_root_from_eigens_close_to_svd_reference(self, m: int, p_inv_root: int) -> None:
        x = 2 ** torch.randint(-3, 2, (m, m), device=FLAGS.device, dtype=torch.float)
        factor = x @ x.T + 0.125 * torch.eye(m, device=FLAGS.device)
        with utils.fp32_matmul_precision("highest"):
            eigvals, eigvecs = torch.linalg.eigh(factor)
            inv_root = inv_root_from_eigens(eigvals, eigvecs, p_inv_root, eps=0)

        torch.testing.assert_close(
            inv_root,
            _inv_root_reference(factor, p_inv_root, 0),
            atol=1e-3,
            rtol=1e-3,
        )

    @parameterized.parameters(2, 4)
    def test_inv_root_from_eigens_tikhonov_eps_effect(self, p_inv_root: int) -> None:
        eps = 2.0**-4
        eigvals = torch.ones(7, device=FLAGS.device)
        eigvecs = torch.eye(7, device=FLAGS.device)

        inv_root = inv_root_from_eigens(eigvals, eigvecs, p_inv_root, eps)
        scale = 1 / (1 + eps ** (2 / p_inv_root))

        assert_close_to_identity(inv_root / scale)


if __name__ == "__main__":
    absltest.main()
