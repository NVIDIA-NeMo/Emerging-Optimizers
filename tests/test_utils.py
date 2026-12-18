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
from unittest import mock

import torch
from _comparison import assert_equal
from absl import flags, logging
from absl.testing import absltest, parameterized

from emerging_optimizers import triton_kernels, utils
from emerging_optimizers.utils import get_pg_rank, get_pg_size, validate_common_hparams


flags.DEFINE_enum("device", "cpu", ["cpu", "cuda"], "Device to run tests on")
flags.DEFINE_integer("seed", None, "Random seed for reproducible tests")
FLAGS = flags.FLAGS


def setUpModule() -> None:
    if FLAGS.seed is not None:
        logging.info("Setting random seed to %d", FLAGS.seed)
        torch.manual_seed(FLAGS.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(FLAGS.seed)


class GetPgSizeRankTest(absltest.TestCase):
    def setUp(self):
        self.assertFalse(torch.distributed.is_initialized())
        self.group = mock.create_autospec(torch.distributed.ProcessGroup, instance=True)
        self.group.size.return_value = 4
        self.group.rank.return_value = 3

    def test_none_group_uninitialized_returns_defaults(self):
        self.assertEqual(get_pg_size(), 1)
        self.assertEqual(get_pg_rank(), 0)
        self.assertEqual(get_pg_size(None), 1)
        self.assertEqual(get_pg_rank(None), 0)

    def test_group_uninitialized_returns_defaults(self):
        self.assertEqual(get_pg_size(self.group), 1)
        self.assertEqual(get_pg_rank(self.group), 0)
        self.group.size.assert_not_called()
        self.group.rank.assert_not_called()

    def test_none_group_initialized_returns_defaults(self):
        with mock.patch("torch.distributed.is_initialized", return_value=True):
            self.assertEqual(get_pg_size(None), 1)
            self.assertEqual(get_pg_rank(None), 0)

    def test_group_initialized_queries_group(self):
        with mock.patch("torch.distributed.is_initialized", return_value=True):
            self.assertEqual(get_pg_size(self.group), 4)
            self.assertEqual(get_pg_rank(self.group), 3)
        self.group.size.assert_called_once_with()
        self.group.rank.assert_called_once_with()


class FnormTest(parameterized.TestCase):
    def setUp(self):
        self.device = FLAGS.device

    @parameterized.product(
        shape=[(1023,), (513, 771), (2048, 2048), (5, 33, 65), (2, 3, 4, 5)],
        scale=[1.0, 2.0**-100, 2.0**100],
    )
    def test_whole_tensor_matches_vector_norm_in_double(self, shape, scale) -> None:
        x = torch.randn(shape, device=self.device) * scale

        assert_equal(utils.fnorm(x), torch.linalg.vector_norm(x, dtype=torch.float64).float())

    @parameterized.parameters(1.0, 2.0**-100, 2.0**100)
    def test_batched_matches_vector_norm_in_double(self, scale) -> None:
        x = torch.randn(5, 33, 65, device=self.device) * scale

        assert_equal(
            utils.fnorm(x, batched=True),
            torch.linalg.vector_norm(x, dim=(-2, -1), dtype=torch.float64).float(),
        )

    @parameterized.parameters(torch.bfloat16, torch.float64)
    def test_non_fp32_raises_type_error(self, dtype) -> None:
        x = torch.randn(4, 4, device=self.device, dtype=dtype)
        with self.assertRaisesRegex(TypeError, "must be float32"):
            utils.fnorm(x)

    def test_without_triton_matches_vector_norm_in_double(self) -> None:
        x = torch.randn(513, 771, device=self.device) * 2.0**-100

        with mock.patch.object(triton_kernels, "HAS_TRITON_340", False):
            actual = utils.fnorm(x)

        assert_equal(actual, torch.linalg.vector_norm(x, dtype=torch.float64).float())

    def test_batched_non_3d_raises_type_error(self) -> None:
        x = torch.randn(4, 4, device=self.device)
        with self.assertRaisesRegex(TypeError, "must be 3D"):
            utils.fnorm(x, batched=True)


class ValidateCommonHparamsTest(parameterized.TestCase):
    def test_accepts_valid_inputs(self) -> None:
        validate_common_hparams()
        validate_common_hparams(
            lr=0.0,
            weight_decay=0.0,
            momentum=0.0,
            betas=(0.0, 0.95),
            eps=0.0,
            shampoo_beta=0.0,
        )

    @parameterized.parameters(
        ({"lr": -0.1}, "Invalid learning rate"),
        ({"weight_decay": -0.1}, "Invalid weight_decay value"),
        ({"momentum": -0.1}, "Invalid momentum"),
        ({"momentum": 1.0}, "Invalid momentum"),
        ({"betas": (0.9, 1.0)}, "Invalid beta at index 1"),
        ({"betas": (-0.1, 0.9)}, "Invalid beta at index 0"),
        ({"eps": -1e-8}, "Invalid epsilon value"),
        ({"shampoo_beta": -0.1}, "Invalid shampoo_beta"),
        ({"shampoo_beta": 1.0}, "Invalid shampoo_beta"),
    )
    def test_rejects_invalid_inputs(self, kwargs: dict, message: str) -> None:
        with self.assertRaisesRegex(ValueError, message):
            validate_common_hparams(**kwargs)


if __name__ == "__main__":
    absltest.main()
