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
import os
from unittest import mock

import torch
from absl import flags, logging
from absl.testing import absltest

from emerging_optimizers.utils import fp32_matmul_precision, get_fp32_matmul_precision, get_pg_rank, get_pg_size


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


class Fp32MatmulPrecisionTest(absltest.TestCase):
    def test_tracks_nested_scopes_and_restores_on_error(self) -> None:
        orig_prec = torch.get_float32_matmul_precision()
        self.addCleanup(torch.set_float32_matmul_precision, orig_prec)

        with fp32_matmul_precision("high"):
            self.assertEqual(get_fp32_matmul_precision(), "high")
            with self.assertRaisesRegex(RuntimeError, "boom"):
                with fp32_matmul_precision("medium"):
                    self.assertEqual(get_fp32_matmul_precision(), "medium")
                    raise RuntimeError("boom")
            self.assertEqual(get_fp32_matmul_precision(), "high")

        self.assertEqual(get_fp32_matmul_precision(), orig_prec)
        self.assertEqual(torch.get_float32_matmul_precision(), orig_prec)

    def test_is_compiling_skips_torch_global_mutation(self) -> None:
        with mock.patch("torch.compiler.is_compiling", return_value=True):
            with mock.patch("torch._C._get_cublas_allow_tf32", return_value=False):
                self.assertEqual(get_fp32_matmul_precision(), "highest")
            with mock.patch("torch._C._get_cublas_allow_tf32", return_value=True):
                self.assertEqual(get_fp32_matmul_precision(), "high")
            with (
                mock.patch("torch.get_float32_matmul_precision") as mock_get,
                mock.patch("torch.set_float32_matmul_precision") as mock_set,
            ):
                with fp32_matmul_precision("medium"):
                    self.assertEqual(get_fp32_matmul_precision(), "medium")
                mock_get.assert_not_called()
                mock_set.assert_not_called()

    @absltest.skipIf(os.environ.get("TORCH_COMPILE_DISABLE") == "1", "Requires torch.compile enabled.")
    def test_fullgraph_compile_without_graph_breaks(self) -> None:
        orig_prec = torch.get_float32_matmul_precision()
        self.addCleanup(torch.set_float32_matmul_precision, orig_prec)

        def scoped_fn(x: torch.Tensor) -> tuple[torch.Tensor, str]:
            with fp32_matmul_precision("medium"):
                prec = get_fp32_matmul_precision()
                return x + 1.0, prec

        torch._dynamo.reset()
        explanation = torch._dynamo.explain(scoped_fn)(torch.ones(2, 2))
        self.assertEqual(explanation.graph_count, 1)
        self.assertEqual(explanation.break_reasons, [])

        torch._dynamo.reset()
        out, prec = torch.compile(scoped_fn, fullgraph=True)(torch.ones(2, 2))
        self.assertEqual(prec, "medium")
        torch.testing.assert_close(out, torch.full((2, 2), 2.0))

        def ambient_fn(x: torch.Tensor) -> tuple[torch.Tensor, str]:
            return x + 1.0, get_fp32_matmul_precision()

        compiled_ambient = torch.compile(ambient_fn, fullgraph=True)
        for setting in ("highest", "high", "highest"):
            torch.set_float32_matmul_precision(setting)
            out, prec = compiled_ambient(torch.ones(2, 2))
            self.assertEqual(prec, setting)
            torch.testing.assert_close(out, torch.full((2, 2), 2.0))


if __name__ == "__main__":
    absltest.main()
