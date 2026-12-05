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
from _comparison import assert_close_to_orthogonal
from absl import flags, logging
from absl.testing import absltest, parameterized

from emerging_optimizers import registry
from emerging_optimizers.riemannian_optimizers import isospectral
from emerging_optimizers.riemannian_optimizers.isospectral import Iso


flags.DEFINE_enum("device", "cpu", ["cpu", "cuda"], "Device to run tests on")
flags.DEFINE_integer("seed", None, "Random seed for reproducible tests")
FLAGS = flags.FLAGS


def setUpModule() -> None:
    if FLAGS.seed is not None:
        logging.info("Setting random seed to %d", FLAGS.seed)
        torch.manual_seed(FLAGS.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(FLAGS.seed)


class IsospectralTest(parameterized.TestCase):
    @parameterized.named_parameters(
        ("qr_tall", "qr", (8, 5)),
        ("qr_wide", "qr", (5, 8)),
        ("polar_tall", "polar", (8, 5)),
        ("polar_wide", "polar", (5, 8)),
        ("cayley_tall", "cayley", (8, 5)),
        ("cayley_wide", "cayley", (5, 8)),
        ("newton_schulz_tall", "newton_schulz", (8, 5)),
        ("newton_schulz_wide", "newton_schulz", (5, 8)),
    )
    def test_preserves_singular_values(self, retraction: str, shape: tuple[int, int]) -> None:
        param = torch.nn.Parameter(torch.randn(shape, device=FLAGS.device))
        initial_singular_values = torch.linalg.svdvals(param).clone()
        optimizer = Iso([param], lr=1e-2, momentum=0.9, retraction=retraction)

        for _ in range(5):
            param.grad = torch.randn_like(param)
            optimizer.step()

        torch.testing.assert_close(
            torch.linalg.svdvals(param),
            initial_singular_values,
            atol=1e-5,
            rtol=1e-5,
        )

    def test_factor_state_is_orthonormal(self) -> None:
        param = torch.nn.Parameter(torch.randn((7, 4), device=FLAGS.device))
        optimizer = Iso([param], lr=1e-2)
        param.grad = torch.randn_like(param)
        optimizer.step()

        state = optimizer.state[param]
        assert_close_to_orthogonal(state["u"], diag_atol=1e-5, off_diag_atol=1e-5)
        assert_close_to_orthogonal(state["v"], diag_atol=1e-5, off_diag_atol=1e-5)

    @parameterized.named_parameters(
        ("float16", torch.float16),
        ("bfloat16", torch.bfloat16),
    )
    def test_low_precision_uses_fp32_factor_state(self, dtype: torch.dtype) -> None:
        param = torch.nn.Parameter(torch.randn((6, 4), dtype=dtype, device=FLAGS.device))
        optimizer = Iso([param], lr=1e-2)
        param.grad = torch.randn_like(param)

        optimizer.step()

        state = optimizer.state[param]
        self.assertEqual(param.dtype, dtype)
        self.assertEqual(state["u"].dtype, torch.float32)
        self.assertEqual(state["sigma"].dtype, torch.float32)
        self.assertEqual(state["v"].dtype, torch.float32)
        self.assertEqual(state["momentum_u"].dtype, torch.float32)
        self.assertEqual(state["momentum_v"].dtype, torch.float32)
        self.assertTrue(torch.isfinite(param).all())

    def test_rejects_non_matrix_parameter(self) -> None:
        param = torch.nn.Parameter(torch.randn(4, device=FLAGS.device))
        optimizer = Iso([param])
        param.grad = torch.randn_like(param)

        with self.assertRaisesRegex(ValueError, "only supports 2D"):
            optimizer.step()

    @parameterized.named_parameters(
        ("negative_lr", {"lr": -1e-3}, "learning rate"),
        ("negative_momentum", {"momentum": -0.1}, "momentum"),
        ("unit_momentum", {"momentum": 1.0}, "momentum"),
        ("unknown_retraction", {"retraction": "invalid"}, "retraction"),
    )
    def test_rejects_invalid_hyperparameters(self, kwargs: dict[str, object], message: str) -> None:
        param = torch.nn.Parameter(torch.randn((2, 2), device=FLAGS.device))
        with self.assertRaisesRegex(ValueError, message):
            Iso([param], **kwargs)

    def test_rejects_invalid_param_group_hyperparameters(self) -> None:
        p1 = torch.nn.Parameter(torch.randn((2, 2), device=FLAGS.device))
        p2 = torch.nn.Parameter(torch.randn((2, 2), device=FLAGS.device))
        with self.assertRaisesRegex(ValueError, "Invalid learning rate"):
            Iso([{"params": [p1], "lr": -1e-3}])

        opt = Iso([p1])
        with self.assertRaisesRegex(ValueError, "Invalid momentum"):
            opt.add_param_group({"params": [p2], "momentum": 1.0})
        self.assertEqual(len(opt.param_groups), 1)

    def test_init_state_rejects_non_matrix_parameter(self) -> None:
        param = torch.nn.Parameter(torch.randn(4, device=FLAGS.device))
        optimizer = Iso([param])

        with self.assertRaisesRegex(ValueError, "only supports 2D"):
            optimizer._init_state(param)

    def test_rejects_sparse_gradient(self) -> None:
        param = torch.nn.Parameter(torch.randn(4, 4, device=FLAGS.device))
        optimizer = Iso([param])
        param.grad = torch.randn_like(param).to_sparse()

        with self.assertRaisesRegex(ValueError, "does not support sparse gradients"):
            optimizer.step()

    def test_retract_factors_rejects_invalid_retraction(self) -> None:
        u = torch.randn(4, 2, device=FLAGS.device)
        v = torch.randn(3, 2, device=FLAGS.device)

        with self.assertRaisesRegex(ValueError, "Invalid retraction"):
            isospectral._retract_factors(u, v, torch.zeros_like(u), torch.zeros_like(v), 1e-3, "invalid")

    def test_registered_as_iso(self) -> None:
        self.assertIs(registry.get_optimizer_cls("iso"), Iso)


if __name__ == "__main__":
    absltest.main()
