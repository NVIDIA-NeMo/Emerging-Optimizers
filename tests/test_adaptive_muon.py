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
from typing import get_args

import torch
import torch.nn as nn
from absl import flags, logging
from absl.testing import absltest, parameterized

from emerging_optimizers import utils
from emerging_optimizers.orthogonalized_optimizers.adaptive_muon import (
    AdaptiveMuon,
    Moment2MethodT,
)
from emerging_optimizers.orthogonalized_optimizers.muon import get_muon_scale_factor


flags.DEFINE_enum("device", "cpu", ["cpu", "cuda"], "Device to run tests on")
flags.DEFINE_integer("seed", None, "Random seed for reproducible tests")

FLAGS = flags.FLAGS
MOMENT2_METHODS = get_args(Moment2MethodT)


def setUpModule() -> None:
    if FLAGS.seed is not None:
        logging.info("Setting random seed to %d", FLAGS.seed)
        torch.manual_seed(FLAGS.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(FLAGS.seed)


class AdaptiveMuonTest(parameterized.TestCase):
    @parameterized.product(
        shape=[(5, 7), (33, 65), (127, 257)],
        moment2_method=MOMENT2_METHODS,
        nesterov=[True, False],
    )
    def test_smoke(self, shape, moment2_method, nesterov) -> None:
        """Smoke test AdaptiveMuon with all moment2 methods."""
        test_param = nn.Parameter(torch.randint(-5, 5, shape, dtype=torch.float32, device=FLAGS.device))
        test_param.grad = torch.randint_like(test_param, -5, 5)

        adaptive_opt = AdaptiveMuon(
            [test_param],
            lr=0.01,
            momentum=0.9,
            weight_decay=0.01,
            nesterov=nesterov,
            moment2_method=moment2_method,
        )
        adaptive_opt.step()

    @parameterized.parameters(
        {"shape": (8, 16), "moment2_method": "adamuon"},
        {"shape": (16, 8), "moment2_method": "normuon"},
        {"shape": (8, 16), "moment2_method": "namo"},
    )
    def test_moment2_matches_shapes(self, shape, moment2_method) -> None:
        """Test that moment2 buffers are properly initialized."""
        test_param = nn.Parameter(torch.randint(-5, 5, shape, dtype=torch.float32, device=FLAGS.device))
        test_param.grad = torch.randint_like(test_param, -5, 5)

        adaptive_opt = AdaptiveMuon(
            [test_param],
            lr=0.01,
            momentum=0.9,
            weight_decay=0.0,
            moment2_method=moment2_method,
        )

        # Run one step to initialize buffers
        adaptive_opt.step()

        # Check that moment2 buffer was created
        state = adaptive_opt.state[test_param]
        self.assertIn("moment2_buffer", state)
        self.assertIn("momentum_buffer", state)

        # Check moment2 buffer shape
        moment2 = state["moment2_buffer"]
        if moment2_method == "adamuon":
            # Full elementwise buffer
            self.assertEqual(moment2.shape, test_param.shape)
        elif moment2_method == "normuon":
            # Reduced shape buffer
            avg_dim = -1 if shape[-2] >= shape[-1] else -2
            expected_shape = list(shape)
            expected_shape[avg_dim] = 1
            self.assertEqual(list(moment2.shape), expected_shape)
        elif moment2_method == "namo":
            self.assertEqual(moment2.shape, torch.Size([1]))

    @parameterized.parameters(
        *({"moment2_method": moment2_method} for moment2_method in MOMENT2_METHODS),
    )
    def test_step_with_param_group_added_after_init(self, moment2_method) -> None:
        first_param = nn.Parameter(torch.randn(8, 16, dtype=torch.float32, device=FLAGS.device))
        first_param.grad = torch.randn_like(first_param)
        adaptive_opt = AdaptiveMuon(
            [first_param],
            lr=0.01,
            momentum=0.9,
            weight_decay=0.0,
            moment2_method=moment2_method,
            beta2=0.9,
            eps=1e-6,
        )

        added_param = nn.Parameter(torch.randn(16, 8, dtype=torch.float32, device=FLAGS.device))
        added_param.grad = torch.randn_like(added_param)
        adaptive_opt.add_param_group({"params": [added_param]})

        adaptive_opt.step()

        self.assertEqual(adaptive_opt.param_groups[1]["beta2"], 0.9)
        self.assertEqual(adaptive_opt.param_groups[1]["eps"], 1e-6)
        self.assertIn("moment2_buffer", adaptive_opt.state[added_param])

    @parameterized.parameters(
        *({"moment2_method": moment2_method} for moment2_method in MOMENT2_METHODS),
    )
    def test_moment2_accumulates_before_muon_update_scaling(self, moment2_method) -> None:
        """Test that Muon update scaling is applied after second-moment normalization."""
        shape = (4, 16)
        initial_param = torch.randn(shape, dtype=torch.float32, device=FLAGS.device)
        grad = torch.randn_like(initial_param)

        spectral_param = nn.Parameter(initial_param.clone())
        spectral_param.grad = grad.clone()
        spectral_opt = AdaptiveMuon(
            [spectral_param],
            lr=0.01,
            momentum=0.0,
            weight_decay=0.0,
            moment2_method=moment2_method,
            beta2=0.0,
            scale_mode="spectral",
            fp32_matmul_prec="highest",
        )

        shape_scaled_param = nn.Parameter(initial_param.clone())
        shape_scaled_param.grad = grad.clone()
        shape_scaled_opt = AdaptiveMuon(
            [shape_scaled_param],
            lr=0.01,
            momentum=0.0,
            weight_decay=0.0,
            moment2_method=moment2_method,
            beta2=0.0,
            scale_mode="shape_scaling",
            fp32_matmul_prec="highest",
        )

        spectral_opt.step()
        shape_scaled_opt.step()

        torch.testing.assert_close(
            spectral_opt.state[spectral_param]["moment2_buffer"],
            shape_scaled_opt.state[shape_scaled_param]["moment2_buffer"],
            atol=0.0,
            rtol=0.0,
        )
        expected_scale_ratio = get_muon_scale_factor(*shape, mode="spectral") / get_muon_scale_factor(
            *shape, mode="shape_scaling"
        )
        torch.testing.assert_close(
            initial_param - spectral_param.detach(),
            (initial_param - shape_scaled_param.detach()) * expected_scale_ratio,
            atol=1e-6,
            rtol=1e-6,
        )

    @parameterized.parameters({"nesterov": False}, {"nesterov": True})
    def test_namo_bias_correction_with_constant_grad(self, nesterov: bool) -> None:
        """With a constant gradient the bias corrected NAMO step size is 1, as with no moment EMAs."""
        shape = (8, 16)
        initial_param = torch.randn(shape, dtype=torch.float32, device=FLAGS.device)
        grad = torch.randn_like(initial_param)

        def make_opt(param: nn.Parameter, momentum: float, beta2: float) -> AdaptiveMuon:
            return AdaptiveMuon(
                [param],
                lr=0.01,
                momentum=momentum,
                weight_decay=0.0,
                nesterov=nesterov,
                moment2_method="namo",
                beta2=beta2,
                fp32_matmul_prec="highest",
            )

        ema_param = nn.Parameter(initial_param.clone())
        ema_opt = make_opt(ema_param, momentum=0.9, beta2=0.95)
        no_ema_param = nn.Parameter(initial_param.clone())
        no_ema_opt = make_opt(no_ema_param, momentum=0.0, beta2=0.0)

        for step in range(1, 6):
            ema_before = ema_param.detach().clone()
            no_ema_before = no_ema_param.detach().clone()
            ema_param.grad = grad.clone()
            no_ema_param.grad = grad.clone()
            ema_opt.step()
            no_ema_opt.step()
            torch.testing.assert_close(
                ema_param.detach() - ema_before,
                no_ema_param.detach() - no_ema_before,
                atol=1e-6,
                rtol=1e-5,
                msg=lambda msg, step=step: f"step {step}\n\n{msg}",
            )

    @parameterized.parameters({"shape": (16, 4)}, {"shape": (4, 16)})
    def test_normuon_step_preserves_pre_scale_frobenius_norm(self, shape) -> None:
        """Test that NorMuon preserves the raw orthogonalized update scale through step()."""

        factors = torch.tensor([1.0] * 4 + [2.0] * 11 + [4.0], device=FLAGS.device)
        if shape[-2] >= shape[-1]:
            grad = factors[:, None].expand(shape).clone()
        else:
            grad = factors[None, :].expand(shape).clone()

        lr = 0.125  # Power-of-two LR keeps update recovery from the param delta exact.
        test_param = nn.Parameter(torch.zeros(shape, dtype=torch.float32, device=FLAGS.device))
        adaptive_opt = AdaptiveMuon(
            [test_param],
            lr=lr,
            momentum=0.0,
            weight_decay=0.0,
            moment2_method="normuon",
            beta2=0.0,
            scale_mode="spectral",
            fp32_matmul_prec="highest",
        )
        eps = adaptive_opt.param_groups[0]["eps"]
        scale_factor = get_muon_scale_factor(*shape, mode="spectral")

        for beta2 in (0.0, 0.5):
            adaptive_opt.param_groups[0]["beta2"] = beta2
            test_param.grad = grad.clone()
            group_kwargs = {k: v for k, v in adaptive_opt.param_groups[0].items() if k != "params"}
            with utils.fp32_matmul_precision(adaptive_opt.fp32_matmul_prec):
                orth_grad = adaptive_opt.orthogonalize(test_param, test_param.grad, **group_kwargs)

            avg_dim = -1 if orth_grad.shape[-2] >= orth_grad.shape[-1] else -2
            expected_moment2 = orth_grad.square().mean(dim=avg_dim, keepdim=True)
            step_size = expected_moment2.clamp_min(eps).rsqrt_()
            normalized_update = orth_grad * step_size
            expected_pre_scale_update = normalized_update * (
                torch.linalg.vector_norm(orth_grad) / torch.linalg.vector_norm(normalized_update).clamp_min(eps)
            )
            expected_update = expected_pre_scale_update * scale_factor
            param_before_step = test_param.detach().clone()

            adaptive_opt.step()

            state = adaptive_opt.state[test_param]
            self.assertIn("moment2_buffer", state)
            torch.testing.assert_close(
                state["moment2_buffer"],
                expected_moment2,
                atol=0.0,
                rtol=0.0,
            )
            applied_update = (param_before_step - test_param.detach()) / lr
            torch.testing.assert_close(
                applied_update,
                expected_update,
                atol=0.0,
                rtol=0.0,
            )

    @parameterized.parameters(
        *({"moment2_method": moment2_method} for moment2_method in MOMENT2_METHODS),
    )
    def test_non_2d_param_raises_value_error_in_step(self, moment2_method) -> None:
        """Test that AdaptiveMuon raises ValueError for non-2D parameters during step."""
        test_param = nn.Parameter(torch.randn(8, dtype=torch.float32, device=FLAGS.device))
        test_param.grad = torch.randn_like(test_param)

        adaptive_opt = AdaptiveMuon(
            [test_param],
            lr=0.01,
            momentum=0.9,
            weight_decay=0.0,
            nesterov=False,
            moment2_method=moment2_method,
            weight_decay_method="decoupled",
            fp32_matmul_prec="highest",
        )

        with self.assertRaisesRegex(ValueError, "only supports 2D"):
            adaptive_opt.step()

    def test_unknown_moment2_method_raise_type_error(self) -> None:
        """Test that AdaptiveMuon raises TypeError for unknown moment2_method."""
        test_param = nn.Parameter(torch.randint(-5, 5, (8, 16), dtype=torch.float32, device=FLAGS.device))
        test_param.grad = torch.randint_like(test_param, -5, 5)

        adaptive_opt = AdaptiveMuon(
            [test_param],
            lr=0.01,
            momentum=0.9,
            weight_decay=0.0,
            moment2_method="unknown",
        )

        with self.assertRaises(TypeError):
            adaptive_opt.step()

    def test_apply_moment2_normalization_unknown_method_raise_type_error(self) -> None:
        test_param = nn.Parameter(torch.randn(8, 16, device=FLAGS.device))
        adaptive_opt = AdaptiveMuon([test_param], lr=0.01, momentum=0.9, weight_decay=0.0, moment2_method="unknown")

        with self.assertRaisesRegex(TypeError, "Invalid second moment method"):
            adaptive_opt._apply_moment2_normalization(
                torch.randn(8, 16, device=FLAGS.device), torch.zeros(8, 16, device=FLAGS.device), 0.95, 1e-8
            )

    def test_namo_apply_moment2_normalization_without_raw_grad_raise_runtime_error(self) -> None:
        test_param = nn.Parameter(torch.randn(8, 16, device=FLAGS.device))
        adaptive_opt = AdaptiveMuon([test_param], lr=0.01, momentum=0.9, weight_decay=0.0, moment2_method="namo")

        with self.assertRaisesRegex(RuntimeError, "NAMO requires raw_grad and pre_orth_grad"):
            adaptive_opt._apply_moment2_normalization(
                torch.randn(8, 16, device=FLAGS.device), torch.zeros(1, device=FLAGS.device), 0.95, 1e-8
            )

    def test_num_ns_steps_less_than_one_raise_value_error(self) -> None:
        test_param = nn.Parameter(torch.randn(8, 16, device=FLAGS.device))

        with self.assertRaisesRegex(ValueError, "num_ns_steps must be at least 1"):
            AdaptiveMuon([test_param], lr=0.01, momentum=0.9, weight_decay=0.0, num_ns_steps=0)

    def test_namo_rejects_l2_weight_decay(self) -> None:
        """NAMO tracks raw gradient norms, so in-place L2 decay is unsupported."""
        test_param = nn.Parameter(torch.randint(-5, 5, (8, 16), dtype=torch.float32, device=FLAGS.device))

        with self.assertRaisesRegex(ValueError, 'moment2_method="namo" is incompatible'):
            AdaptiveMuon(
                [test_param],
                lr=0.01,
                momentum=0.9,
                weight_decay=0.01,
                nesterov=False,
                moment2_method="namo",
                beta2=0.999,
                eps=1e-8,
                weight_decay_method="l2",
                fp32_matmul_prec="highest",
            )


if __name__ == "__main__":
    absltest.main()
