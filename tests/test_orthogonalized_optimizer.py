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
from unittest.mock import patch

import torch
import torch.nn as nn
from _comparison import assert_equal
from absl import flags, logging
from absl.testing import absltest, parameterized

from emerging_optimizers.orthogonalized_optimizers import mop, muon, muon_hyperball, muon_utils, scion
from emerging_optimizers.orthogonalized_optimizers.orthogonalized_optimizer import OrthogonalizedOptimizer


flags.DEFINE_enum("device", "cpu", ["cpu", "cuda"], "Device to run tests on")
flags.DEFINE_integer("seed", None, "Random seed for reproducible tests")
FLAGS = flags.FLAGS


def setUpModule() -> None:
    if FLAGS.seed is not None:
        logging.info("Setting random seed to %d", FLAGS.seed)
        torch.manual_seed(FLAGS.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(FLAGS.seed)


class OrthogonalizedOptimizerTest(parameterized.TestCase):
    def setUp(self):
        self.device = FLAGS.device

    @parameterized.product(
        weight_decay_method=["decoupled", "independent", "l2"],
        shape=[(5, 7), (33, 65), (127, 257)],
        nesterov=[True, False],
        fp32_matmul_prec=["highest", "high", "medium"],
    )
    def test_smoke(self, weight_decay_method, shape, nesterov, fp32_matmul_prec) -> None:
        test_param = nn.Parameter(torch.randint(-5, 5, shape, dtype=torch.float32, device=self.device))
        test_param.grad = torch.randint_like(test_param, -5, 5)

        orthogonalized_opt = OrthogonalizedOptimizer(
            [test_param],
            lr=2,
            momentum=0,
            weight_decay=0.5,
            nesterov=nesterov,
            weight_decay_method=weight_decay_method,
            fp32_matmul_prec=fp32_matmul_prec,
        )
        orthogonalized_opt.step()

    @parameterized.parameters(
        {"shape": (5, 7)},
        {"shape": (33, 65)},
        {"shape": (127, 257)},
    )
    def test_orthogonalized_optimizer_core_matches_sgd(self, shape) -> None:
        """Test that OrthogonalizedOptimizer matches SGD when orthogonalization is disabled."""
        test_param = nn.Parameter(torch.randint(-5, 5, shape, dtype=torch.float32, device=self.device))
        ref_param = nn.Parameter(torch.empty_like(test_param))
        ref_param.data.copy_(test_param.data)

        test_param.grad = torch.randint_like(test_param, -5, 5)
        ref_param.grad = test_param.grad.clone()

        orthogonalized_opt = OrthogonalizedOptimizer(
            [test_param],
            lr=2,
            momentum=0,
            nesterov=False,
            weight_decay=0.5,
            weight_decay_method="decoupled",
            fp32_matmul_prec="highest",
        )

        sgd_opt = torch.optim.SGD(
            [ref_param],
            lr=2,
            momentum=0,
            nesterov=False,
            weight_decay=0.5,
        )

        orthogonalized_opt.step()
        sgd_opt.step()

        assert_equal(
            test_param.data,
            ref_param.data,
        )

    @parameterized.parameters(
        {"shape": (5, 7)},
        {"shape": (33, 65)},
        {"shape": (127, 257)},
    )
    def test_orthogonalized_optimizer_core_matches_sgd_with_momentum(self, shape) -> None:
        """Test that OrthogonalizedOptimizer matches SGD with momentum over multiple steps."""
        test_param = nn.Parameter(torch.randint(-5, 5, shape, dtype=torch.float32, device=self.device))
        ref_param = nn.Parameter(torch.empty_like(test_param))
        ref_param.data.copy_(test_param.data)

        # Muon EMA momentum while torch SGD uses standard momentum. lr and momentum values
        # are specially chosen for them to match.
        orthogonalized_opt = OrthogonalizedOptimizer(
            [test_param],
            lr=2.0,
            momentum=0.5,
            nesterov=False,
            weight_decay=0.0,
            weight_decay_method="l2",
            fp32_matmul_prec="highest",
        )

        sgd_opt = torch.optim.SGD(
            [ref_param],
            lr=1.0,
            momentum=0.5,
            nesterov=False,
            weight_decay=0.0,
        )

        for _ in range(5):
            test_param.grad = torch.randint_like(test_param, -5, 5)
            ref_param.grad = test_param.grad.clone()

            orthogonalized_opt.step()
            sgd_opt.step()

        assert_equal(
            test_param.data,
            ref_param.data,
        )

    @parameterized.parameters(
        {"skip_non_grad_params": False},
        {"skip_non_grad_params": True},
    )
    def test_init_group_skip_non_grad_params(self, skip_non_grad_params) -> None:
        """Test _init_group with skip_non_grad_params flag."""
        param_with_grad = nn.Parameter(torch.randn(5, 7, device=self.device))
        param_without_grad = nn.Parameter(torch.randn(5, 7, device=self.device))
        param_with_grad.grad = torch.randn_like(param_with_grad)

        opt = OrthogonalizedOptimizer(
            [param_with_grad, param_without_grad],
            lr=1.0,
            momentum=0.0,
            nesterov=False,
            weight_decay=0.0,
            weight_decay_method="l2",
            fp32_matmul_prec="highest",
        )

        opt._init_group(opt.param_groups[0], skip_non_grad_params=skip_non_grad_params)

        self.assertIn("momentum_buffer", opt.state[param_with_grad])
        self.assertEqual(opt.state[param_with_grad]["momentum_buffer"].shape, param_with_grad.data.shape)

        self.assertEqual("momentum_buffer" in opt.state[param_without_grad], not skip_non_grad_params)

    def test_split_fn_interleaved(self) -> None:
        """Test a three way interleaved split function.

        With 0 weights and lr -1, returned param should match orthogonalized grads.
        """
        test_param = torch.zeros((6, 7), dtype=torch.float32, device=self.device)
        test_param.grad = torch.empty_like(test_param.data)

        for i in range(test_param.shape[0]):
            test_param.grad[i] = i + 1

        def dummy_interleaved_split_orth_fn(x: torch.Tensor) -> torch.Tensor:
            out_list = [[], [], []]
            for i in range(x.shape[0]):
                out_list[i % 3].append(x[i : i + 1])
            orth_grad_list = [torch.cat(t, dim=0) for t in out_list]
            return torch.cat([torch.empty_like(x).fill_(x.max()) for x in orth_grad_list], dim=0)

        orthogonalized_opt = OrthogonalizedOptimizer(
            [test_param],
            lr=-1,
            momentum=0,
            nesterov=False,
            weight_decay=0.0,
            weight_decay_method="l2",
            fp32_matmul_prec="highest",
            scaled_orthogonalize_fn=dummy_interleaved_split_orth_fn,
        )
        orthogonalized_opt.step()

        assert not torch.allclose(test_param, test_param.grad)

        ref_out = dummy_interleaved_split_orth_fn(test_param.grad)
        assert_equal(
            test_param,
            ref_out,
        )

    def test_non_2d_param_raises_value_error(self) -> None:
        """Test that OrthogonalizedOptimizer raises ValueError for non-2D parameters."""
        test_param = nn.Parameter(torch.randn(8, dtype=torch.float32, device=self.device))
        test_param.grad = torch.randn_like(test_param)

        # OrthogonalizedOptimizer has no defaults for lr/momentum/weight_decay/nesterov/weight_decay_method/fp32_matmul_prec
        opt = OrthogonalizedOptimizer(
            [test_param],
            lr=1.0,
            momentum=0.0,
            weight_decay=0.0,
            nesterov=False,
            weight_decay_method="l2",
            fp32_matmul_prec="highest",
        )

        with self.assertRaisesRegex(ValueError, "Only 2D"):
            opt.step()


class MuonTest(parameterized.TestCase):
    def setUp(self):
        self.device = FLAGS.device

    @parameterized.product(
        shape=[(5, 7), (33, 65), (127, 257)],
        weight_decay_method=["decoupled", "independent", "l2"],
        nesterov=[True, False],
    )
    def test_smoke(self, shape, weight_decay_method, nesterov) -> None:
        """Smoke test Muon optimizer.
        Most functionality of muon is tested in muon_utils. This test only entures everything run through
        the optimizer class.
        """
        test_param = nn.Parameter(torch.randint(-5, 5, shape, dtype=torch.float32, device=self.device))
        test_param.grad = torch.randint_like(test_param, -5, 5)

        muon_opt = muon.Muon([test_param], weight_decay_method=weight_decay_method, nesterov=nesterov)
        muon_opt.step()

    def test_read_only_attributes(self) -> None:
        """Smoke test Muon optimizer attribute access.
        Most functionality of muon is tested in muon_utils. This test only entures everything run through
        the optimizer class.
        """
        test_param = nn.Parameter(torch.randn(5, 7, dtype=torch.float32, device=self.device))

        num_ns_steps = 8
        coefficient_type = "polar_express"
        scale_mode = "spectral"
        extra_scale_factor = 0.2
        use_syrk = False

        muon_opt = muon.Muon([test_param])

        self.assertEqual(muon_opt.num_ns_steps, num_ns_steps)
        self.assertEqual(muon_opt.coefficient_type, coefficient_type)
        self.assertIsNone(muon_opt.custom_coefficient_sets)
        self.assertEqual(muon_opt.scale_mode, scale_mode)
        self.assertEqual(muon_opt.extra_scale_factor, extra_scale_factor)
        self.assertEqual(muon_opt.use_syrk, use_syrk)

        with self.assertRaisesRegex(AttributeError, "Cannot set `num_ns_steps`"):
            muon_opt.num_ns_steps = num_ns_steps
        with self.assertRaisesRegex(AttributeError, "Cannot set `coefficient_type`"):
            muon_opt.coefficient_type = coefficient_type
        with self.assertRaisesRegex(AttributeError, "Cannot set `custom_coefficient_sets`"):
            muon_opt.custom_coefficient_sets = None
        with self.assertRaisesRegex(AttributeError, "Cannot set `scale_mode`"):
            muon_opt.scale_mode = scale_mode
        with self.assertRaisesRegex(AttributeError, "Cannot set `extra_scale_factor`"):
            muon_opt.extra_scale_factor = extra_scale_factor
        with self.assertRaisesRegex(AttributeError, "Cannot set `use_syrk`"):
            muon_opt.use_syrk = use_syrk

    def test_use_syrk_match_without_syrk(self) -> None:
        shape = (32, 32)
        test_param = nn.Parameter(torch.randint(-5, 5, shape, dtype=torch.float32, device=self.device))
        ref_param = nn.Parameter(torch.randint(-5, 5, shape, dtype=torch.float32, device=self.device))
        ref_param.data.copy_(test_param.data)
        test_param.grad = torch.randint_like(test_param, -5, 5)
        ref_param.grad = test_param.grad.clone()

        muon_opt = muon.Muon([test_param], num_ns_steps=1, coefficient_type="simple", use_syrk=True)
        ref_muon_opt = muon.Muon([ref_param], num_ns_steps=1, coefficient_type="simple", use_syrk=False)
        muon_opt.step()
        ref_muon_opt.step()

        torch.testing.assert_close(
            test_param.data,
            ref_param.data,
        )

    def test_use_syrk_disabled_without_triton_340(self) -> None:
        test_param = nn.Parameter(torch.randn(32, 32, dtype=torch.float32, device=self.device))

        with patch.object(muon.triton_kernels, "HAS_TRITON_340", False):
            muon_opt = muon.Muon([test_param], use_syrk=True)

        self.assertFalse(muon_opt.use_syrk)

    def test_use_independent_wd(self) -> None:
        """Test that use_independent_wd properly decouples weight decay from learning rate."""
        shape = (32, 32)
        weight_decay = 0.25

        # Test with independent weight decay: with lr=0, weight decay should still be applied
        # With lr=0, no gradient update occurs, so param should be exactly (1-wd)*param
        test_param = nn.Parameter(torch.randint(-5, 5, shape, dtype=torch.float32, device=self.device))
        test_param.grad = torch.randint_like(test_param, -5, 5)
        # With independent weight decay and lr=0, param should be exactly (1-wd)*param
        expected_param = (1 - weight_decay) * test_param.data

        muon_opt_indep = muon.Muon(
            [test_param],
            lr=0.0,  # Zero learning rate
            weight_decay=weight_decay,
            weight_decay_method="independent",
            momentum=0.0,
        )
        muon_opt_indep.step()

        assert_equal(
            test_param,
            expected_param,
        )

    def test_zero_num_ns_steps_raises_value_error(self) -> None:
        """Test that Muon raises ValueError for num_ns_steps < 1."""
        test_param = nn.Parameter(torch.randn(5, 7, dtype=torch.float32, device=self.device))
        with self.assertRaisesRegex(ValueError, "num_ns_steps must be at least 1"):
            muon.Muon([test_param], num_ns_steps=0)

    def test_custom_coefficient_sets_match_newton_schulz(self) -> None:
        """Test that Muon forwards custom_coefficient_sets to newton_schulz."""
        shape = (33, 65)
        custom_coefficient_sets = [(3.4445, -4.7750, 2.0315), (2.0, -1.5, 0.5)]
        test_param = nn.Parameter(torch.randn(shape, dtype=torch.float32, device=self.device))
        initial_param = test_param.data.clone()
        test_param.grad = torch.randn_like(test_param)

        muon_opt = muon.Muon(
            [test_param],
            lr=1.0,
            momentum=0.0,
            weight_decay=0.0,
            fp32_matmul_prec="highest",
            coefficient_type="custom",
            custom_coefficient_sets=custom_coefficient_sets,
            num_ns_steps=2,
        )
        self.assertEqual(muon_opt.custom_coefficient_sets, custom_coefficient_sets)
        # editing the caller's list or the returned list must not change the coefficients in use
        custom_coefficient_sets_arg = list(custom_coefficient_sets)
        custom_coefficient_sets[0] = (1.0, 0.0, 0.0)
        muon_opt.custom_coefficient_sets.clear()
        self.assertEqual(muon_opt.custom_coefficient_sets, custom_coefficient_sets_arg)
        custom_coefficient_sets = custom_coefficient_sets_arg
        muon_opt.step()

        expected_update = muon_utils.newton_schulz(
            test_param.grad,
            steps=2,
            coefficient_type="custom",
            custom_coefficient_sets=custom_coefficient_sets,
        )
        expected_update *= muon.get_muon_scale_factor(*shape) * muon_opt.extra_scale_factor
        torch.testing.assert_close(test_param.data, initial_param - expected_update)

    def test_custom_coefficient_type_without_sets_raises_value_error(self) -> None:
        """Test that Muon rejects coefficient_type="custom" without custom_coefficient_sets at construction."""
        test_param = nn.Parameter(torch.randn(5, 7, dtype=torch.float32, device=self.device))
        with self.assertRaisesRegex(ValueError, "custom_coefficient_sets must be provided"):
            muon.Muon([test_param], coefficient_type="custom")

    def test_custom_coefficient_sets_with_builtin_type_raises_value_error(self) -> None:
        """Test that Muon rejects custom_coefficient_sets that would be silently ignored."""
        test_param = nn.Parameter(torch.randn(5, 7, dtype=torch.float32, device=self.device))
        with self.assertRaisesRegex(ValueError, "only used when coefficient_type is 'custom'"):
            muon.Muon([test_param], coefficient_type="quintic", custom_coefficient_sets=[(2.0, -1.5, 0.5)])

    def test_invalid_scale_mode_raises_value_error(self) -> None:
        """Test that get_muon_scale_factor raises ValueError for invalid mode."""
        with self.assertRaisesRegex(ValueError, "Invalid mode.*invalid_mode"):
            muon.get_muon_scale_factor(10, 10, "invalid_mode")


class ScionTest(parameterized.TestCase):
    def setUp(self):
        self.device = FLAGS.device

    @parameterized.parameters(
        {"shape": (5, 7)},
        {"shape": (33, 65)},
        {"shape": (127, 257)},
    )
    def test_smoke(self, shape) -> None:
        test_param = nn.Parameter(torch.randint(-5, 5, shape, dtype=torch.float32, device=self.device))
        test_param.grad = torch.randint_like(test_param, -5, 5)

        scion_opt = scion.Scion([test_param])
        scion_opt.step()

    def test_zero_num_ns_steps_raises_value_error(self) -> None:
        """Test that Scion raises ValueError for num_ns_steps < 1."""
        test_param = nn.Parameter(torch.randn(5, 7, dtype=torch.float32, device=self.device))
        with self.assertRaisesRegex(ValueError, "num_ns_steps must be at least 1"):
            scion.Scion([test_param], num_ns_steps=0)


class MopTest(parameterized.TestCase):
    def setUp(self):
        self.device = FLAGS.device

    @parameterized.product(
        shape=[(5, 7), (33, 65), (127, 257)],
        weight_decay_method=["decoupled", "independent"],
        nesterov=[True, False],
        scale_mode=["spectral", "nuclear_norm"],
        extra_scale_factor=[1.0, 0.2],
    )
    def test_smoke(self, shape, weight_decay_method, nesterov, scale_mode, extra_scale_factor) -> None:
        test_param = nn.Parameter(torch.randint(-5, 5, shape, dtype=torch.float32, device=self.device))
        test_param.grad = torch.randint_like(test_param, -5, 5)

        mop_opt = mop.MOP(
            [test_param],
            weight_decay_method=weight_decay_method,
            nesterov=nesterov,
            scale_mode=scale_mode,
            extra_scale_factor=extra_scale_factor,
        )
        mop_opt.step()

    def test_polar_via_svd_return_p(self) -> None:
        A = torch.randn(7, 5, dtype=torch.float32, device=self.device)

        U, P, S = mop.polar_via_svd(A, return_p=True)

        self.assertEqual(U.shape, A.shape)
        self.assertEqual(P.shape, (5, 5))
        self.assertEqual(S.shape, (5,))
        torch.testing.assert_close(U @ P, A, atol=1e-5, rtol=1e-5)


class MuonHyperballTest(parameterized.TestCase):
    def setUp(self):
        self.device = FLAGS.device

    @parameterized.product(
        shape=[(5, 7), (33, 65), (127, 257)],
    )
    def test_norm_preservation(self, shape) -> None:
        """Test that MuonHyperball preserves parameter norm after optimizer steps."""
        test_param = nn.Parameter(torch.randn(shape, dtype=torch.float32, device=self.device))
        initial_norm = test_param.norm().item()

        opt = muon_hyperball.MuonHyperball(
            [test_param],
            lr=0.01,
            momentum=0.0,
            weight_decay=0.0,
            hyperball_radius=initial_norm,
        )

        # Run multiple steps with random gradients
        for _ in range(5):
            test_param.grad = torch.randn_like(test_param)
            opt.step()

            # Norm should be preserved after each step
            torch.testing.assert_close(
                test_param.norm(),
                torch.tensor(initial_norm, device=self.device),
                atol=1e-5,
                rtol=1e-5,
            )

    def test_zero_norm_raises_error(self) -> None:
        test_param = nn.Parameter(torch.zeros((5, 7), device=self.device))

        with self.assertRaises(ValueError):
            muon_hyperball.MuonHyperball([test_param], lr=0.01, hyperball_radius=1.0)

    def test_rejects_weight_update_hook(self) -> None:
        """MuonHyperball manages its own HyperballHook internally."""
        test_param = nn.Parameter(torch.randn((5, 7), dtype=torch.float32, device=self.device))
        hyperball_radius = torch.linalg.vector_norm(test_param).item()

        with self.assertRaisesRegex(KeyError, "does not accept a 'weight_update_hook' argument"):
            muon_hyperball.MuonHyperball(
                [test_param],
                lr=0.01,
                hyperball_radius=hyperball_radius,
                weight_update_hook=None,
            )

    def test_radius_mismatch_raises_error(self) -> None:
        """Test that MuonHyperball raises ValueError when a parameter's norm does not match the radius."""
        test_param = nn.Parameter(torch.randn((5, 7), dtype=torch.float32, device=self.device))
        # Pick a radius that differs from the parameter's actual Frobenius norm.
        mismatched_radius = test_param.norm().item() + 1.0

        with self.assertRaises(ValueError):
            muon_hyperball.MuonHyperball([test_param], lr=0.01, hyperball_radius=mismatched_radius)


if __name__ == "__main__":
    absltest.main()
