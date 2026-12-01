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
from absl import flags, logging
from absl.testing import absltest, parameterized

from emerging_optimizers import legacy_soap, psgd, registry, scalar_optimizers


flags.DEFINE_enum("device", "cpu", ["cpu", "cuda"], "Device to run tests on")
flags.DEFINE_integer("seed", None, "Random seed for reproducible tests")
FLAGS = flags.FLAGS


def setUpModule() -> None:
    if FLAGS.seed is not None:
        logging.info("Setting random seed to %d", FLAGS.seed)
        torch.manual_seed(FLAGS.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(FLAGS.seed)


from emerging_optimizers.orthogonalized_optimizers import (
    adaptive_muon,
    mop,
    muon,
    muon_hyperball,
    row_normed_muon,
    scion,
)


class TestRegistry(parameterized.TestCase):
    def test_register_optimizer(self):
        @registry.register_optimizer("test_optimizer")
        class TestOptimizer(torch.optim.Optimizer):
            def __init__(self, params, lr=0.01):
                super().__init__(params, lr)

        self.assertIs(registry.get_optimizer_cls("test_optimizer"), TestOptimizer)

        with self.assertRaisesRegex(ValueError, "already registered"):

            @registry.register_optimizer("test_optimizer")
            class TestOptimizer(torch.optim.Optimizer):
                def __init__(self, params, lr=0.01):
                    super().__init__(params, lr)

    @parameterized.parameters(
        ("muon", muon.Muon),
        ("row_normed_muon", row_normed_muon.RowNormedMuon),
        ("mop", mop.MOP),
        ("adaptive_muon", adaptive_muon.AdaptiveMuon),
        ("psgd_pro", psgd.PSGDPro),
        ("scion", scion.Scion),
        ("soap", legacy_soap.SOAP),
        ("lion", scalar_optimizers.Lion),
        ("laprop", scalar_optimizers.LaProp),
    )
    def test_get_optimizer(self, opt_name, expected_opt_cls):
        opt_cls = registry.get_optimizer_cls(opt_name)
        self.assertIs(opt_cls, expected_opt_cls)

    def test_row_normed_muon_legacy_name(self):
        from emerging_optimizers.orthogonalized_optimizers import Aurora
        from emerging_optimizers.orthogonalized_optimizers.aurora import Aurora as LegacyAurora

        self.assertIs(Aurora, row_normed_muon.RowNormedMuon)
        self.assertIs(LegacyAurora, row_normed_muon.RowNormedMuon)
        self.assertIs(registry.get_optimizer_cls("aurora"), row_normed_muon.RowNormedMuon)

    def test_raise_error_for_unknown_optimizer(self):
        with self.assertRaisesRegex(ValueError, "not found in the registry"):
            registry.get_optimizer_cls("unknown_optimizer")

    def test_get_configured_optimizer_smoke(self):
        opt_cls = registry.get_configured_optimizer_cls("muon", lr=0.01)
        assert opt_cls is not muon.Muon
        _ = opt_cls([torch.randn(10, 10)], extra_scale_factor=0.2)

    def test_get_optimizer_name_list_all_names_registered(self):
        epot_name_list = registry.get_optimizer_name_list()
        logging.debug("Available optimizers: %s", epot_name_list)

        self.assertNotEmpty(epot_name_list)

        # Register is called on import, so we can't know what should be in registry easily.
        # So we check all names are valid and already registered
        for opt_name in epot_name_list:
            with self.assertRaisesRegex(ValueError, "already registered"):
                registry.register_optimizer(opt_name)(registry.get_optimizer_cls(opt_name))

    def test_validate_optimizer_args_unknown_args_raises_type_error(self) -> None:
        """Test that validate_optimizer_args raises TypeError for unknown arguments."""
        with self.assertRaisesRegex(TypeError, "does not accept arguments.*nonexistent_arg"):
            registry.validate_optimizer_args(muon.Muon, {"nonexistent_arg": 42})

    def test_validate_optimizer_args_skips_class_without_init(self) -> None:
        class MuonSubclass(muon.Muon):
            pass

        registry.validate_optimizer_args(MuonSubclass, {"lr": 0.01, "momentum": 0.9})
        with self.assertRaisesRegex(TypeError, "does not accept arguments.*nonexistent_arg"):
            registry.validate_optimizer_args(MuonSubclass, {"nonexistent_arg": 42})

    def test_validate_optimizer_args_all_inits_accept_var_keyword(self) -> None:
        class VarKeywordOptimizer(torch.optim.Optimizer):
            def __init__(self, params, lr=0.1, **kwargs):
                pass

        def optimizer_init_with_var_keyword(self, params, defaults, **kwargs):
            pass

        with patch.object(torch.optim.Optimizer, "__init__", optimizer_init_with_var_keyword):
            registry.validate_optimizer_args(VarKeywordOptimizer, {"lr": 0.01, "defaults": {}})
            with self.assertRaisesRegex(TypeError, "does not accept arguments.*nonexistent_arg"):
                registry.validate_optimizer_args(VarKeywordOptimizer, {"nonexistent_arg": 1})

    def test_get_configured_optimizer_accepts_args_forwarded_to_base_class(self) -> None:
        opt_cls = registry.get_configured_optimizer_cls(
            "muon_hyperball", lr=0.01, momentum=0.9, nesterov=True, hyperball_radius=1.0
        )
        param = torch.randn(10, 10, device=FLAGS.device)
        param /= torch.linalg.vector_norm(param)
        opt = opt_cls([param])
        self.assertIsInstance(opt, muon_hyperball.MuonHyperball)
        self.assertEqual(opt.param_groups[0]["lr"], 0.01)
        self.assertEqual(opt.param_groups[0]["momentum"], 0.9)

    @parameterized.parameters("nonexistent_arg", "args", "kwargs", "scaled_orthogonalize_fn")
    def test_validate_optimizer_args_with_var_keyword_unknown_args_raises_type_error(self, arg_name: str) -> None:
        with self.assertRaisesRegex(TypeError, f"does not accept arguments.*{arg_name}"):
            registry.validate_optimizer_args(muon_hyperball.MuonHyperball, {arg_name: 42})


if __name__ == "__main__":
    absltest.main()
