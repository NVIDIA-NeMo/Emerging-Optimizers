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
import os
import sys

import torch
from _comparison import assert_equal
from absl import flags, logging
from absl.testing import absltest, parameterized

from emerging_optimizers.legacy_soap.rekls import REKLS
from emerging_optimizers.legacy_soap.tp_rekls import TpRekls
from emerging_optimizers.utils import get_pg_rank, get_pg_size


flags.DEFINE_enum("device", "cpu", ["cpu", "cuda"], "Device to run tests on")
flags.DEFINE_integer("seed", None, "Random seed for reproducible tests")
FLAGS = flags.FLAGS


def setUpModule() -> None:
    if FLAGS.seed is not None:
        logging.info("Setting random seed to %d", FLAGS.seed)
        torch.manual_seed(FLAGS.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(FLAGS.seed)


def tearDownModule() -> None:
    torch.distributed.destroy_process_group()


class TpReklsCpuTest(parameterized.TestCase):
    def setUp(self):
        super().setUp()
        self.tp_group = torch.distributed.group.WORLD
        self.world_size = get_pg_size(self.tp_group)
        self.rank = get_pg_rank(self.tp_group)

    def test_5steps_matches_non_distributed_rekls(self):
        """Multiple TpRekls steps over multiple params (mixed partition_dim) must produce
        bit-identical updates to non-distributed REKLS for every param at every step.
        """
        # ``partition_dim=None`` exercises the replicated fallback path: param has no partition_dim
        # attribute, no all-gather, full-size L/R, full update applied directly.
        params_config = [
            {"shape": (16, 32), "partition_dim": 0},
            {"shape": (32, 16), "partition_dim": 1},
            {"shape": (96, 200), "partition_dim": 0},
            {"shape": (96, 200), "partition_dim": 1},
            {"shape": (24, 40), "partition_dim": None},
        ]
        for cfg in params_config:
            if cfg["partition_dim"] is None:
                continue
            m, n = cfg["shape"]
            assert m % self.world_size == 0 and n % self.world_size == 0, (
                f"shape {cfg['shape']} must be divisible by world size {self.world_size}"
            )

        # Initial param data — all-reduce so every rank starts from the same tensors.
        full_params_data = []
        for cfg in params_config:
            d = torch.randn(cfg["shape"])
            torch.distributed.all_reduce(d, group=self.tp_group)
            full_params_data.append(d)

        ref_params = [torch.nn.Parameter(d.clone()) for d in full_params_data]
        ref_optimizer = REKLS(ref_params, lr=1e-3)

        tp_params = []
        for cfg, d in zip(params_config, full_params_data):
            pd = cfg["partition_dim"]
            if pd is None:
                local_data = d.clone()
            else:
                local_data = d.chunk(self.world_size, dim=pd)[self.rank].contiguous()
            tp_params.append(torch.nn.Parameter(local_data))

        # One param group per distinct partition_dim — TpRekls reads partition_dim from group.
        tp_param_groups: list[dict] = []
        for pd in (0, 1, None):
            members = [tp_p for tp_p, cfg in zip(tp_params, params_config) if cfg["partition_dim"] == pd]
            if members:
                tp_param_groups.append({"params": members, "partition_dim": pd})
        tp_optimizer = TpRekls(tp_param_groups, lr=1e-3, tp_group=self.tp_group)

        num_steps = 5
        for _ in range(num_steps):
            full_grads = []
            for cfg in params_config:
                g = torch.randn(cfg["shape"])
                torch.distributed.all_reduce(g, group=self.tp_group)
                full_grads.append(g)

            for ref_p, full_g in zip(ref_params, full_grads):
                ref_p.grad = full_g.clone()
            for tp_p, cfg, full_g in zip(tp_params, params_config, full_grads):
                pd = cfg["partition_dim"]
                if pd is None:
                    tp_p.grad = full_g.clone()
                else:
                    tp_p.grad = full_g.chunk(self.world_size, dim=pd)[self.rank].contiguous()

            ref_optimizer.step()
            tp_optimizer.step()

            for ref_p, tp_p, cfg in zip(ref_params, tp_params, params_config):
                pd = cfg["partition_dim"]
                if pd is None:
                    ref_local = ref_p.detach()
                else:
                    ref_local = ref_p.detach().chunk(self.world_size, dim=pd)[self.rank]
                assert_equal(
                    tp_p.detach(),
                    ref_local,
                )

    def test_invalid_partition_dim_raises_value_error(self):
        param = torch.nn.Parameter(torch.randn(8, 16))
        param.grad = torch.randn_like(param)
        tp_optimizer = TpRekls([{"params": [param], "partition_dim": 2}], lr=1e-3, tp_group=self.tp_group)

        with self.assertRaisesRegex(ValueError, "partition_dim must be 0, 1, or None"):
            tp_optimizer.step()

    def test_non_2d_param_raises_type_error(self):
        param = torch.nn.Parameter(torch.randn(2, 8, 16))
        param.grad = torch.randn_like(param)
        tp_optimizer = TpRekls([param], lr=1e-3, tp_group=self.tp_group)

        with self.assertRaisesRegex(TypeError, "only supported for 2D tensors"):
            tp_optimizer.step()

    def test_indivisible_full_shape_raises_value_error(self):
        if self.world_size == 1:
            self.skipTest("Every shape is divisible by tp_size=1")
        param = torch.nn.Parameter(torch.randn(1, 3))
        param.grad = torch.randn_like(param)
        tp_optimizer = TpRekls([{"params": [param], "partition_dim": 0}], lr=1e-3, tp_group=self.tp_group)

        with self.assertRaisesRegex(ValueError, "requires both dimensions to be divisible"):
            tp_optimizer.step()

    def test_invalid_hparams_raise_value_error(self):
        param = torch.nn.Parameter(torch.randn(8, 16))
        param2 = torch.nn.Parameter(torch.randn(8, 16))
        with self.assertRaisesRegex(ValueError, "Invalid shampoo_beta"):
            TpRekls([param], lr=1e-3, shampoo_beta=1.0, tp_group=self.tp_group)
        with self.assertRaisesRegex(ValueError, "Invalid shampoo_beta"):
            TpRekls([{"params": [param], "shampoo_beta": 1.0}], lr=1e-3, tp_group=self.tp_group)

        opt = TpRekls([param], lr=1e-3, tp_group=self.tp_group)
        with self.assertRaisesRegex(ValueError, "Invalid shampoo_beta"):
            opt.add_param_group({"params": [param2], "shampoo_beta": 1.0})
        self.assertEqual(len(opt.param_groups), 1)


if __name__ == "__main__":
    torch.distributed.init_process_group(backend="gloo")
    torch.set_float32_matmul_precision("highest")

    rank = get_pg_rank(torch.distributed.group.WORLD)

    for i, arg in enumerate(sys.argv):
        if arg.startswith("--xml_output_file="):
            base, ext = os.path.splitext(arg)
            sys.argv[i] = f"{base}_rank{rank}{ext}"
            break

    absltest.main()
