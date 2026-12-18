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
from absl import flags, logging
from absl.testing import absltest

from emerging_optimizers.contrib.neat import NEAT


flags.DEFINE_enum("device", "cpu", ["cpu", "cuda"], "Device to run tests on")
flags.DEFINE_integer("seed", None, "Random seed for reproducible tests")
FLAGS = flags.FLAGS


def setUpModule() -> None:
    if FLAGS.seed is not None:
        logging.info("Setting random seed to %d", FLAGS.seed)
        torch.manual_seed(FLAGS.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(FLAGS.seed)


class NEATTest(absltest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        self.device = FLAGS.device

    def test_smoke(self) -> None:
        for dtype in (torch.float32, torch.bfloat16):
            parameter = torch.nn.Parameter(torch.ones(4, device=self.device, dtype=dtype))
            optimizer = NEAT([parameter])
            for _ in range(3):
                parameter.grad = torch.randn_like(parameter)
                optimizer.step()

            self.assertTrue(torch.isfinite(parameter).all())
            self.assertEqual(
                optimizer.state[parameter]["momentum"].dtype,
                torch.float32,
            )

    def test_conflicting_gradient_close_to_update_rule(self) -> None:
        parameter = torch.nn.Parameter(torch.tensor([1.0, -2.0, 0.5], device=self.device))
        optimizer = NEAT([parameter], lr=0.05, beta=0.75, alpha=0.4)
        for values in (
            (1.0, 0.5, -0.25),
            (-0.75, 0.25, 0.5),
            (0.2, -0.6, 0.1),
        ):
            parameter.grad = torch.tensor(values, device=self.device)
            optimizer.step()

        torch.testing.assert_close(
            parameter,
            torch.tensor(
                [0.9811423, -2.0157511, 0.4953033],
                device=self.device,
            ),
        )
        torch.testing.assert_close(
            optimizer.state[parameter]["momentum"],
            torch.tensor(
                [0.08716235, 0.01377683, 0.08830724],
                device=self.device,
            ),
        )


if __name__ == "__main__":
    absltest.main()
