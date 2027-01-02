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

import torch
import torch.nn as nn
from _comparison import assert_equal
from absl import flags, logging
from absl.testing import absltest, parameterized

from emerging_optimizers.utils.modules import Conv1dFlatWeights


flags.DEFINE_enum("device", "cpu", ["cpu", "cuda"], "Device to run tests on")
flags.DEFINE_integer("seed", None, "Random seed for reproducible tests")
FLAGS = flags.FLAGS


def setUpModule() -> None:
    if FLAGS.seed is not None:
        logging.info("Setting random seed to %d", FLAGS.seed)
        torch.manual_seed(FLAGS.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(FLAGS.seed)


class TestConv1dFlatWeights(parameterized.TestCase):
    def setUp(self):
        self.device = FLAGS.device

    @parameterized.product(
        in_channels=[3, 5, 7],
        out_channels=[4, 6, 8],
        kernel_size=[2, 3, 4],
        bias=[False, True],
        batch_size=[4, 5, 6],
    )
    def test_matches_conv1d(self, in_channels, out_channels, kernel_size, bias, batch_size):
        kwargs = dict(
            in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, bias=bias, device=self.device
        )
        torch.manual_seed(42)
        conv = nn.Conv1d(**kwargs)
        torch.manual_seed(42)
        conv_flat = Conv1dFlatWeights(**kwargs)

        self.assertEqual(conv_flat.weight.dim(), 2)

        x = torch.randn(batch_size, in_channels, kernel_size, device=self.device)
        y_ref = conv(x)
        y_test = conv_flat(x)

        assert_equal(y_ref, y_test)

        y_ref.sum().backward()
        y_test.sum().backward()
        if bias:
            assert_equal(conv.weight.grad.view(-1), conv_flat.weight.grad[:, :-1].reshape(-1))
            assert_equal(conv.bias.grad, conv_flat.weight.grad[:, -1])
        else:
            assert_equal(conv.weight.grad.view(-1), conv_flat.weight.grad.reshape(-1))

    @parameterized.parameters(
        dict(bias=True, padding=0, dilation=1, groups=1, output_padding=(0,), padding_mode="zeros"),
        dict(bias=False, padding=1, dilation=2, groups=2, output_padding=(1,), padding_mode="reflect"),
    )
    def test_extra_repr(self, bias, padding, dilation, groups, output_padding, padding_mode):
        conv_flat = Conv1dFlatWeights(
            in_channels=4,
            out_channels=6,
            kernel_size=2,
            bias=bias,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )
        conv_flat.output_padding = output_padding
        conv_flat.padding_mode = padding_mode
        print(conv_flat)

    @parameterized.product(
        in_channels=[3, 5, 7],
        out_channels=[4, 6, 8],
        kernel_size=[2, 3, 4],
        bias=[False, True],
        batch_size=[4, 5, 6],
    )
    def test_from_conv1d(self, in_channels, out_channels, kernel_size, bias, batch_size):
        kwargs = dict(
            in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, bias=bias, device=self.device
        )
        torch.manual_seed(42)
        conv = nn.Conv1d(**kwargs)
        torch.manual_seed(42)
        conv_flat = Conv1dFlatWeights.from_conv1d(conv)
        x = torch.randn(batch_size, in_channels, kernel_size, device=self.device)
        y_ref = conv(x)
        y_test = conv_flat(x)
        assert_equal(y_ref, y_test)
        y_ref.sum().backward()
        y_test.sum().backward()
        if bias:
            assert_equal(conv.weight.grad.view(-1), conv_flat.weight.grad[:, :-1].reshape(-1))
            assert_equal(conv.bias.grad, conv_flat.weight.grad[:, -1])
        else:
            assert_equal(conv.weight.grad.view(-1), conv_flat.weight.grad.reshape(-1))

    @parameterized.product(
        in_channels=[2, 4],
        out_channels=[4, 6],
        kernel_size=[2, 3],
        groups=[1, 2],
        bias=[False, True],
    )
    def test_reset_parameters_matches_conv1d(self, in_channels, out_channels, kernel_size, groups, bias):
        kwargs = dict(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            groups=groups,
            bias=bias,
            device=self.device,
        )
        conv = nn.Conv1d(**kwargs)
        conv_flat = Conv1dFlatWeights(**kwargs)

        torch.manual_seed(1234)
        conv.reset_parameters()
        torch.manual_seed(1234)
        conv_flat.reset_parameters()

        if bias:
            expected = torch.cat([conv.weight.detach().view(out_channels, -1), conv.bias.detach()[:, None]], dim=1)
        else:
            expected = conv.weight.detach().view(out_channels, -1)
        assert_equal(conv_flat.weight.detach(), expected)

    @parameterized.parameters(False, True)
    def test_reset_parameters_after_meta_init(self, bias):
        with torch.device("meta"):
            conv_flat = Conv1dFlatWeights(in_channels=4, out_channels=6, kernel_size=3, bias=bias)
        conv_flat.to_empty(device=self.device)
        conv_flat.reset_parameters()

        x = torch.randn(2, 4, 5, device=self.device)
        self.assertTrue(conv_flat(x).isfinite().all())


if __name__ == "__main__":
    absltest.main()
