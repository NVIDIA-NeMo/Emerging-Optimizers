```{eval-rst}  
.. role:: hidden
    :class: hidden-section

emerging_optimizers.orthogonalized_optimizers
=============================================

.. automodule:: emerging_optimizers.orthogonalized_optimizers
.. currentmodule:: emerging_optimizers.orthogonalized_optimizers

:hidden:`OrthogonalizedOptimizer`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: OrthogonalizedOptimizer
    :members:

:hidden:`Muon`
~~~~~~~~~~~~~~~

.. autoclass:: Muon
    :members:


:hidden:`RowNormedMuon`
~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: RowNormedMuon
    :members:


:hidden:`Scion`
~~~~~~~~~~~~~~~

.. autoclass:: Scion
    :members:

:hidden:`MOP`
~~~~~~~~~~~~~~~

.. autoclass:: MOP
    :members:

:hidden:`MuonHyperball`
~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: MuonHyperball
    :members:


:hidden:`PolarGrad`
~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: PolarGrad
    :members:

.. autofunction:: one_sided_polargrad_orth_fn

.. autofunction:: left_polargrad_orth_fn

.. autofunction:: right_polargrad_orth_fn


:hidden:`AdaptiveMuon`
~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: AdaptiveMuon
    :members:


:hidden:`Spel`
~~~~~~~~~~~~~~~

.. currentmodule:: emerging_optimizers.orthogonalized_optimizers.spel

.. autoclass:: Spel
    :members:

.. autofunction:: get_spel_scale_factor


:hidden:`Newton-Schulz`
~~~~~~~~~~~~~~~~~~~~~~~~
.. automodule:: emerging_optimizers.orthogonalized_optimizers.muon_utils
.. currentmodule:: emerging_optimizers.orthogonalized_optimizers.muon_utils

.. autofunction:: newton_schulz
.. autofunction:: newton_schulz_step
.. autofunction:: newton_schulz_tp

:hidden:`Sinkhorn balancing`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
.. automodule:: emerging_optimizers.orthogonalized_optimizers.sinkhorn_utils
.. currentmodule:: emerging_optimizers.orthogonalized_optimizers.sinkhorn_utils

.. autofunction:: sinkhorn_balance
```

The row-normed Muon optimizer (`RowNormedMuon`, registry key `row_normed_muon`)
uses one `row_policy` per optimizer instance. Choose `"aurora"` (the default)
for diagonal row refinement or `"sparrow"` for momentum row normalization and
update row clipping. Both policies share Muon's optimizer loop and momentum
state. They apply to tall matrices stored as `[out, in]`. Square and wide
matrices use Muon's scaled polar update.

With `row_policy="aurora"`, a diagonal preconditioner balances output-neuron rows
between Newton–Schulz solves. The optimizer applies the update scale once after
all outer solves. Each balancing stage uses `eps * mean(row_norms)` as its FP32
row norm floor, with `eps=1e-6` by default. This relative floor preserves the
tall-matrix update under positive rescaling of the momentum. The scaled
orthogonalization callback accepts batches of matrices and computes the floor
independently for each matrix. The optimizer itself expects 2D parameters.
Exact zero rows and all-zero matrices give zero updates in the corresponding rows.

For a squared-ReLU MoE, assign routed experts' FC1 weights to a dedicated
`RowNormedMuon` instance with the Sparrow policy at optimizer setup. The
following example partitions the matrices normally assigned to Muon across
all MoE layers.

```python
from emerging_optimizers.orthogonalized_optimizers import Muon, RowNormedMuon

routed_fc1_weights = [expert.fc1.weight for expert in routed_experts]
fc1_ids = {id(weight) for weight in routed_fc1_weights}
other_muon_weights = [weight for weight in muon_weights if id(weight) not in fc1_ids]

shared_muon_settings = dict(num_ns_steps=16, extra_scale_factor=0.2)
fc1_optimizer = RowNormedMuon(
    routed_fc1_weights, row_policy="sparrow", gate_eps=1e-12, **shared_muon_settings
)
other_optimizer = Muon(other_muon_weights, **shared_muon_settings)
```

Use the same learning rate, weight decay, `num_ns_steps` and
`extra_scale_factor` in `shared_muon_settings` to compare the two update rules.
On resume, construct the same optimizers with the same parameter order and
load each optimizer's state dictionary.

For a tall weight stored as `[out, in]`, let $s = c\sqrt{\mathrm{out}}$, where
$c$ is `extra_scale_factor` (default `0.2`), and let
$r = s\sqrt{\mathrm{in}/\mathrm{out}}$. The Sparrow policy normalizes each momentum row
to radius $r$, computes one scaled Polar Express solve, then clips each update
row to radius $r$ before applying the learning rate. The scaled polar direction
comes from `orthogonalize`. The final clip runs in `pre_weight_update_fn_inplace`,
so user-supplied weight-update hooks see the clipped direction. This policy implements
Sparrow's gate/value update with its default $\rho=0$. Both row operations
use `gate_eps` (default `1e-12`) as their absolute norm floor.
[Sparrow, equation (16)](https://arxiv.org/html/2611.31513v1#S5) ·
[Reference implementation](https://github.com/tmpethick/sparrow/blob/66384cb236840e64d9ad50552c6cf593064f5e10/sparrow_torch.py#L149-L176)

`sinkhorn_balance` transforms tall, dense token-by-feature updates such as those for embedding tables,
Engram tables, and language-model prediction heads. It alternates row and column L2 normalization, then
applies the $\sqrt{n}$ scale that converts unit row L2 norm to unit row-wise RMS. The function is stateless:
momentum, Nesterov blending, learning-rate correction, and the final weight update remain the optimizer's
responsibility.

Near-zero rows are masked before balancing. `num_normalization_steps` counts individual axis-normalization
steps and must be odd: one initial row normalization is followed by column/row pairs. The DeepSeek-V4.1
defaults are `num_normalization_steps=11`, `zero_row_threshold=1e-3`, and `eps=1e-20`. The function expects
the token or vocabulary dimension to be first and at least as large as the hidden dimension. Inputs must
use BF16, FP16, or FP32.
It does not modify its input, performs balancing in an FP32 workspace, and returns a new tensor in the
input dtype and on the input device. See the
[DeepSeek-V4.1 technical report](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)
for the algorithm and pre-training configuration.
