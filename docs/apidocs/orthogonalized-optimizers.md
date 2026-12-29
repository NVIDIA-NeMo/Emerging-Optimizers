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


:hidden:`Aurora`
~~~~~~~~~~~~~~~~

.. autoclass:: Aurora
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

.. autofunction:: sinkhorn_balance_row_sharded
```

`Aurora` subclasses `OrthogonalizedOptimizer` directly and supplies its own
`scaled_orthogonalize_fn`, sharing the base optimizer loop and state with `Muon`.
For tall updates stored as `[out, in]`, it balances
output-neuron rows with a diagonal preconditioner around the existing
Newton–Schulz solver. Square and wide updates keep the Muon path. Norm reductions
use FP32; exact zero rows remain zero. The update scale is applied once after all
outer solves. `eps` defaults to `1e-6` and specifies a fraction of the matrix's
average row L2 norm: each balancing stage uses `eps * mean(row_norms)` as its norm
floor. This relative floor preserves the tall-matrix update under positive scaling
of the momentum. The scaled orthogonalization callback also accepts batches of
matrices, computing each matrix's floor independently; the base optimizer still
expects 2D parameters. All-zero matrices produce a finite zero update.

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

### Row-sharded Sinkhorn balancing

For example, suppose ranks `[0, 1]` and `[2, 3]` each hold a row-sharded copy of
the same embedding table. Use a separate `matrix_row_group` for each copy, not
`torch.distributed.group.WORLD`, and pass the row count of one table as
`table_num_rows`.

```python
from emerging_optimizers.orthogonalized_optimizers import sinkhorn_balance_row_sharded

balanced = sinkhorn_balance_row_sharded(
    local_update,
    row_group=matrix_row_group,
    global_num_rows=table_num_rows,
)
```

If multiple Engram hash tables share one storage tensor, call the function
separately for each logical table so that their statistics stay independent.
FSDP integration and optimizer-state placement remain the caller's
responsibility. Shard-local balancing does not replace the communication needed
to finalize gradients or synchronize weights.
