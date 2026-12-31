# emerging_optimizers.contrib

Community-contributed optimizers. Import them from their own modules.

## NEAT

NEAT (Nash-Equilibrium Adaptive Training) is momentum SGD with a correction for gradients that point
against the accumulated momentum. It is unrelated to NeuroEvolution of Augmenting Topologies, and it does
not compute a Nash equilibrium.

### Update rule

For each parameter tensor, with gradient $g_t$ and previous momentum $m_{t-1}$:

$$
\begin{aligned}
c_t &= \max\left(0, -\cos(g_t, m_{t-1})\right) \\
\tilde{g}_t &= g_t - \alpha \, c_t \, \frac{\langle g_t, m_{t-1} \rangle}{\lVert m_{t-1} \rVert^2} \, m_{t-1} \\
m_t &= \beta \, m_{t-1} + (1 - \beta) \, \tilde{g}_t \\
\theta_t &= (1 - \eta \lambda) \, \theta_{t-1} - \eta \, m_t
\end{aligned}
$$

where $\eta$ is `lr`, $\beta$ is `beta`, $\lambda$ is `weight_decay` and $\alpha$ is `alpha`.

- **No conflict:** when the gradient does not oppose the momentum, $c_t = 0$ and the step is plain momentum
  SGD with an exponential moving average. This includes the first step, where the momentum is zero.
- **Conflict:** the gradient component that opposes the momentum is scaled by $1 - \alpha c_t$. The
  orthogonal component is unchanged. With the default `alpha=0.25`, a directly opposing gradient
  ($c_t = 1$) is reduced by 25%.
- **Choosing `alpha`:** `alpha=0` disables the correction. If $\alpha c_t > 1$, the opposing component
  changes sign, so values above 1 can overcorrect.

### Usage

```python
import torch

from emerging_optimizers.contrib.neat import NEAT

model = torch.nn.Linear(16, 4)
optimizer = NEAT(model.parameters(), lr=1e-2, beta=0.9, weight_decay=0.01, alpha=0.25)

inputs, targets = torch.randn(32, 16), torch.randn(32, 4)
for _ in range(10):
    optimizer.zero_grad()
    loss = torch.nn.functional.mse_loss(model(inputs), targets)
    loss.backward()
    optimizer.step()
```

### Notes

- Conflict is measured separately for each parameter tensor, not across the whole model.
- The only state is one FP32 momentum buffer per parameter, including for BF16 parameters.
- `load_state_dict` can cast that buffer to the parameter dtype. NEAT converts it back to FP32 on the next
  step, but the lost precision is not recovered. The README section on resuming BF16 training shows how to
  preserve it.
- Sparse gradients and `closure` are not supported.

### API

```{eval-rst}
.. currentmodule:: emerging_optimizers.contrib.neat

.. autoclass:: NEAT
    :members:
```
