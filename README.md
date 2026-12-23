# MemDyn

**Learn how a network responds to perturbations, and separate the strength of an interaction from the time its effects persist.**

[Read the paper](manuscript/MemDyn_manuscript.pdf) · [Reproduce the results](REPRODUCIBILITY.md) · [Check the Lean proofs](lean/README.md) · [Browse the figures](figures/README.md) · [Run an example](examples/) · [PyPI](https://pypi.org/project/memdyn/) · [Zenodo](https://doi.org/10.5281/zenodo.24874725)

[![MemDyn assigns each source private memory channels and combines their outputs through direct, delayed and pairwise interactions.](figures/Overview.png)](manuscript/MemDyn_manuscript.pdf)

A brief pulse can have a large effect because the connection is strong, because the source retains its history, or both. MemDyn gives each source its own adaptive, two-stage filters. At steady state, each filter returns the same normalized input. This common scale makes the interaction weights easier to interpret. The paper describes which perturbations identify those weights, including in networks with feedback.

## Try the library

Use Python 3.11 or newer. The library runs on JAX, NumPy and SciPy.

```bash
python -m pip install memdyn
python -m memdyn --check
```

In this example, a short pulse drives a delayed response. Fit on six pulse amplitudes, then predict two held-out trajectories and measure the effect of removing the source.

```python
import numpy as np
from memdyn import MemDynModel

# Arrays use (batch, time, source) or (batch, time, target).
t = np.arange(24) * 0.25
u = np.linspace(0.2, 1.6, 8)[:, None, None] * ((t >= 0.5) & (t < 2))[None, :, None]
y = np.zeros_like(u)
memory = np.zeros((8, 1))
for k in range(1, len(t)):
    memory += 0.25 * (np.tanh(u[:, k - 1]) - memory)
    y[:, k] = y[:, k - 1] + 0.25 * (memory - 0.6 * y[:, k - 1])

model = MemDynModel(n_channels=2, cooperativity=False)
model.fit(u[:6], y[:6], dt=0.25, seeds=(101,), reg_grid=(1e-4,), total_updates=100)
prediction = model.predict(u[6:], y0=y[6:, 0])
effects = model.attribute(u[6:], y0=y[6:, 0])
print(prediction.shape, effects.shape)  # (2, 24, 1) (1, 2, 24, 1)
```

| What do you observe? | Model and runnable example | What to inspect |
| --- | --- | --- |
| External inputs and target trajectories | [`MemDynModel`](examples/quickstart_open_loop.py) | Source removal, signed weights and loading versus recovery times |
| A recurrent network under interventions | [`ClosedLoopMemDyn`](examples/quickstart_closed_loop.py) | Predict double knockouts after training on single knockouts |
| Only some of the drivers | [`MemDynOrtho`](examples/quickstart_memdyn_ortho.py) | Compare the frozen observed branch with the full corrected forecast |

See the [estimator API](src/memdyn/api.py), [reference solvers](src/memdyn/dynamics.py) and [intervention design tools](src/memdyn/identification.py). Source removal measures a model's response to an intervention. Interpreting that response as a physical interaction requires the assumptions in the paper.

## Reproduce the paper

The checkout includes the experiments and reference results. In a fresh Python environment, run these commands to check the archive, replay trajectories and print the nine comparisons from Table 2. No raw datasets or training runs are needed.

```bash
git clone https://github.com/AI-MathPhys/MemDyn.git
cd MemDyn
python -m pip install -e ".[experiments,dev]"
python -m experiments.run_suite --group reproduce
python -m experiments.table2
```

For a short experiment using simulated data, run the channel-pairing test from Figure 2e.

```bash
python -m experiments.run_suite --script run_channel_disambiguation.py
```

Compare the [reference scores](results/channel_disambiguation/scores.json) with `output/reruns/channel_disambiguation/scores.json`. The [reproduction guide](REPRODUCIBILITY.md) maps all **13 figures and 27 tables** to experiments, inputs and saved results. It also covers the [dataset terms](DATA_LICENSES.md), compute requirements and [LaTeX source](manuscript/main.tex).

## What the experiments show

[![Figure 2. Nine comparisons covering correlation shifts, short pulses, double knockouts, feedback correction, channel pairing, forecasting and yeast recovery.](figures/Figure_2.png)](figures/Figure_2.pdf)

- **Forecasting and interaction recovery answer different questions.** At 207 traffic sensors, adding self-memory improved forecasts while reducing agreement with the road graph. On the simulated power grid, MemDyn and Local Constant both reached 0.0259 MSE at the precision reported.
- **Changing a perturbation can resolve ambiguity.** In 16 simulated networks, exchanging the strengths of two pulses raised parent-pair recovery from 78.88% to 97.43% with learned constant rates. [Figure S11](figures/Figure_S11.pdf) shows where the gain was largest.
- **Adaptive memory helps selectively.** In the yeast experiments, recovery times varied across promoters. Coupled Adaptive had the lowest joint prediction error on the ten pulse trains. [Figures S6–S8](REPRODUCIBILITY.md#regulation-and-recovery) separate the readout, memory and recovery tests.

## Cite MemDyn

Aurélien Pélissier. *[MemDyn: Learning Interacting Dynamical Systems with Source-Isolated Adaptive Memory](manuscript/MemDyn_manuscript.pdf)* (2026).

[Machine-readable citation](CITATION.cff) · [Software and data archive](https://doi.org/10.5281/zenodo.24874725) · [MIT license](LICENSE)
