# MemDyn

[![Manuscript PDF](https://img.shields.io/badge/Manuscript-PDF-b31b1b.svg)](manuscript/MemDyn_manuscript.pdf)
[![Zenodo preprint DOI](https://img.shields.io/badge/Preprint-10.5281%2Fzenodo.25551354-1769aa.svg)](https://doi.org/10.5281/zenodo.25551354)
[![PyPI](https://img.shields.io/pypi/v/memdyn.svg)](https://pypi.org/project/memdyn/)
[![Software and data DOI](https://img.shields.io/badge/Software%20%26%20data-10.5281%2Fzenodo.24874725-087f8c.svg)](https://doi.org/10.5281/zenodo.24874725)
[![MIT license](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![JAX backend](https://img.shields.io/badge/backend-JAX-orange.svg)](src/memdyn/dynamics.py)
[![Lean 4.36.0 with zero sorry placeholders](https://img.shields.io/badge/Lean%204-4.36.0%20%7C%200%20sorry-6f42c1.svg)](lean/README.md)

Learning how interacting systems respond to perturbations is a central challenge in scientific machine learning. A large response to a brief stimulus can arise from strong interactions, persistent memory or both, leaving distinct mechanisms compatible with equally accurate predictions.

Here we introduce **MemDyn**, a structured neural dynamical model that learns both the interactions between components and how each component retains its history. Neural networks govern the rates of memory accumulation and recovery, while explicit interaction coefficients quantify how present and past activities influence other components. By constraining memory responses to a common steady-state scale, MemDyn separates the strength of sustained interactions from the kinetics of their effects. We establish conditions under which controlled perturbations identify interaction strengths even in the presence of feedback.

Across biological, physical and socioeconomic systems, we show that the benefits of adaptive memory depend on the underlying dynamics and that similar predictive accuracy can conceal substantial differences in inferred interactions. We further demonstrate how ambiguities in observed responses can guide the design of perturbations that distinguish competing mechanisms. These findings open a path toward dynamical models that actively guide the experimental discovery of the mechanisms governing complex systems.

[![MemDyn gives each source its own memory channels and combines their outputs through direct, delayed and pairwise interactions.](figures/Overview.png)](manuscript/MemDyn_manuscript.pdf)

*Graphical abstract. Each source has its own two-stage filters. Their rates control how quickly a response builds and fades. Under a sustained input, every filter settles at the same scale, so the interaction weights can be compared across channels.*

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

Aurélien Pélissier. *[MemDyn: Learning Interacting Dynamical Systems with Source-Isolated Adaptive Memory](manuscript/MemDyn_manuscript.pdf)*. Zenodo preprint (2026). [doi:10.5281/zenodo.25551354](https://doi.org/10.5281/zenodo.25551354)

[Machine-readable citation](CITATION.cff) · [Software and data archive](https://doi.org/10.5281/zenodo.24874725) · [MIT license](LICENSE)
