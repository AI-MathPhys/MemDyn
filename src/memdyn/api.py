"""High-level ergonomic API for MemDyn (Memory-augmented Dynamics).

Provides clean scikit-learn-style estimators and gauge-invariant dynamical diagnostics
built atop the differentiable JAX RK4 engines in :mod:`memdyn.baselines`:

- :class:`MemDynModel`: Open-loop (externally driven) interacting network dynamics with
  private unit-DC-gain two-stage adaptive memory channels and explicit direct (``D``),
  delayed (``B``), and diagonal-free sparse pairwise (``Gamma``) interaction weights.
- :class:`ClosedLoopMemDyn`: Autonomous recurrent network dynamics supporting zero-shot
  combinatorial interventions (``ko_mask``), warm-start teacher forcing (``clamp_steps``),
  optional diagonal self-memory, low-rank readouts, and directed interaction discovery.
- :class:`MemDynOrtho`: Two-stage partial-observability extension freezing Stage-1
  :class:`MemDynModel` attributions (exact ``0.0%`` Stage-1 drift) and appending an
  ``L^2(P_train)``-orthogonalized latent neural ODE residual with validation-selected
  scalar shrinkage ``beta in [0, 1]``.
- :func:`compute_hysteresis_portrait` / :class:`HysteresisPortrait`: Gauge-invariant RK4
  step-response half-time diagnostic (``tau_on``, ``tau_off``, ``H = tau_off / tau_on``;
  identically ``1.000`` for any constant-rate two-stage cascade).
- :func:`build_stage_grid`: Converts standard ``(batch, n_times, n_sources)`` knot
  trajectories into piecewise-linear RK4 ``(start, midpoint, end)`` stage grids.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
import numpy as np

from .baselines import (
    ClosedLoopModelFamily,
    ClosedLoopSpec,
    DynamicalModelFamily,
    ModelSpec,
    TrainedClosedLoopModel,
    TrainedModel,
    _init_closed_loop_tree,
    _init_tree,
    counterfactual_source_attribution,
    extract_memdyn_up_down,
    fit_closed_loop_network,
    fit_dynamical_model,
    fit_two_stage_memdyn_ortho,
)


def build_stage_grid(inputs: np.ndarray, substeps: int = 4) -> np.ndarray:
    """Convert knot trajectories into piecewise-linear RK4 stage grids.

    Args:
        inputs: Array of shape ``(batch, n_times, n_sources)`` or ``(n_times, n_sources)``.
        substeps: Number of RK4 integration substeps per observation interval.

    Returns:
        Array of shape ``((n_times - 1) * substeps, batch, n_sources, 3)`` containing
        interpolated source drives at ``(start, midpoint, end)`` of every substep.
    """
    arr = np.asarray(inputs, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D inputs, got shape {arr.shape}")
    if arr.shape[1] < 2:
        raise ValueError(f"Need at least 2 time points to integrate, got {arr.shape[1]}")
    if substeps < 1:
        raise ValueError(f"substeps must be >= 1, got {substeps}")

    b_sz, t_len, n_src = arr.shape
    frac = np.arange(substeps, dtype=np.float64)[None, None, :, None] / float(substeps)
    lo = arr[:, :-1, None, :]
    delta = np.diff(arr, axis=1)[:, :, None, :]

    def _interp(offset: float) -> np.ndarray:
        vals = lo + delta * (frac + offset / float(substeps))
        return vals.reshape(b_sz, (t_len - 1) * substeps, n_src).transpose(1, 0, 2)

    return np.stack([_interp(0.0), _interp(0.5), _interp(1.0)], axis=-1)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


@dataclass(frozen=True, kw_only=True)
class HysteresisPortrait:
    """Gauge-invariant RK4 step-response half-time portrait for learned MemDyn channels.

    For any linear constant-rate two-stage filter (even with ``lambda^(1) != lambda^(2)``),
    ``hysteresis_ratio == 1.0`` identically; deviations measure genuine state-dependent
    loading vs. recovery asymmetry.
    """

    tau_on: np.ndarray
    tau_off: np.ndarray
    hysteresis_ratio: np.ndarray
    signed_net_readout: np.ndarray
    frac_positive_targets: np.ndarray
    channel_weights: np.ndarray
    curve_times: np.ndarray
    curve_on: np.ndarray
    curve_off: np.ndarray
    a_step: float
    time_unit_scale: float


def compute_hysteresis_portrait(
    params: dict[str, np.ndarray],
    *,
    rate_min: float = 0.05,
    rate_max: float = 14.0,
    a_step: float = 0.8,
    time_unit_scale: float = 1.0,
    is_closed_loop: bool = False,
    dt_sim: float = 0.005,
    max_model_time: float = 80.0,
) -> HysteresisPortrait:
    """Compute gauge-invariant step-on / step-off half-times via RK4 integration.

    Integrates each source's private two-stage filter Eq. (1) from rest to ``a_step``
    (loading ``tau_on``) and from equilibrium ``a_step`` to ``0`` (washout ``tau_off``),
    aggregating parallel channels ``r = 1..R`` using their readout norms ``||B_{ir,.}||_2``.
    """
    p = {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}
    if "out_proj" in p:
        r_up, r_dn, v_up, v_dn = extract_memdyn_up_down(p)
        bias = p["bias"]
        in_proj = p["in_proj"]
        adaptive = True
    else:
        r_up = p["rate"]
        r_dn = p["rate"]
        v_up = v_dn = bias = in_proj = None
        adaptive = False

    s_dim, r_dim = r_up.shape
    if "delayed_u" in p:
        b_full = np.einsum("srk,kg->srg", p["delayed_u"], p["delayed_v"])
    else:
        b_full = p["delayed"]

    if is_closed_loop and s_dim == b_full.shape[2]:
        b_eff = b_full.copy()
        for i in range(s_dim):
            b_eff[i, :, i] = p["self_mem"][i] if "self_mem" in p else 0.0
    else:
        b_eff = b_full

    ch_norm = np.linalg.norm(b_eff, axis=2)
    ch_sum = np.sum(ch_norm, axis=1, keepdims=True)
    ch_w = np.where(ch_sum > 1e-12, ch_norm / np.maximum(1e-12, ch_sum), 1.0 / r_dim)

    d_mat = p["direct"]
    if is_closed_loop and d_mat.shape[0] == d_mat.shape[1]:
        d_eff = d_mat * (1.0 - np.eye(d_mat.shape[0]))
    else:
        d_eff = d_mat
    tot_w = d_eff + np.sum(b_eff, axis=1)
    signed_net = np.mean(tot_w, axis=1)
    frac_pos = np.mean(tot_w > 0.0, axis=1)

    def _rhs(z: np.ndarray, h: np.ndarray, a_val: float) -> tuple[np.ndarray, np.ndarray]:
        if adaptive:
            assert bias is not None and in_proj is not None and v_up is not None and v_dn is not None
            hid = np.tanh(
                bias[None, None, :]
                + a_val * in_proj[0][None, None, :]
                + z[:, :, None] * in_proj[1][None, None, :]
                + h[:, :, None] * in_proj[2][None, None, :]
            )
            lu = rate_min + (rate_max - rate_min) * _sigmoid_np(
                r_up + np.einsum("srh,srh->sr", v_up, hid)
            )
            ld = rate_min + (rate_max - rate_min) * _sigmoid_np(
                r_dn + np.einsum("srh,srh->sr", v_dn, hid)
            )
        else:
            lu = rate_min + (rate_max - rate_min) * _sigmoid_np(r_up)
            ld = rate_min + (rate_max - rate_min) * _sigmoid_np(r_dn)
        return lu * (a_val - z), ld * (z - h)

    sample_grid = np.linspace(0.0, 4.0, 41)
    sample_steps = np.round(sample_grid / dt_sim).astype(int)
    sample_set = {int(st): idx for idx, st in enumerate(sample_steps)}

    def _integrate(z0_val: float, a_val: float, rising: bool) -> tuple[np.ndarray, np.ndarray]:
        z = np.full((s_dim, r_dim), z0_val, dtype=np.float64)
        h = np.full((s_dim, r_dim), z0_val, dtype=np.float64)
        n_steps = int(round(max_model_time / dt_sim))
        tau_half = np.full((s_dim,), max_model_time, dtype=np.float64)
        found = np.zeros((s_dim,), dtype=bool)
        prev_r = np.zeros((s_dim,), dtype=np.float64) if rising else np.ones((s_dim,), dtype=np.float64)
        curves = np.zeros((s_dim, len(sample_steps)), dtype=np.float64)
        curves[:, 0] = prev_r

        for st in range(1, n_steps + 1):
            k1z, k1h = _rhs(z, h, a_val)
            k2z, k2h = _rhs(z + 0.5 * dt_sim * k1z, h + 0.5 * dt_sim * k1h, a_val)
            k3z, k3h = _rhs(z + 0.5 * dt_sim * k2z, h + 0.5 * dt_sim * k2h, a_val)
            k4z, k4h = _rhs(z + dt_sim * k3z, h + dt_sim * k3h, a_val)
            z = z + (dt_sim / 6.0) * (k1z + 2.0 * k2z + 2.0 * k3z + k4z)
            h = h + (dt_sim / 6.0) * (k1h + 2.0 * k2h + 2.0 * k3h + k4h)

            r_cur = np.sum(ch_w * (h / a_step), axis=1)
            if st in sample_set:
                curves[:, sample_set[st]] = r_cur

            crossed = (~found) & (r_cur >= 0.5 if rising else r_cur <= 0.5)
            if np.any(crossed):
                denom = np.where(np.abs(r_cur - prev_r) > 1e-12, r_cur - prev_r, 1.0)
                frac = np.clip((0.5 - prev_r) / denom, 0.0, 1.0)
                tau_half = np.where(crossed, (st - 1.0 + frac) * dt_sim, tau_half)
                found = found | crossed
            prev_r = r_cur
            if np.all(found) and st >= int(sample_steps[-1]):
                break

        return tau_half * time_unit_scale, curves

    tau_on, curve_on = _integrate(0.0, a_step, rising=True)
    tau_off, curve_off = _integrate(a_step, 0.0, rising=False)
    hyst_ratio = tau_off / np.maximum(1e-8, tau_on)
    return HysteresisPortrait(
        tau_on=tau_on,
        tau_off=tau_off,
        hysteresis_ratio=hyst_ratio,
        signed_net_readout=signed_net,
        frac_positive_targets=frac_pos,
        channel_weights=ch_w,
        curve_times=sample_grid * time_unit_scale,
        curve_on=curve_on,
        curve_off=curve_off,
        a_step=a_step,
        time_unit_scale=time_unit_scale,
    )


def _unpack_open_params(spec: ModelSpec, theta: np.ndarray) -> dict[str, np.ndarray]:
    init0 = _init_tree(spec, seed=0)
    _, unpack = ravel_pytree({k: jnp.asarray(v) for k, v in init0.items()})
    return {k: np.asarray(v, dtype=np.float64) for k, v in unpack(jnp.asarray(theta)).items()}


def _unpack_closed_params(spec: ClosedLoopSpec, theta: np.ndarray) -> dict[str, np.ndarray]:
    init0 = _init_closed_loop_tree(spec, seed=0)
    _, unpack = ravel_pytree({k: jnp.asarray(v) for k, v in init0.items()})
    return {k: np.asarray(v, dtype=np.float64) for k, v in unpack(jnp.asarray(theta)).items()}


class MemDynModel:
    """High-level estimator for externally driven (open-loop) MemDyn networks.

    Example::

        from memdyn import MemDynModel
        model = MemDynModel(n_channels=3, cooperativity=True)
        model.fit(train_u, train_y, dt=0.25, substeps=4, total_updates=400)
        y_hat = model.predict(test_u, y0=test_y[:, 0, :])
        eff = model.attribute(test_u, y0=test_y[:, 0, :])
        portrait = model.hysteresis_portrait()
    """

    def __init__(
        self,
        *,
        n_channels: int = 3,
        hidden_width: int = 6,
        cooperativity: bool = True,
        coop_rank: int | None = None,
        readout_rank: int | None = None,
        asymmetric_rates: bool = True,
        constant_rates: bool = False,
        base_rates: tuple[float, ...] | None = None,
        rate_min: float = 0.05,
        rate_max: float = 14.0,
    ) -> None:
        self.n_channels = n_channels
        self.hidden_width = hidden_width
        self.cooperativity = cooperativity
        self.coop_rank = coop_rank
        self.readout_rank = readout_rank
        self.asymmetric_rates = asymmetric_rates
        self.constant_rates = constant_rates
        self.base_rates = base_rates
        self.rate_min = rate_min
        self.rate_max = rate_max
        self.fitted_: TrainedModel | None = None
        self.substeps_: int = 4
        self.dt_knot_: float = 1.0

    def _resolve_family(self) -> DynamicalModelFamily:
        if self.constant_rates:
            return DynamicalModelFamily.LOCAL_CONST
        if not self.asymmetric_rates:
            return DynamicalModelFamily.MEMDYN_SYM
        if not self.cooperativity:
            return DynamicalModelFamily.MEMDYN_ADDITIVE
        return DynamicalModelFamily.MEMDYN

    def _require_fit(self) -> TrainedModel:
        if self.fitted_ is None:
            raise RuntimeError("Call .fit(...) before calling prediction or diagnostic methods.")
        return self.fitted_

    def fit(
        self,
        u: np.ndarray,
        y: np.ndarray,
        *,
        dt: float = 1.0,
        substeps: int = 4,
        mask: np.ndarray | None = None,
        val_data: tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        seeds: tuple[int, ...] = (101, 202),
        reg_grid: tuple[float, ...] = (1e-4, 1e-3, 1e-2),
        total_updates: int = 800,
        lr_max: float = 0.008,
        l1_interact_scale: float = 5.0,
    ) -> "MemDynModel":
        """Fit MemDyn on knot trajectories ``u`` ``(B, T, S)`` and ``y`` ``(B, T, N)``."""
        u_arr = np.asarray(u, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if u_arr.ndim == 2:
            u_arr = u_arr[None, :, :]
        if y_arr.ndim == 2:
            y_arr = y_arr[None, :, :]
        if u_arr.shape[:2] != y_arr.shape[:2]:
            raise ValueError(f"u shape {u_arr.shape} and y shape {y_arr.shape} disagree on (B, T)")

        tr_mask = np.ones_like(y_arr) if mask is None else np.asarray(mask, dtype=np.float64).copy()
        tr_mask[:, 0, :] = 0.0

        if val_data is None:
            va_u, va_y, va_mask = u_arr, y_arr, tr_mask
        elif len(val_data) == 2:
            va_u = np.asarray(val_data[0], dtype=np.float64)
            va_y = np.asarray(val_data[1], dtype=np.float64)
            va_mask = np.ones_like(va_y)
            va_mask[:, 0, :] = 0.0
        else:
            va_u = np.asarray(val_data[0], dtype=np.float64)
            va_y = np.asarray(val_data[1], dtype=np.float64)
            va_mask = np.asarray(val_data[2], dtype=np.float64).copy()
            va_mask[:, 0, :] = 0.0

        spec = ModelSpec(
            family=self._resolve_family(),
            n_sources=int(u_arr.shape[2]),
            n_targets=int(y_arr.shape[2]),
            n_channels=self.n_channels,
            hidden_width=self.hidden_width,
            coop_rank=self.coop_rank,
            use_cooperativity=bool(self.cooperativity and u_arr.shape[2] >= 2),
            readout_rank=self.readout_rank,
            base_rates=self.base_rates,
            rate_min=self.rate_min,
            rate_max=self.rate_max,
        )
        self.substeps_ = int(substeps)
        self.dt_knot_ = float(dt)
        self.fitted_ = fit_dynamical_model(
            spec=spec,
            train_stage_u=build_stage_grid(u_arr, substeps=self.substeps_),
            train_y=y_arr,
            train_mask=tr_mask,
            val_stage_u=build_stage_grid(va_u, substeps=self.substeps_),
            val_y=va_y,
            val_mask=va_mask,
            dt=self.dt_knot_ / float(self.substeps_),
            obs_stride=self.substeps_,
            seeds=seeds,
            reg_grid=reg_grid,
            total_updates=total_updates,
            lr_max=lr_max,
            l1_interact_scale=l1_interact_scale,
        )
        return self

    def predict(self, u: np.ndarray, y0: np.ndarray | None = None) -> np.ndarray:
        """Forecast target trajectories ``(B, T, N)`` for input histories ``u`` ``(B, T, S)``."""
        fit = self._require_fit()
        arr = np.asarray(u, dtype=np.float64)
        unbatched = arr.ndim == 2
        if unbatched:
            arr = arr[None, :, :]
        y0_arr = None if y0 is None else np.asarray(y0, dtype=np.float64)
        if y0_arr is not None and y0_arr.ndim == 1:
            y0_arr = y0_arr[None, :]
        pred = fit.predict_fn(build_stage_grid(arr, substeps=self.substeps_), y0_arr)
        return pred[0] if unbatched else pred

    def attribute(self, u: np.ndarray, y0: np.ndarray | None = None) -> np.ndarray:
        """Compute counterfactual source attributions ``Delta_{i->j}(t) = y(u) - y(u_{-i})``."""
        fit = self._require_fit()
        arr = np.asarray(u, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        y0_arr = None if y0 is None else np.asarray(y0, dtype=np.float64)
        if y0_arr is not None and y0_arr.ndim == 1:
            y0_arr = y0_arr[None, :]
        return counterfactual_source_attribution(
            fit.predict_fn, build_stage_grid(arr, substeps=self.substeps_), y0_arr
        )

    @property
    def params(self) -> dict[str, np.ndarray]:
        """Return unpacked NumPy parameter dictionary."""
        fit = self._require_fit()
        return _unpack_open_params(fit.spec, fit.theta)

    @property
    def n_params(self) -> int:
        return self._require_fit().n_params

    def interaction_weights(self) -> dict[str, np.ndarray]:
        """Return explicit signed direct (``D``), delayed (``B``), and aggregate (``D + sum_r B``)."""
        p = self.params
        b_mat = (
            np.einsum("srk,kg->srg", p["delayed_u"], p["delayed_v"])
            if "delayed_u" in p
            else p["delayed"]
        )
        return {
            "direct": p["direct"].copy(),
            "delayed": b_mat.copy(),
            "total": p["direct"] + np.sum(b_mat, axis=1),
            "relaxation": 0.1 + np.logaddexp(0.0, p["decay"]),
        }

    def hysteresis_portrait(
        self,
        *,
        a_step: float = 0.8,
        time_unit_scale: float = 1.0,
        dt_sim: float = 0.005,
        max_model_time: float = 80.0,
    ) -> HysteresisPortrait:
        """Extract gauge-invariant step-response loading/recovery half-times for every source."""
        fit = self._require_fit()
        return compute_hysteresis_portrait(
            self.params,
            rate_min=fit.spec.rate_min,
            rate_max=fit.spec.rate_max,
            a_step=a_step,
            time_unit_scale=time_unit_scale,
            is_closed_loop=False,
            dt_sim=dt_sim,
            max_model_time=max_model_time,
        )


class MemDynOrtho:
    """Two-stage orthogonalized MemDyn for partially observed dynamical systems.

    Stage 1 fits a source-isolated :class:`MemDynModel` on observed sources and freezes it
    (exact ``0.0%`` Stage-1 drift). Stage 2 fits a latent neural ODE to the residuals,
    orthogonalizes it against the Stage-1 predictions under ``L^2(P_train)``, and selects
    a validation shrinkage weight ``beta in [0, 1]``.
    """

    def __init__(
        self,
        *,
        base_kwargs: dict[str, Any] | None = None,
        latent_dim: int = 12,
        per_target_blend: bool = False,
    ) -> None:
        self.base_kwargs = dict(base_kwargs or {})
        self.latent_dim = latent_dim
        self.per_target_blend = per_target_blend
        self.base_model_: MemDynModel | None = None
        self.fitted_: TrainedModel | None = None

    def _require_fit(self) -> tuple[MemDynModel, TrainedModel]:
        if self.base_model_ is None or self.fitted_ is None:
            raise RuntimeError("Call .fit(...) before calling prediction or attribution methods.")
        return self.base_model_, self.fitted_

    def fit(
        self,
        u: np.ndarray,
        y: np.ndarray,
        *,
        dt: float = 1.0,
        substeps: int = 4,
        mask: np.ndarray | None = None,
        val_data: tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        seeds: tuple[int, ...] = (101, 202),
        reg_grid: tuple[float, ...] = (1e-4, 1e-3, 1e-2),
        total_updates: int = 800,
        residual_updates: int | None = None,
        lr_max: float = 0.008,
    ) -> "MemDynOrtho":
        u_arr = np.asarray(u, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        tr_mask = np.ones_like(y_arr) if mask is None else np.asarray(mask, dtype=np.float64).copy()
        tr_mask[:, 0, :] = 0.0

        base = MemDynModel(**self.base_kwargs).fit(
            u_arr,
            y_arr,
            dt=dt,
            substeps=substeps,
            mask=tr_mask,
            val_data=val_data,
            seeds=seeds,
            reg_grid=reg_grid,
            total_updates=total_updates,
            lr_max=lr_max,
        )
        assert base.fitted_ is not None

        if val_data is None:
            va_u, va_y, va_mask = u_arr, y_arr, tr_mask
        elif len(val_data) == 2:
            va_u = np.asarray(val_data[0], dtype=np.float64)
            va_y = np.asarray(val_data[1], dtype=np.float64)
            va_mask = np.ones_like(va_y)
            va_mask[:, 0, :] = 0.0
        else:
            va_u = np.asarray(val_data[0], dtype=np.float64)
            va_y = np.asarray(val_data[1], dtype=np.float64)
            va_mask = np.asarray(val_data[2], dtype=np.float64).copy()
            va_mask[:, 0, :] = 0.0

        self.base_model_ = base
        self.fitted_ = fit_two_stage_memdyn_ortho(
            base_memgrn=base.fitted_,
            train_stage_u=build_stage_grid(u_arr, substeps=base.substeps_),
            train_y=y_arr,
            train_mask=tr_mask,
            val_stage_u=build_stage_grid(va_u, substeps=base.substeps_),
            val_y=va_y,
            val_mask=va_mask,
            dt=base.dt_knot_ / float(base.substeps_),
            obs_stride=base.substeps_,
            latent_dim=self.latent_dim,
            seeds=seeds,
            reg_grid=reg_grid,
            total_updates=total_updates if residual_updates is None else residual_updates,
            lr_max=lr_max,
            residual_families=(DynamicalModelFamily.LATENT_ODE,),
            per_target_blend=self.per_target_blend,
        )
        return self

    def predict(self, u: np.ndarray, y0: np.ndarray | None = None) -> np.ndarray:
        """Predict combined trajectory ``y_obs + beta * y_lat_perp``."""
        base, fit = self._require_fit()
        return fit.predict_fn(build_stage_grid(u, substeps=base.substeps_), y0)

    def predict_observed(self, u: np.ndarray, y0: np.ndarray | None = None) -> np.ndarray:
        """Predict strictly from the frozen Stage-1 observed-source branch."""
        base, fit = self._require_fit()
        assert fit.predict_observed_only_fn is not None
        return fit.predict_observed_only_fn(build_stage_grid(u, substeps=base.substeps_), y0)

    def attribute(
        self,
        u: np.ndarray,
        y0: np.ndarray | None = None,
        *,
        observed_only: bool = False,
    ) -> np.ndarray:
        """Compute counterfactual source attributions (full-model or frozen Stage-1)."""
        base, fit = self._require_fit()
        fn = fit.predict_observed_only_fn if observed_only else fit.predict_fn
        assert fn is not None
        return counterfactual_source_attribution(
            fn, build_stage_grid(u, substeps=base.substeps_), y0
        )

    @property
    def n_params(self) -> int:
        return self._require_fit()[1].n_params


class ClosedLoopMemDyn:
    """High-level estimator for autonomous recurrent (closed-loop) MemDyn networks.

    Supports permanent or partial node interventions (``ko_mask in [0, 1]``), zero-shot
    combinatorial double-KO rollouts, teacher-forced warm-start history clamping, optional
    diagonal self-memory, low-rank hollow readouts, and directed interaction graph recovery.
    """

    def __init__(
        self,
        *,
        n_channels: int = 3,
        hidden_width: int = 6,
        hollow: bool = True,
        self_memory: bool = False,
        cooperativity: bool = False,
        coop_rank: int = 8,
        readout_rank: int | None = None,
        constant_rates: bool = False,
        regulator_indices: tuple[int, ...] | None = None,
        base_rates: tuple[float, ...] | None = None,
        rate_min: float = 0.08,
        rate_max: float = 6.0,
    ) -> None:
        self.n_channels = n_channels
        self.hidden_width = hidden_width
        self.hollow = hollow
        self.self_memory = self_memory
        self.cooperativity = cooperativity
        self.coop_rank = coop_rank
        self.readout_rank = readout_rank
        self.constant_rates = constant_rates
        self.regulator_indices = regulator_indices
        self.base_rates = base_rates
        self.rate_min = rate_min
        self.rate_max = rate_max
        self.fitted_: TrainedClosedLoopModel | None = None

    def _require_fit(self) -> TrainedClosedLoopModel:
        if self.fitted_ is None:
            raise RuntimeError("Call .fit(...) before calling prediction or diagnostic methods.")
        return self.fitted_

    def fit(
        self,
        y: np.ndarray,
        *,
        dt: float = 0.2,
        substeps: int = 2,
        ko_mask: np.ndarray | None = None,
        basal_levels: np.ndarray | None = None,
        weights: np.ndarray | None = None,
        y0: np.ndarray | None = None,
        y_clamp: np.ndarray | None = None,
        clamp_steps: int = 0,
        val_y: np.ndarray | None = None,
        val_ko: np.ndarray | None = None,
        val_weights: np.ndarray | None = None,
        val_y0: np.ndarray | None = None,
        val_y_clamp: np.ndarray | None = None,
        seeds: tuple[int, ...] = (101, 202),
        reg_grid: tuple[float, ...] = (1e-4, 1e-3, 1e-2),
        group_l21_scale: float = 0.0,
        total_updates: int = 600,
        lr_max: float = 0.006,
    ) -> "ClosedLoopMemDyn":
        """Fit an autonomous closed-loop MemDyn model on node trajectories ``(B, T, N)``."""
        y_arr = np.asarray(y, dtype=np.float64)
        b_sz, t_len, n_nodes = y_arr.shape
        ko_arr = np.zeros((b_sz, n_nodes), dtype=np.float64) if ko_mask is None else np.asarray(ko_mask, dtype=np.float64)
        basal_arr = np.ones((n_nodes,), dtype=np.float64) if basal_levels is None else np.asarray(basal_levels, dtype=np.float64)
        w_arr = np.ones_like(y_arr) if weights is None else np.asarray(weights, dtype=np.float64).copy()
        w_arr[:, 0, :] = 0.0
        y0_arr = y_arr[:, 0, :] if y0 is None else np.asarray(y0, dtype=np.float64)

        n_steps = (t_len - 1) * int(substeps)
        obs_idx = tuple(i * int(substeps) for i in range(t_len))

        vy = y_arr if val_y is None else np.asarray(val_y, dtype=np.float64)
        vko = ko_arr if val_ko is None else np.asarray(val_ko, dtype=np.float64)
        if val_weights is None:
            vw = w_arr if val_y is None else np.ones_like(vy)
            if val_y is not None:
                vw[:, 0, :] = 0.0
        else:
            vw = np.asarray(val_weights, dtype=np.float64)
        vy0 = vy[:, 0, :] if val_y0 is None else np.asarray(val_y0, dtype=np.float64)
        vyc = y_clamp if (val_y is None and val_y_clamp is None) else val_y_clamp

        fam = ClosedLoopModelFamily.LOCAL_CONST if self.constant_rates else ClosedLoopModelFamily.MEMDYN
        spec = ClosedLoopSpec(
            family=fam,
            n_genes=n_nodes,
            regulator_indices=self.regulator_indices,
            hollow=self.hollow,
            use_self_memory=self.self_memory,
            use_cooperativity=self.cooperativity,
            coop_rank=self.coop_rank,
            readout_rank=self.readout_rank,
            base_rates=self.base_rates,
            n_channels=self.n_channels,
            hidden_width=self.hidden_width,
            rate_min=self.rate_min,
            rate_max=self.rate_max,
        )
        self.fitted_ = fit_closed_loop_network(
            spec=spec,
            basal_levels=basal_arr,
            train_ko=ko_arr,
            train_y=y_arr,
            train_weights=w_arr,
            val_ko=vko,
            val_y=vy,
            val_weights=vw,
            dt=float(dt) / float(substeps),
            n_steps=n_steps,
            obs_step_indices=obs_idx,
            train_y0=y0_arr,
            val_y0=vy0,
            train_y_clamp=y_clamp,
            val_y_clamp=vyc,
            clamp_steps=clamp_steps,
            seeds=seeds,
            reg_grid=reg_grid,
            group_l21_scale=group_l21_scale,
            total_updates=total_updates,
            lr_max=lr_max,
        )
        return self

    def predict(
        self,
        ko_mask: np.ndarray,
        y0: np.ndarray | None = None,
        y_clamp: np.ndarray | None = None,
    ) -> np.ndarray:
        """Roll out autonomous closed-loop trajectories under arbitrary ``ko_mask``."""
        fit = self._require_fit()
        return fit.predict_ko_fn(ko_mask, y0, None, y_clamp)

    @property
    def interaction_matrix(self) -> np.ndarray:
        """Directed ``(N, N)`` early-time counterfactual knockout sensitivity graph."""
        return self._require_fit().interaction_matrix

    @property
    def params(self) -> dict[str, np.ndarray]:
        fit = self._require_fit()
        return _unpack_closed_params(fit.spec, fit.theta)

    @property
    def n_params(self) -> int:
        return self._require_fit().n_params

    def hysteresis_portrait(
        self,
        *,
        a_step: float = 0.8,
        time_unit_scale: float = 1.0,
        dt_sim: float = 0.005,
        max_model_time: float = 80.0,
    ) -> HysteresisPortrait:
        """Extract gauge-invariant step-response loading/recovery half-times per node."""
        fit = self._require_fit()
        return compute_hysteresis_portrait(
            self.params,
            rate_min=fit.spec.rate_min,
            rate_max=fit.spec.rate_max,
            a_step=a_step,
            time_unit_scale=time_unit_scale,
            is_closed_loop=True,
            dt_sim=dt_sim,
            max_model_time=max_model_time,
        )


__all__ = [
    "ClosedLoopMemDyn",
    "HysteresisPortrait",
    "MemDynModel",
    "MemDynOrtho",
    "build_stage_grid",
    "compute_hysteresis_portrait",
]
