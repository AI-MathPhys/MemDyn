"""MemDyn: Learning Interacting Dynamical Systems with Source-Isolated Adaptive Memory."""

from __future__ import annotations

from typing import Any
import warnings

from .api import (
    ClosedLoopMemDyn,
    HysteresisPortrait,
    MemDynModel,
    MemDynOrtho,
    build_stage_grid,
    compute_hysteresis_portrait,
)
from .baselines import (
    ClosedLoopModelFamily,
    ClosedLoopSpec,
    DynamicalModelFamily,
    ModelSpec,
    TrainedClosedLoopModel,
    TrainedModel,
    build_closed_loop_jax_rollout,
    build_jax_rollout,
    counterfactual_source_attribution,
    extract_memdyn_up_down,
    fit_closed_loop_network,
    fit_dynamical_model,
    fit_two_stage_memdyn_ortho,
)
from .discrete_baselines import (
    DiscreteModelFamily,
    TrainedDiscreteModel,
    discrete_counterfactual_attribution,
    fit_discrete_closed_loop,
    fit_discrete_open_loop,
)
from .dynamics import (
    MemDynConfig,
    MemDynParams,
    RateInputMode,
    adaptive_rate_law,
    adaptive_rate_pair,
    compute_exact_contributions,
    initialize_memdyn_params,
    memdyn_vector_field,
    memory_reset_splice_decomposition,
    project_orthogonal_cofactor_basis,
    rollout_closed_loop_memdyn_rk4,
    rollout_memdyn_midpoint,
    rollout_memdyn_rk4,
)
from .identification import (
    ScheduleBoundResult,
    ar1_innovation_schedule_bound,
    decode_swapped_pairs,
    exact_swap_cancellation_accuracy,
    invert_swap_waveforms,
    paired_schedule_certificate,
    swap_singular_values,
    template_margin_lower_bound,
)
from .theory import (
    ClosedLoopIdentifiabilityAuditResult,
    CrossTalkAuditResult,
    GeneralSCovarianceAuditResult,
    IsoExpressionAuditResult,
    OrthoOODGeneralizationAuditResult,
    OrthogonalCofactorAuditResult,
    SelectiveSSMCrossTalkAuditResult,
    UnitDCGainAndSecondOrderAuditResult,
    general_s_coupled_ridge_weights,
    minimum_norm_collinear_gate_weights,
    state_only_iso_expression_lower_bound,
    verify_closed_loop_stability_and_identifiability_theorem,
    verify_coupled_crosstalk_theorem,
    verify_general_s_covariance_crosstalk_theorem,
    verify_iso_expression_proposition,
    verify_ortho_ood_generalization_theorem,
    verify_orthogonal_cofactor_invariance_proposition,
    verify_selective_ssm_crosstalk_corollary,
    verify_unit_dc_gain_and_second_order_vs_local_ltc,
)

__version__ = "1.0.1"

_LEGACY_ALIASES: dict[str, tuple[str, Any]] = {
    "MemGRNConfig": ("MemDynConfig", MemDynConfig),
    "MemGRNParams": ("MemDynParams", MemDynParams),
    "extract_memgrn_up_down": ("extract_memdyn_up_down", extract_memdyn_up_down),
    "fit_two_stage_memgrn_ortho": ("fit_two_stage_memdyn_ortho", fit_two_stage_memdyn_ortho),
    "initialize_memgrn_params": ("initialize_memdyn_params", initialize_memdyn_params),
    "memgrn_vector_field": ("memdyn_vector_field", memdyn_vector_field),
    "rollout_closed_loop_memgrn_rk4": (
        "rollout_closed_loop_memdyn_rk4",
        rollout_closed_loop_memdyn_rk4,
    ),
    "rollout_memgrn_midpoint": ("rollout_memdyn_midpoint", rollout_memdyn_midpoint),
    "rollout_memgrn_rk4": ("rollout_memdyn_rk4", rollout_memdyn_rk4),
}


def __getattr__(name: str) -> Any:
    if name in _LEGACY_ALIASES:
        canonical, obj = _LEGACY_ALIASES[name]
        warnings.warn(
            f"'memdyn.{name}' is deprecated and will be removed in memdyn 2.0; "
            f"use 'memdyn.{canonical}' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return obj
    raise AttributeError(f"module 'memdyn' has no attribute {name!r}")


__all__ = [
    "__version__",
    "ClosedLoopIdentifiabilityAuditResult",
    "ClosedLoopMemDyn",
    "ClosedLoopModelFamily",
    "ClosedLoopSpec",
    "CrossTalkAuditResult",
    "DiscreteModelFamily",
    "DynamicalModelFamily",
    "GeneralSCovarianceAuditResult",
    "HysteresisPortrait",
    "IsoExpressionAuditResult",
    "MemDynConfig",
    "MemDynModel",
    "MemDynOrtho",
    "MemDynParams",
    "ModelSpec",
    "OrthoOODGeneralizationAuditResult",
    "OrthogonalCofactorAuditResult",
    "RateInputMode",
    "ScheduleBoundResult",
    "SelectiveSSMCrossTalkAuditResult",
    "TrainedClosedLoopModel",
    "TrainedDiscreteModel",
    "TrainedModel",
    "UnitDCGainAndSecondOrderAuditResult",
    "adaptive_rate_law",
    "adaptive_rate_pair",
    "ar1_innovation_schedule_bound",
    "build_closed_loop_jax_rollout",
    "build_jax_rollout",
    "build_stage_grid",
    "compute_exact_contributions",
    "compute_hysteresis_portrait",
    "counterfactual_source_attribution",
    "decode_swapped_pairs",
    "discrete_counterfactual_attribution",
    "exact_swap_cancellation_accuracy",
    "extract_memdyn_up_down",
    "fit_closed_loop_network",
    "fit_discrete_closed_loop",
    "fit_discrete_open_loop",
    "fit_dynamical_model",
    "fit_two_stage_memdyn_ortho",
    "general_s_coupled_ridge_weights",
    "initialize_memdyn_params",
    "invert_swap_waveforms",
    "memdyn_vector_field",
    "memory_reset_splice_decomposition",
    "minimum_norm_collinear_gate_weights",
    "paired_schedule_certificate",
    "project_orthogonal_cofactor_basis",
    "rollout_closed_loop_memdyn_rk4",
    "rollout_memdyn_midpoint",
    "rollout_memdyn_rk4",
    "state_only_iso_expression_lower_bound",
    "swap_singular_values",
    "template_margin_lower_bound",
    "verify_closed_loop_stability_and_identifiability_theorem",
    "verify_coupled_crosstalk_theorem",
    "verify_general_s_covariance_crosstalk_theorem",
    "verify_iso_expression_proposition",
    "verify_ortho_ood_generalization_theorem",
    "verify_orthogonal_cofactor_invariance_proposition",
    "verify_selective_ssm_crosstalk_corollary",
    "verify_unit_dc_gain_and_second_order_vs_local_ltc",
]
