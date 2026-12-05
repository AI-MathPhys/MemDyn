"""Lightweight command-line diagnostic entrypoint (`memdyn-info`)."""

from __future__ import annotations

import argparse
import sys

import jax
import numpy as np
import scipy

from . import __version__
from .api import compute_hysteresis_portrait
from .theory import (
    verify_closed_loop_stability_and_identifiability_theorem,
    verify_unit_dc_gain_and_second_order_vs_local_ltc,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="memdyn-info",
        description="Display memdyn installation details and run a quick numerical self-check.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run a fast (<2 s) self-check of unit DC gain, linear gauge invariance, and clamp identifiability.",
    )
    args = parser.parse_args(argv)

    print(f"memdyn {__version__}")
    print(f"  python : {sys.version.split()[0]}")
    print(
        f"  jax    : {jax.__version__} "
        f"(x64={jax.config.jax_enable_x64}, devices={[str(d) for d in jax.devices()]})"
    )
    print(f"  numpy  : {np.__version__}")
    print(f"  scipy  : {scipy.__version__}")

    if args.check:
        p_lin = {
            "rate": np.array([[0.2, -0.5, 1.1]]),
            "rate_asym": np.array([[1.4, -1.2, 0.8]]),
            "out_proj": np.zeros((1, 3, 4)),
            "out_proj_asym": np.zeros((1, 3, 4)),
            "in_proj": np.zeros((3, 4)),
            "bias": np.zeros((4,)),
            "direct": np.zeros((1, 2)),
            "delayed": np.ones((1, 3, 2)),
        }
        port = compute_hysteresis_portrait(p_lin, rate_min=0.05, rate_max=5.0)
        gauge_err = float(abs(port.hysteresis_ratio[0] - 1.0))
        cl_res = verify_closed_loop_stability_and_identifiability_theorem()
        ltc_res = verify_unit_dc_gain_and_second_order_vs_local_ltc()
        assert gauge_err < 1e-12, f"Linear gauge error too large: {gauge_err}"
        assert cl_res.within_absorbing_ball
        assert ltc_res.memdyn_amplitude_gain_max_error < 1e-10
        assert ltc_res.memdyn_post_shutoff_peak_gain > 0.0
        print("Self-check PASSED:")
        print(f"  Linear 2-stage gauge invariance |H - 1| : {gauge_err:.2e}")
        print(
            f"  Unit DC gain max error                  : "
            f"{ltc_res.memdyn_amplitude_gain_max_error:.2e}"
        )
        print(
            f"  Post-shutoff peak gain (vs. 1-stage LTC): "
            f"+{ltc_res.memdyn_post_shutoff_peak_gain:.4f}"
        )
        print(
            f"  Closed-loop total weight ID error       : "
            f"{cl_res.memdyn_total_weight_recovery_max_error:.2e}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
