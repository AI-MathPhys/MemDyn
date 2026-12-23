"""Unit-clock phase-state derivative and exit flux for the benchmark models."""
import jax.numpy as jnp


def phase_type_dynamics(q, alpha, occupancy, inflow):
    return alpha * inflow + q.T @ occupancy, (-jnp.sum(q, axis=1)) @ occupancy
