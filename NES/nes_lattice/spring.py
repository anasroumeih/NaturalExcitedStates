"""SPRING (history-aware stochastic reconfiguration) for determinant NES.

SPRING's sample-space update is
    v_t = mu*v_prev + J^T (JJ^T + lam I)^(-1) (b - mu*J*v_prev),
where b is 2/sqrt(M) times real/imag parts of centered local energies.

For gradient g=J^T b, the algebraically *identical* parameter-space solve is
    (J^T J + lam I) v_t = g + mu*lam*v_prev.

`solver='parameter_cg'` uses the latter identity, avoids a separate local-energy
pass and works even if g is not represented by J^T b to machine precision.
`solver='sample_space_cg'` uses literal SPRING and requires local energies from
the same sampled bundles (returned as aux in vmc_surrogate_loss).

Both use the cached linearization shared with linearized SR. Nothing is added
to the physical determinant, the sampler, or the NES energy objective.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .sr import (
    SRInfo, _cg_solve_fixed, _flat_norm,
    _jax_grad_to_real_vector, _real_vector_to_tree, _tree_to_real_vector,
)
from .sr_linearized import make_linearized_operators


def initial_spring_state(params, *, model: str, trainable_heads,
                         mu: float = 0.9, solver: str = "parameter_cg",
                         diag_shift: float = 1e-3):
    """Store only a history vector; checkpoint.py already handles this dict."""
    vec = _tree_to_real_vector(params)
    return {
        "kind": "spring_v1",
        "previous_direction": jnp.zeros_like(vec),
        "model": str(model),
        "trainable_heads": None if trainable_heads is None else tuple(trainable_heads),
        "parameter_signature": tuple((tuple(x.shape), str(x.dtype))
            for x in jax.tree_util.tree_leaves(params)),
        "mu": float(mu), "solver": str(solver), "diag_shift": float(diag_shift),
    }


def spring_state_is_compatible(state, params, *, model: str, trainable_heads,
                               mu: float = 0.9, solver: str = "parameter_cg",
                               diag_shift: float = 1e-3):
    if not isinstance(state, dict) or state.get("kind") != "spring_v1":
        return False
    if state.get("model") != str(model):
        return False
    indices = None if trainable_heads is None else tuple(trainable_heads)
    if state.get("trainable_heads") != indices:
        return False
    if (state.get("mu") != float(mu) or state.get("solver") != str(solver)
            or state.get("diag_shift") != float(diag_shift)):
        return False
    signature = tuple((tuple(x.shape), str(x.dtype))
                      for x in jax.tree_util.tree_leaves(params))
    if state.get("parameter_signature") != signature:
        return False
    direction = state.get("previous_direction")
    if not hasattr(direction, "shape"):
        return False
    target = _tree_to_real_vector(params)
    return (direction.shape == target.shape and direction.dtype == target.dtype)


def spring_precondition_gradient(
    apply_fun, params, bundles, grad_tree, previous_direction, *,
    mu: float = 0.9, diag_shift: float = 1e-3,
    cg_iters: int = 50, cg_tol: float = 1e-6,
    solver: str = "parameter_cg", local_energies=None,
):
    """Return SPRING update tree + SRInfo; caller stores *applied* update.

    The update direction is a real-coordinate vector; for complex parameters
    its entries correspond to (Re theta, Im theta). `previous_direction` is the
    direction AFTER optional gradient clipping, not the parameter difference
    multiplied by LR.
    """
    if solver not in ("parameter_cg", "sample_space_cg"):
        raise ValueError(f"Unknown SPRING solver: {solver!r}")
    if not 0.0 <= mu < 1.0:
        raise ValueError("SPRING mu must satisfy 0 <= mu < 1")
    ops = make_linearized_operators(apply_fun, params, bundles)
    grad = _jax_grad_to_real_vector(grad_tree)
    prev = jnp.asarray(previous_direction, dtype=grad.dtype)
    if prev.shape != grad.shape:
        raise ValueError(f"SPRING history shape {prev.shape} != current {grad.shape}")
    shift = jnp.asarray(diag_shift, dtype=grad.dtype)
    mu_arr = jnp.asarray(mu, dtype=grad.dtype)
    if solver == "parameter_cg":
        rhs = grad + mu_arr * shift * prev
        direction, _ = _cg_solve_fixed(
            lambda v: ops.metric(v) + shift * v,
            rhs, maxiter=cg_iters, tol=cg_tol,
        )
    else:
        if local_energies is None:
            raise ValueError("sample_space_cg requires local_energies")
        E = jnp.asarray(local_energies)
        if E.ndim != 1 or E.shape[0] != ops.n_samples:
            raise ValueError("SPRING local energies must match sampled bundles")
        E = jax.lax.stop_gradient(E - jnp.mean(E))
        scale = 2 / jnp.sqrt(jnp.asarray(ops.n_samples, dtype=grad.dtype))
        b = scale * jnp.concatenate([jnp.real(E), jnp.imag(E)])
        rhs = b - mu_arr * ops.matvec(prev)
        dual, _ = _cg_solve_fixed(
            lambda u: ops.matvec(ops.rmatvec(u)) + shift * u,
            rhs, maxiter=cg_iters, tol=cg_tol,
        )
        direction = mu_arr * prev + ops.rmatvec(dual)
    target_rhs = grad + mu_arr*shift*prev
    residual = _flat_norm(ops.metric(direction) + shift*direction - target_rhs)
    grad_norm = _flat_norm(grad)
    return _real_vector_to_tree(direction, params), SRInfo(
        residual_norm=residual,
        relative_residual_norm=residual / (grad_norm + 1e-30),
        update_norm=_flat_norm(direction), grad_norm=grad_norm,
    )
