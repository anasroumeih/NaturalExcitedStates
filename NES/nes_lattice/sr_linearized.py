"""Single-linearization stochastic reconfiguration for NES determinant states.

Unlike historical matrix-free SR, linearization at theta is performed once per
stochastic step. Its JVP (Jv) and transposed JVP (J^T u) are reused by CG.
No dense parameter QGT or sample Jacobian is materialized.

For real coordinates theta (complex parameter leaves split into x/y), define
    J = [Re(O-centered); Im(O-centered)] / sqrt(M),
    O_s = d log det(A(X_s)) / dtheta.
Then J^T J = Re <(O-<O>)^* (O-<O>)>, exactly the existing SR metric.
"""
from __future__ import annotations

from dataclasses import dataclass
import jax
import jax.numpy as jnp

from .nes import batch_complex_logdet
from .sr import (
    SRInfo, _cg_solve_fixed, _flat_norm,
    _jax_grad_to_real_vector, _real_vector_to_tree, _tree_to_real_vector,
)


@dataclass(frozen=True)
class LinearizedOperators:
    # Closures of JAX transformations evaluated at the current parameters.
    push: object
    pull: object
    n_samples: int

    def matvec(self, v):
        return self.push(v)

    def rmatvec(self, u):
        return self.pull(u)[0]

    def metric(self, v):
        return self.rmatvec(self.matvec(v))


def make_linearized_operators(apply_fun, params, bundles):
    """Build the centered real Jacobian J and its exact transpose implicitly.

    The objects are ephemeral JAX linearization closures; never put them in a
    checkpoint. They are rebuilt on each new sampled batch and parameter set.
    """
    theta0 = _tree_to_real_vector(params)
    M = int(bundles.shape[0])
    if M < 2:
        raise ValueError("SR requires at least two sampled determinant bundles")
    scale = jnp.sqrt(jnp.asarray(M, dtype=theta0.dtype))

    def real_logpsi_centered(theta):
        values = batch_complex_logdet(
            apply_fun, _real_vector_to_tree(theta, params), bundles,
        )
        values = values - jnp.mean(values)
        return jnp.concatenate((jnp.real(values), jnp.imag(values))) / scale

    # Linearize once; JAX caches tangent computations in push.
    _, push = jax.linearize(real_logpsi_centered, theta0)
    pull = jax.linear_transpose(push, theta0)
    return LinearizedOperators(push, pull, M)


def linearized_sr_precondition_gradient(
    apply_fun, params, bundles, grad_tree, *,
    diag_shift: float = 1e-3, cg_iters: int = 50, cg_tol: float = 1e-6,
):
    """Return SR direction identical (within solver tolerance) to old CG-SR."""
    ops = make_linearized_operators(apply_fun, params, bundles)
    grad = _jax_grad_to_real_vector(grad_tree)
    shift = jnp.asarray(diag_shift, dtype=grad.dtype)
    update, _ = _cg_solve_fixed(
        lambda v: ops.metric(v) + shift * v, grad,
        maxiter=cg_iters, tol=cg_tol,
    )
    residual = _flat_norm(ops.metric(update) + shift*update - grad)
    gnorm = _flat_norm(grad)
    return _real_vector_to_tree(update, params), SRInfo(
        residual_norm=residual,
        relative_residual_norm=residual / (gnorm + 1e-30),
        update_norm=_flat_norm(update), grad_norm=gnorm,
    )
