from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from .nes import batch_complex_logdet


@dataclass(frozen=True)
class SRInfo:
    """Diagnostics for stochastic reconfiguration."""

    residual_norm: jax.Array
    relative_residual_norm: jax.Array
    update_norm: jax.Array
    grad_norm: jax.Array


def _flat_norm(x: jnp.ndarray) -> jnp.ndarray:
    return jnp.sqrt(jnp.vdot(x, x).real + 1e-30)


def _tree_to_real_vector(tree) -> jnp.ndarray:
    """Flatten a real/complex PyTree into real parameter coordinates.

    Each complex leaf z=x+iy contributes [x.ravel(), y.ravel()].
    """
    leaves, _ = jax.tree_util.tree_flatten(tree)
    pieces = []
    for leaf in leaves:
        leaf = jnp.asarray(leaf)
        if jnp.issubdtype(leaf.dtype, jnp.complexfloating):
            pieces.append(jnp.real(leaf).reshape(-1))
            pieces.append(jnp.imag(leaf).reshape(-1))
        else:
            pieces.append(leaf.reshape(-1))
    if not pieces:
        return jnp.zeros((0,), dtype=jnp.float64)
    return jnp.concatenate(pieces)


def _jax_grad_to_real_vector(grad_tree) -> jnp.ndarray:
    """Convert JAX real-loss gradients to ordinary real-coordinate gradients.

    For complex z=x+iy, jax.grad returns df/dx - i df/dy.  Therefore the
    real-coordinate vector is [Re(g), -Im(g)].
    """
    leaves, _ = jax.tree_util.tree_flatten(grad_tree)
    pieces = []
    for grad in leaves:
        grad = jnp.asarray(grad)
        if jnp.issubdtype(grad.dtype, jnp.complexfloating):
            pieces.append(jnp.real(grad).reshape(-1))
            pieces.append((-jnp.imag(grad)).reshape(-1))
        else:
            pieces.append(grad.reshape(-1))
    if not pieces:
        return jnp.zeros((0,), dtype=jnp.float64)
    return jnp.concatenate(pieces)


def _real_vector_to_tree(vec: jnp.ndarray, template):
    """Inverse of _tree_to_real_vector using template shapes/dtypes."""
    leaves, treedef = jax.tree_util.tree_flatten(template)
    out = []
    offset = 0

    for leaf in leaves:
        leaf = jnp.asarray(leaf)
        n = int(leaf.size)

        if jnp.issubdtype(leaf.dtype, jnp.complexfloating):
            re = vec[offset : offset + n].reshape(leaf.shape)
            offset += n
            im = vec[offset : offset + n].reshape(leaf.shape)
            offset += n
            out.append((re + 1j * im).astype(leaf.dtype))
        else:
            value = vec[offset : offset + n].reshape(leaf.shape)
            offset += n
            out.append(value.astype(leaf.dtype))

    return jax.tree_util.tree_unflatten(treedef, out)


def _cg_solve_fixed(
    matvec,
    b: jnp.ndarray,
    *,
    maxiter: int,
    tol: float,
):
    """Fixed-length CG for a real symmetric positive-definite operator."""
    x0 = jnp.zeros_like(b)
    r0 = b - matvec(x0)
    p0 = r0
    rs0 = jnp.vdot(r0, r0).real
    tol2 = jnp.asarray(tol * tol, dtype=rs0.dtype)

    def body(_, state):
        x, r, p, rs = state
        Ap = matvec(p)
        denom = jnp.vdot(p, Ap).real + 1e-30
        alpha = rs / denom

        x_new = x + alpha * p
        r_new = r - alpha * Ap
        rs_new = jnp.vdot(r_new, r_new).real
        beta = rs_new / (rs + 1e-30)
        p_new = r_new + beta * p

        active = rs > tol2
        x = jnp.where(active, x_new, x)
        r = jnp.where(active, r_new, r)
        p = jnp.where(active, p_new, p)
        rs = jnp.where(active, rs_new, rs)
        return x, r, p, rs

    x, r, _, rs = jax.lax.fori_loop(
        0,
        int(maxiter),
        body,
        (x0, r0, p0, rs0),
    )
    return x, jnp.sqrt(rs + 1e-30)


def sr_precondition_gradient(
    apply_fun,
    params,
    bundles: jnp.ndarray,
    grad_tree,
    *,
    diag_shift: float = 1e-3,
    cg_iters: int = 50,
    cg_tol: float = 1e-6,
):
    """Complex-safe stochastic reconfiguration / natural-gradient step.

    Parameters are treated as a real manifold: every complex parameter z=x+iy
    contributes the two real coordinates x and y.  For those coordinates,

        O_a(X) = d log Psi(X) / d theta_a,

    where Psi(X)=det A(X) can be complex.  The SR/QGT matrix is

        S_ab = Re[ <O_a^* O_b> - <O_a^*><O_b> ] + lambda delta_ab.

    The matrix is applied without forming it explicitly, using JVP/VJP-style
    automatic differentiation of the complex log determinant.

    grad_tree must be the jax.grad result of a real scalar loss.  Complex JAX
    gradient convention is converted explicitly to ordinary real coordinates.
    """
    theta0 = _tree_to_real_vector(params)
    grad_flat = _jax_grad_to_real_vector(grad_tree)

    def logpsi_batch(theta_real):
        p = _real_vector_to_tree(theta_real, params)
        return batch_complex_logdet(apply_fun, p, bundles)

    def metric_matvec(v_flat: jnp.ndarray) -> jnp.ndarray:
        _, jvp_vals = jax.jvp(
            logpsi_batch,
            (theta0,),
            (v_flat,),
        )
        centered_jvp = jvp_vals - jnp.mean(jvp_vals)
        centered_jvp = jax.lax.stop_gradient(centered_jvp)

        def scalar_fn(theta_real):
            vals = logpsi_batch(theta_real)
            vals = vals - jnp.mean(vals)
            # Real scalar whose gradient is Re[J^H centered_jvp].
            return jnp.mean(
                jnp.real(jnp.conj(centered_jvp) * vals)
            )

        metric_v = jax.grad(scalar_fn)(theta0)
        shift = jnp.asarray(diag_shift, dtype=metric_v.dtype)
        return metric_v + shift * v_flat

    update_flat, residual = _cg_solve_fixed(
        metric_matvec,
        grad_flat,
        maxiter=int(cg_iters),
        tol=float(cg_tol),
    )

    update_tree = _real_vector_to_tree(update_flat, params)
    grad_norm = _flat_norm(grad_flat)
    info = SRInfo(
        residual_norm=residual,
        relative_residual_norm=residual / (grad_norm + 1e-30),
        update_norm=_flat_norm(update_flat),
        grad_norm=grad_norm,
    )
    return update_tree, info
