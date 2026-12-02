from __future__ import annotations

import jax
import jax.numpy as jnp


def tree_zeros_like(tree):
    return jax.tree_util.tree_map(jnp.zeros_like, tree)


def _real_zeros_like(x):
    """Real zero array matching the real precision of x."""
    if jnp.issubdtype(x.dtype, jnp.complexfloating):
        return jnp.zeros(x.shape, dtype=jnp.real(x).dtype)
    return jnp.zeros_like(x)


def init_adam(params):
    """Adam state that is safe for both real and complex parameters.

    The first moment has the same dtype as the parameters.  The second moment
    is real and stores |g|^2 for complex parameters.
    """
    return {
        "m": tree_zeros_like(params),
        "v": jax.tree_util.tree_map(_real_zeros_like, params),
        "t": jnp.array(0),
    }


def _descent_gradient(g):
    """Convert JAX's complex real-loss gradient to a descent direction.

    For a real scalar f(z), JAX returns df/dx - i df/dy.  The complex vector
    corresponding to the ordinary real-coordinate gradient is therefore its
    complex conjugate.  For real gradients this is a no-op.
    """
    if jnp.issubdtype(g.dtype, jnp.complexfloating):
        return jnp.conj(g)
    return g


def adam_step(
    params,
    grads,
    opt,
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
):
    grads = jax.tree_util.tree_map(_descent_gradient, grads)

    t = opt["t"] + 1
    m = jax.tree_util.tree_map(
        lambda m0, g: beta1 * m0 + (1.0 - beta1) * g,
        opt["m"],
        grads,
    )
    v = jax.tree_util.tree_map(
        lambda v0, g: beta2 * v0 + (1.0 - beta2) * jnp.abs(g) ** 2,
        opt["v"],
        grads,
    )

    mhat = jax.tree_util.tree_map(
        lambda x: x / (1.0 - beta1**t),
        m,
    )
    vhat = jax.tree_util.tree_map(
        lambda x: x / (1.0 - beta2**t),
        v,
    )

    params = jax.tree_util.tree_map(
        lambda p, mm, vv: p - lr * mm / (jnp.sqrt(vv) + eps),
        params,
        mhat,
        vhat,
    )
    return params, {"m": m, "v": v, "t": t}


def clip_grads(grads, max_norm: float | None):
    """Global Euclidean norm clipping for real or complex PyTrees."""
    if max_norm is None or max_norm <= 0:
        return grads, jnp.array(0.0)

    leaves = jax.tree_util.tree_leaves(grads)
    norm_sq = sum(
        [jnp.sum(jnp.abs(x) ** 2) for x in leaves],
        start=jnp.asarray(0.0),
    )
    norm = jnp.sqrt(norm_sq + 1e-12)
    scale = jnp.minimum(1.0, max_norm / (norm + 1e-12))
    return jax.tree_util.tree_map(lambda g: scale * g, grads), norm
