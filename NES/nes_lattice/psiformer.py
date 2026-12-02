"""PsiFormer-inspired, real signed neural quantum states for Heisenberg lattices.

This is an adaptation of the *architecture* from the Natural Excited States
paper, not its continuous-electron, determinant-of-orbitals wavefunction.

Each spin is one token; token interactions are handled by multi-head
self-attention, layer normalization, residual connections and tanh MLPs.
Per-head attentive pooling gives k scalar wavefunctions on the SAME spin
configuration. NES constructs its separate k x k NES determinant elsewhere.

The amplitudes can change sign and pass through zero. An optional Marshall
sign factor is only a *gauge preference*, never a hard restriction on the
signs of excited states. No hard-coded Sz, spatial or spin symmetrization is
imposed on the learned residual wavefunctions.

Implementation is pure JAX: it does not require the optional Flax dependency.
"""

from __future__ import annotations

from math import prod, sqrt

import jax
import jax.numpy as jnp
import numpy as np


def _check(
    shape: tuple[int, ...], *, k: int, d_model: int, num_layers: int,
    num_heads: int, mlp_ratio: int, pbc: bool, marshall_sign: bool,
    dtype: str, output_mode: str, log_amplitude_clip: float,
):
    shape = tuple(int(v) for v in shape)
    if len(shape) not in (1, 2) or not shape or min(shape) < 2:
        raise ValueError("PsiFormer supports 1D/2D Heisenberg lattices, lengths >= 2.")
    if min(k, d_model, num_layers, num_heads, mlp_ratio) < 1:
        raise ValueError("k, d_model, num_layers, num_heads, mlp_ratio must be positive.")
    if d_model % num_heads:
        raise ValueError("psiformer_d_model must be divisible by psiformer_num_heads.")
    if output_mode not in ("signed_log", "linear"):
        raise ValueError("psiformer_output_mode must be 'signed_log' or 'linear'.")
    if not np.isfinite(log_amplitude_clip) or log_amplitude_clip <= 0:
        raise ValueError("psiformer_log_amplitude_clip must be finite and positive.")
    if jnp.dtype(dtype).kind != "f":
        raise ValueError("PsiFormer currently requires real float32 or float64 parameters.")
    if marshall_sign and pbc and any(length % 2 for length in shape):
        raise ValueError("Marshall sign for periodic AFM requires even lattice lengths.")
    return shape


def _relative_distances(shape: tuple[int, ...], pbc: bool) -> tuple[np.ndarray, int]:
    """Symmetric pairwise lattice-distance class, flattened to 0..nclasses-1."""
    coords = np.asarray(list(np.ndindex(*shape)), dtype=np.int32)
    diff = np.abs(coords[:, None, :] - coords[None, :, :])
    if pbc:
        extent = np.asarray(shape, dtype=np.int32)
        diff = np.minimum(diff, extent[None, None, :] - diff)
    sizes = [L // 2 + 1 if pbc else L for L in shape]
    labels = np.zeros(diff.shape[:2], dtype=np.int32)
    for axis, size in enumerate(sizes):
        labels = labels * size + diff[..., axis]
    return labels, int(prod(sizes))


def _marshall_mask(shape: tuple[int, ...]) -> np.ndarray:
    coords = np.asarray(list(np.ndindex(*shape)), dtype=np.int32)
    return (np.sum(coords, axis=-1) % 2 == 0).astype(np.int32)


def _layer_norm(x, scale, bias, eps=1e-5):
    mu = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean((x - mu) ** 2, axis=-1, keepdims=True)
    return ((x - mu) * jax.lax.rsqrt(var + eps)) * scale + bias


def init_psiformer(
    key: jax.Array, *, shape: tuple[int, ...], k: int = 2,
    d_model: int = 64, num_layers: int = 2, num_heads: int = 4,
    mlp_ratio: int = 2, use_positional_embeddings: bool = True,
    use_relative_attention_bias: bool = True, use_spatial_readout: bool = True,
    marshall_sign: bool = False,
    pbc: bool = True, output_mode: str = "signed_log",
    log_amplitude_clip: float = 15.0, dtype: str = "float32",
    init_scale: float = 0.05,
):
    """Initialize JAX PyTree with independent output heads and a shared trunk."""
    shape = _check(
        shape, k=k, d_model=d_model, num_layers=num_layers,
        num_heads=num_heads, mlp_ratio=mlp_ratio, pbc=pbc,
        marshall_sign=marshall_sign, dtype=dtype, output_mode=output_mode,
        log_amplitude_clip=log_amplitude_clip,
    )
    if not np.isfinite(init_scale) or init_scale <= 0:
        raise ValueError("PsiFormer init_scale must be finite and positive.")
    dt = jnp.dtype(dtype)
    n = int(prod(shape))
    _, nclasses = _relative_distances(shape, pbc)
    mlp_dim = d_model * mlp_ratio

    def split_key():
        nonlocal key
        key, subkey = jax.random.split(key)
        return subkey

    def weight(rows, cols, gain=1.0):
        return jax.random.normal(split_key(), (rows, cols), dtype=dt) * (
            gain / sqrt(float(rows))
        )

    def norm():
        return {"scale": jnp.ones((d_model,), dt), "bias": jnp.zeros((d_model,), dt)}

    layers = []
    for _ in range(num_layers):
        layer = {
            "attn_norm": norm(),
            "mlp_norm": norm(),
            "qkv_W": weight(d_model, 3 * d_model),
            "qkv_b": jnp.zeros((3 * d_model,), dt),
            "attn_W": weight(d_model, d_model),
            "attn_b": jnp.zeros((d_model,), dt),
            "mlp_W1": weight(d_model, mlp_dim),
            "mlp_b1": jnp.zeros((mlp_dim,), dt),
            "mlp_W2": weight(mlp_dim, d_model),
            "mlp_b2": jnp.zeros((d_model,), dt),
        }
        if use_relative_attention_bias:
            layer["relative_bias"] = (
                0.01 * jax.random.normal(split_key(), (num_heads, nclasses), dtype=dt)
            )
        layers.append(layer)

    params = {
        "spin_W": weight(1, d_model, gain=1.0),
        "spin_b": jnp.zeros((d_model,), dt),
        "layers": tuple(layers),
        "final_norm": norm(),
        # Per-state pooling queries and per-state output projections prevent
        # identical rows in the NES amplitude matrix at initialization.
        "pool_queries": init_scale * jax.random.normal(split_key(), (k, d_model), dtype=dt),
        "head_W": (init_scale / sqrt(float(d_model))) * jax.random.normal(
            split_key(), (k, d_model, 2 if output_mode == "signed_log" else 1), dtype=dt
        ),
        "head_b": jnp.zeros((k, 2 if output_mode == "signed_log" else 1), dt),
    }
    # A spatially resolved skip readout is important in fixed-Sz sectors:
    # a purely mean-pooled initial representation can depend almost only
    # on total magnetization and make multiple NES heads nearly collinear.
    if use_spatial_readout:
        params["site_readout_W"] = (0.2 / sqrt(float(n * d_model))) * jax.random.normal(
            split_key(), (k, n, d_model, 2 if output_mode == "signed_log" else 1), dtype=dt
        )
    if use_positional_embeddings:
        params["position_embedding"] = init_scale * jax.random.normal(
            split_key(), (n, d_model), dtype=dt
        )
    return params


def apply_psiformer(
    params, spins: jax.Array, *, shape: tuple[int, ...], k: int = 2,
    d_model: int = 64, num_layers: int = 2, num_heads: int = 4,
    mlp_ratio: int = 2, use_positional_embeddings: bool = True,
    use_relative_attention_bias: bool = True, use_spatial_readout: bool = True,
    marshall_sign: bool = False,
    pbc: bool = True, output_mode: str = "signed_log",
    log_amplitude_clip: float = 15.0, dtype: str = "float32",
    init_scale: float = 0.05,
) -> jax.Array:
    """Compute signed amplitudes with shape ``spins.shape[:-1] + (k,)``.

    Input spins are ±1 as in the NES Heisenberg computational basis.
    Works with single configurations, batches, and NES bundles of shape
    (batch, k, N), and is fully JIT/differentiation compatible.
    """
    shape = tuple(shape)
    n = int(prod(shape))
    if spins.shape[-1] != n:
        raise ValueError(f"PsiFormer needs {n} spin variables for shape={shape}, got {spins.shape[-1]}")
    dt = params["spin_W"].dtype
    original_shape = spins.shape[:-1]
    x = jnp.asarray(spins, dtype=dt).reshape((-1, n))
    flat_spins = x
    x = x[..., None] @ params["spin_W"] + params["spin_b"]
    if use_positional_embeddings:
        x = x + params["position_embedding"][None, :, :]

    # Geometry is an untrained JAX constant, independent of spin variables.
    pair_classes = None
    if use_relative_attention_bias:
        pair_classes = jnp.asarray(_relative_distances(shape, pbc)[0])
    head_dim = d_model // num_heads
    for layer in params["layers"]:
        y = _layer_norm(x, **layer["attn_norm"])
        qkv = y @ layer["qkv_W"] + layer["qkv_b"]
        q, kk, v = jnp.split(qkv, 3, axis=-1)
        q = q.reshape((-1, n, num_heads, head_dim))
        kk = kk.reshape((-1, n, num_heads, head_dim))
        v = v.reshape((-1, n, num_heads, head_dim))
        scores = jnp.einsum("bihd,bjhd->bhij", q, kk) * (head_dim ** -0.5)
        if use_relative_attention_bias:
            pair_bias = jnp.take(layer["relative_bias"], pair_classes, axis=1)
            scores = scores + pair_bias[None, ...]
        weights = jax.nn.softmax(scores, axis=-1)
        y = jnp.einsum("bhij,bjhd->bihd", weights, v).reshape((-1, n, d_model))
        x = x + y @ layer["attn_W"] + layer["attn_b"]
        y = _layer_norm(x, **layer["mlp_norm"])
        y = jnp.tanh(y @ layer["mlp_W1"] + layer["mlp_b1"])
        x = x + y @ layer["mlp_W2"] + layer["mlp_b2"]
    x = _layer_norm(x, **params["final_norm"])

    # Separate attention-based readout for each NES wavefunction.
    scores = jnp.einsum("bnd,kd->bkn", x, params["pool_queries"]) * (d_model ** -0.5)
    pool_weights = jax.nn.softmax(scores, axis=-1)
    pooled = jnp.einsum("bkn,bnd->bkd", pool_weights, x)
    raw = (
        jnp.einsum("bkd,kdo->bko", pooled, params["head_W"])
        + (jnp.einsum("bnd,kndo->bko", x, params["site_readout_W"])
           if use_spatial_readout else 0.0)
        + params["head_b"]
    )
    if output_mode == "signed_log":
        # A learnable, unrestricted residual sign for EACH state. Do not use
        # exp(logpsi) alone: it would exclude excited-state sign changes.
        log_magnitude = jnp.clip(raw[..., 0], -log_amplitude_clip, log_amplitude_clip)
        psi = jnp.exp(log_magnitude) * jnp.tanh(raw[..., 1])
    elif output_mode == "linear":
        psi = raw[..., 0]
    else:
        raise ValueError(f"Unknown PsiFormer output_mode: {output_mode}")
    if marshall_sign:
        mask = jnp.asarray(_marshall_mask(shape), dtype=jnp.int32)
        n_down_A = jnp.sum((flat_spins < 0).astype(jnp.int32) * mask[None, :], axis=-1)
        factor = jnp.where(n_down_A % 2 == 0, 1.0, -1.0).astype(dt)
        psi = psi * factor[:, None]
    return psi.reshape((*original_shape, k))
