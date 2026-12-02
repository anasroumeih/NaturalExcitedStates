from __future__ import annotations
from dataclasses import dataclass
from math import prod
from typing import Literal
import jax
import jax.numpy as jnp

from .lattice import toric_code_edge_index, toric_code_terms

ModelType = Literal["frozen_shared_plus_new_ffn", "ffn", "independent_ffn", "progressive_ffn", "resffn", "rbm", "toric_rbm", "cnn", "cnn_pool_ffn", "vit", "psiformer"]

@dataclass(frozen=True)

class ModelSpec:
    model: ModelType = "ffn"
    shape: tuple[int, ...] = (4, 4)
    k: int = 2
    hidden: tuple[int, ...] = (64, 64)       # FFN hidden layers
    ffn_activation: str = "tanh"               # "tanh" or bounded complex "split_tanh"
    rbm_hidden: int = 32                     # RBM hidden units per state
    channels: tuple[int, ...] = (16, 16)     # CNN channels
    kernel_size: int = 3
    cnn_ffn_pool_shape: tuple[int, int] = (2, 2)  # fixed adaptive-average pool grid
    # ViT / NetKet-tutorial-style Flax model parameters.
    vit_patch_size: int = 2
    vit_d_model: int = 64
    vit_num_layers: int = 2
    vit_num_heads: int = 4
    vit_mlp_ratio: int = 2
    vit_use_positional_embeddings: bool = True
    vit_log_amplitude_clip: float = 20.0
    # Spin-lattice PsiFormer: site tokens, attention, per-state signed amplitudes.
    psiformer_d_model: int = 64
    psiformer_num_layers: int = 2
    psiformer_num_heads: int = 4
    psiformer_mlp_ratio: int = 2
    psiformer_use_positional_embeddings: bool = True
    psiformer_use_relative_attention_bias: bool = True
    psiformer_use_spatial_readout: bool = True
    psiformer_marshall_sign: bool = False
    psiformer_pbc: bool = True
    psiformer_output_mode: str = "signed_log"
    psiformer_log_amplitude_clip: float = 15.0
    scale: float = 0.05
    n_sites: int | None = None              # actual number of spin variables
    input_channels: int = 1                 # 2 for toric-code edge variables on a 2D cell lattice
    dtype: str = "float32"                  # keep model params/input dtype consistent
    progressive_rank: int = 8                # low-rank cross-head adapters
    progressive_lateral_scale: float = 0.1  # bound on lateral contribution
    @property

    def N(self) -> int:
        if self.n_sites is not None:
            return int(self.n_sites)
        n = 1
        for x in self.shape:
            n *= x
        return n

def _dtype(spec: ModelSpec):
    return jnp.dtype(spec.dtype)

def _param_dtype(params):
    """Return dtype of the first floating parameter leaf."""
    leaves = jax.tree_util.tree_leaves(params)
    for leaf in leaves:
        if hasattr(leaf, "dtype") and jnp.issubdtype(leaf.dtype, jnp.inexact):
            return leaf.dtype
    return jnp.float32

def _vit_kwargs(spec: ModelSpec) -> dict:
    return {
        "shape": spec.shape,
        "k": spec.k,
        "input_channels": spec.input_channels,
        "patch_size": spec.vit_patch_size,
        "d_model": spec.vit_d_model,
        "num_layers": spec.vit_num_layers,
        "num_heads": spec.vit_num_heads,
        "mlp_ratio": spec.vit_mlp_ratio,
        "use_positional_embeddings": spec.vit_use_positional_embeddings,
        "dtype": spec.dtype,
    }

def _psiformer_kwargs(spec: ModelSpec) -> dict:
    return {
        "shape": spec.shape,
        "k": spec.k,
        "d_model": spec.psiformer_d_model,
        "num_layers": spec.psiformer_num_layers,
        "num_heads": spec.psiformer_num_heads,
        "mlp_ratio": spec.psiformer_mlp_ratio,
        "use_positional_embeddings": spec.psiformer_use_positional_embeddings,
        "use_relative_attention_bias": spec.psiformer_use_relative_attention_bias,
        "use_spatial_readout": spec.psiformer_use_spatial_readout,
        "marshall_sign": spec.psiformer_marshall_sign,
        "pbc": spec.psiformer_pbc,
        "output_mode": spec.psiformer_output_mode,
        "log_amplitude_clip": spec.psiformer_log_amplitude_clip,
        "dtype": spec.dtype,
        "init_scale": spec.scale,
    }


def init_model(key: jax.Array, spec: ModelSpec):
    if spec.model == "frozen_shared_plus_new_ffn":
        raise ValueError("frozen_shared_plus_new_ffn requires initial_params with frozen_shared and new_head")
    if spec.model == "ffn":
        return init_ffn(key, spec.N, spec.k, spec.hidden, spec.scale, _dtype(spec))
    if spec.model == "independent_ffn":
        return init_independent_ffn(
            key,
            spec.N,
            spec.k,
            spec.hidden,
            spec.scale,
            _dtype(spec),
        )
    if spec.model == "progressive_ffn":
        return init_progressive_ffn(key, spec)
    if spec.model == "resffn":
        return init_resffn(key, spec.N, spec.k, spec.hidden, spec.scale, _dtype(spec))
    if spec.model == "rbm":
        return init_rbm(key, spec.N, spec.k, spec.rbm_hidden, spec.scale, _dtype(spec))
    if spec.model == "toric_rbm":
        return init_toric_rbm(
            key,
            spec.shape,
            spec.k,
            spec.rbm_hidden,
            spec.scale,
            _dtype(spec),
        )
    if spec.model == "cnn":
        return init_cnn(
            key,
            spec.shape,
            spec.k,
            spec.channels,
            spec.kernel_size,
            spec.scale,
            _dtype(spec),
            input_channels=spec.input_channels,
        )
    if spec.model == "cnn_pool_ffn":
        return init_cnn_pool_ffn(
            key,
            spec.k,
            hidden=spec.hidden,
            channels=spec.channels,
            kernel_size=spec.kernel_size,
            pool_shape=spec.cnn_ffn_pool_shape,
            scale=spec.scale,
            dtype=_dtype(spec),
            input_channels=spec.input_channels,
        )
    if spec.model == "vit":
        from .vit import init_vit
        return init_vit(key, **_vit_kwargs(spec))
    if spec.model == "psiformer":
        from .psiformer import init_psiformer
        if spec.input_channels != 1 or spec.N != int(prod(spec.shape)):
            raise ValueError("psiformer currently supports site-spin Heisenberg lattices only")
        return init_psiformer(key, **_psiformer_kwargs(spec))
    raise ValueError(spec.model)

def apply_model(params, spins: jnp.ndarray, spec: ModelSpec) -> jnp.ndarray:
    if spec.model == "frozen_shared_plus_new_ffn":
        old = apply_ffn(params["frozen_shared"], spins, activation=spec.ffn_activation)
        new = apply_ffn(params["new_head"], spins, activation=spec.ffn_activation)
        return jnp.concatenate((old, new), axis=-1)
    if spec.model == "ffn":
        return apply_ffn(params, spins, activation=spec.ffn_activation)
    if spec.model == "independent_ffn":
        return apply_independent_ffn(
            params,
            spins,
            activation=spec.ffn_activation,
        )
    if spec.model == "progressive_ffn":
        return apply_progressive_ffn(
            params, spins, activation=spec.ffn_activation,
            lateral_scale=spec.progressive_lateral_scale,
        )
    if spec.model == "resffn":
        return apply_resffn(params, spins)
    if spec.model == "rbm":
        return apply_rbm(params, spins)
    if spec.model == "toric_rbm":
        return apply_toric_rbm(params, spins, spec.shape)
    if spec.model == "cnn":
        return apply_cnn(params, spins, spec.shape)
    if spec.model == "cnn_pool_ffn":
        return apply_cnn_pool_ffn(
            params,
            spins,
            spec.shape,
            pool_shape=spec.cnn_ffn_pool_shape,
            activation=spec.ffn_activation,
        )
    if spec.model == "vit":
        from .vit import apply_vit
        return apply_vit(
            params,
            spins,
            log_amplitude_clip=spec.vit_log_amplitude_clip,
            **_vit_kwargs(spec),
        )
    if spec.model == "psiformer":
        from .psiformer import apply_psiformer
        return apply_psiformer(params, spins, **_psiformer_kwargs(spec))
    raise ValueError(spec.model)

# ---------- FFN ----------

def init_ffn(
    key,
    N: int,
    k: int,
    hidden=(64, 64),
    scale: float = 0.05,
    dtype=jnp.float32,
):
    sizes = [N, *hidden, k]
    keys = jax.random.split(key, len(sizes) - 1)
    layers = []
    for n_in, n_out, kk in zip(sizes[:-1], sizes[1:], keys):
        W = scale * jax.random.normal(
            kk,
            (n_in, n_out),
            dtype=dtype,
        ) / jnp.sqrt(jnp.asarray(n_in, dtype=dtype))
        b = jnp.zeros((n_out,), dtype=dtype)
        layers.append({"W": W, "b": b})
    layers[-1]["b"] = 0.01 * jnp.arange(k, dtype=dtype)
    return {"layers": layers}

def _ffn_activation(x, activation: str):
    """Apply the selected hidden-layer activation.



    ``tanh`` preserves the historical behavior.  For complex inputs this is

    the analytic complex tanh, which has poles.



    ``split_tanh`` applies tanh independently to the real and imaginary

    components,



        f(z) = tanh(Re z) + i tanh(Im z),



    so the hidden activation is bounded by sqrt(2) and has no complex poles.

    For real-valued inputs it reduces exactly to ordinary tanh.

    """
    if activation == "tanh":
        return jnp.tanh(x)
    if activation == "split_tanh":
        if not jnp.issubdtype(x.dtype, jnp.complexfloating):
            return jnp.tanh(x)
        return jnp.tanh(jnp.real(x)) + 1j * jnp.tanh(jnp.imag(x))
    raise ValueError(
        f"Unknown FFN activation {activation!r}. "
        "Expected 'tanh' or 'split_tanh'."
    )

def apply_ffn(params, spins, activation: str = "tanh"):
    dtype = _param_dtype(params)
    x = spins.astype(dtype)
    for layer in params["layers"][:-1]:
        z = x @ layer["W"] + layer["b"]
        x = _ffn_activation(z, activation)
    # Keep the output layer linear.
    return x @ params["layers"][-1]["W"] + params["layers"][-1]["b"]

# ---------- Independent FFN heads ----------

def init_independent_ffn(
    key,
    N: int,
    k: int,
    hidden=(64, 64),
    scale: float = 0.05,
    dtype=jnp.float32,
):
    """Initialize k completely independent scalar-output FFNs.

    Each head has its own hidden layers and output layer:

        psi_i(sigma) = F_i(sigma; theta_i).

    The returned parameter tree is

        {"heads": (head_0_params, ..., head_{k-1}_params)}

    where every head has the ordinary ``init_ffn(..., k=1)`` structure.
    Consequently there are no shared trainable parameters between heads.
    """
    if k < 1:
        raise ValueError("independent_ffn requires k >= 1.")
    keys = jax.random.split(key, int(k))
    heads = tuple(
        init_ffn(
            kk,
            N,
            1,
            hidden=hidden,
            scale=scale,
            dtype=dtype,
        )
        for kk in keys
    )
    return {"heads": heads}

def apply_independent_ffn(
    params,
    spins,
    activation: str = "tanh",
):
    """Evaluate independent scalar-output FFNs and concatenate the heads.

    The external interface is identical to the shared FFN: the final axis has
    length k.  Therefore NES determinants, samplers and Ritz evaluation do not
    need architecture-specific changes.
    """
    heads = params.get("heads")
    if heads is None or len(heads) < 1:
        raise ValueError(
            "independent_ffn params must contain a non-empty 'heads' tuple."
        )
    values = tuple(
        apply_ffn(head_params, spins, activation=activation)
        for head_params in heads
    )
    return jnp.concatenate(values, axis=-1)

def independent_ffn_num_heads(params) -> int:
    """Return the number of independently parameterized FFN heads."""
    heads = params.get("heads")
    if heads is None:
        raise ValueError(
            "Expected independent_ffn params containing a 'heads' tuple."
        )
    return len(heads)

def select_independent_ffn_heads(params, head_indices):
    """Return a compact parameter tree containing only selected heads.

    This helper is intended for the later staged-training protocol.  The
    selected tree can be passed as the *only* differentiable parameter tree,
    so frozen heads need not enter the SR parameter vector or metric.
    """
    heads = params.get("heads")
    if heads is None:
        raise ValueError(
            "Expected independent_ffn params containing a 'heads' tuple."
        )
    indices = tuple(int(i) for i in head_indices)
    if not indices:
        raise ValueError("head_indices must contain at least one head.")
    if len(set(indices)) != len(indices):
        raise ValueError("head_indices must not contain duplicates.")
    if min(indices) < 0 or max(indices) >= len(heads):
        raise IndexError(
            f"Head indices {indices} are invalid for {len(heads)} heads."
        )
    return {"heads": tuple(heads[i] for i in indices)}

def replace_independent_ffn_heads(
    base_params,
    replacement_params,
    head_indices,
):
    """Replace selected heads while leaving every other head untouched."""
    base_heads = base_params.get("heads")
    replacement_heads = replacement_params.get("heads")
    if base_heads is None or replacement_heads is None:
        raise ValueError(
            "Both parameter trees must be independent_ffn trees with 'heads'."
        )
    indices = tuple(int(i) for i in head_indices)
    if len(indices) != len(replacement_heads):
        raise ValueError(
            "Number of replacement heads does not match head_indices."
        )
    if len(set(indices)) != len(indices):
        raise ValueError("head_indices must not contain duplicates.")
    if indices and (min(indices) < 0 or max(indices) >= len(base_heads)):
        raise IndexError(
            f"Head indices {indices} are invalid for {len(base_heads)} heads."
        )
    heads = list(base_heads)
    for local_index, global_index in enumerate(indices):
        heads[global_index] = replacement_heads[local_index]
    return {"heads": tuple(heads)}

def concatenate_independent_ffn_params(*param_trees):
    """Concatenate independent-FFN head trees in the supplied order.

    Example:
        params_k4 = concatenate_independent_ffn_params(params_ab, params_cd)

    If both inputs contain two heads, the result contains heads
    (A, B, C, D).
    """
    if not param_trees:
        raise ValueError("At least one independent-FFN tree is required.")
    heads = []
    for params in param_trees:
        if "heads" not in params:
            raise ValueError(
                "Expected independent_ffn params containing 'heads'."
            )
        heads.extend(params["heads"])
    if not heads:
        raise ValueError("Cannot concatenate empty independent-FFN trees.")
    return {"heads": tuple(heads)}

def shared_ffn_to_independent(params):
    """Convert a shared-trunk FFN checkpoint into independent FFN heads.

    The hidden trunk is copied into every head and output column i is sliced
    into scalar head i.  At conversion time this reproduces the original
    functions exactly (up to floating-point roundoff).  After conversion the
    heads can evolve independently.
    """
    if "layers" not in params or not params["layers"]:
        raise ValueError("Expected ordinary FFN params with a 'layers' list.")
    layers = params["layers"]
    W_out = layers[-1]["W"]
    b_out = layers[-1]["b"]
    if W_out.ndim != 2 or b_out.ndim != 1:
        raise ValueError("Unexpected ordinary FFN output-layer shapes.")
    if W_out.shape[-1] != b_out.shape[0]:
        raise ValueError("FFN output weight/bias head dimensions do not match.")
    k = int(W_out.shape[-1])
    heads = []
    for i in range(k):
        head_layers = [
            {"W": layer["W"], "b": layer["b"]}
            for layer in layers[:-1]
        ]
        head_layers.append(
            {
                "W": W_out[:, i:i + 1],
                "b": b_out[i:i + 1],
            }
        )
        heads.append({"layers": head_layers})
    return {"heads": tuple(heads)}

# ---------- Progressive independent FFN with causal gated lateral adapters ----------

def init_progressive_ffn(key, spec: ModelSpec):
    """Independent FFN heads with nonlinear, directional hidden connections.

    All incoming adapters belong to their TARGET head. Head j uses only heads
    < j, so adding a head cannot change an existing head's output. Adapters
    transfer features at the same hidden depth, not final amplitudes (the
    latter is a pure change of basis for NES and cannot improve its span).

    A lateral adapter contributes
        scale * tanh(gate) * ((h_source @ A) @ B)
    with low-rank A/B and zero-initialized gate. Therefore the model starts
    exactly equivalent to independent_ffn before learning connections.
    """
    if spec.k < 1 or not spec.hidden:
        raise ValueError("progressive_ffn requires k >= 1 and hidden layers")
    if spec.progressive_rank < 1 or spec.progressive_lateral_scale < 0:
        raise ValueError("progressive_rank must be positive and lateral_scale nonnegative")
    keys = jax.random.split(key, spec.k)
    heads = []
    dtype = _dtype(spec)
    for i, head_key in enumerate(keys):
        ffn_key, adapter_key = jax.random.split(head_key)
        base = init_ffn(ffn_key, spec.N, 1, spec.hidden, spec.scale, dtype)
        adapter_keys = jax.random.split(
            adapter_key, max(1, len(spec.hidden) * i)
        )
        lateral = []
        for layer_idx, width in enumerate(spec.hidden):
            connections = []
            for j in range(i):
                kk = adapter_keys[layer_idx * i + j]
                key_a, key_b = jax.random.split(kk)
                rank = min(spec.progressive_rank, int(width))
                A = jax.random.normal(key_a, (int(width), rank), dtype=dtype) / jnp.sqrt(float(width))
                B = jax.random.normal(key_b, (rank, int(width)), dtype=dtype) / jnp.sqrt(float(rank))
                connections.append({
                    "A": A, "B": B, "gate": jnp.zeros((), dtype=dtype),
                })
            lateral.append(tuple(connections))
        heads.append({"layers": base["layers"], "lateral": tuple(lateral)})
    return {"heads": tuple(heads)}


def apply_progressive_ffn(params, spins, activation="tanh", lateral_scale=0.1):
    """Apply causal cross-connected FFNs to inputs with arbitrary batch axes.

    The original head functions are untouched when a subsequent head is added.
    All heads are evaluated on the SAME configuration to form NES columns.
    """
    dtype = _param_dtype(params)
    inputs = spins.astype(dtype)
    head_features = []
    outputs = []
    for i, head in enumerate(params["heads"]):
        h = inputs
        features = []
        for layer_idx, layer in enumerate(head["layers"][:-1]):
            z = h @ layer["W"] + layer["b"]
            for j, adapter in enumerate(head["lateral"][layer_idx]):
                source_h = head_features[j][layer_idx]
                lateral = (source_h @ adapter["A"]) @ adapter["B"]
                z = z + lateral_scale * jnp.tanh(adapter["gate"]) * lateral
            h = _ffn_activation(z, activation)
            features.append(h)
        outputs.append(h @ head["layers"][-1]["W"] + head["layers"][-1]["b"])
        head_features.append(tuple(features))
    return jnp.concatenate(outputs, axis=-1)


def expand_progressive_ffn(params, key, spec: ModelSpec, new_k: int):
    """Append randomly initialized heads while preserving previous outputs.

    Set spec.k/new_k for the NEW total number of states. Previous heads keep
    exactly their parameter arrays (hence their already-learned wavefunctions).
    A changed K requires fresh NES bundle samplers, not reused old bundles.
    """
    from dataclasses import replace
    if spec.model != "progressive_ffn":
        raise ValueError("expand_progressive_ffn requires spec.model='progressive_ffn'")
    old_heads = tuple(params["heads"])
    if new_k <= len(old_heads):
        raise ValueError("new_k must exceed the number of existing heads")
    fresh = init_progressive_ffn(key, replace(spec, k=int(new_k)))
    return {"heads": old_heads + fresh["heads"][len(old_heads):]}

# ---------- Residual FFN ----------

def init_resffn(
    key,
    N: int,
    k: int,
    hidden=(256, 256, 256),
    scale: float = 0.02,
    dtype=jnp.float32,
):
    """Initialize a residual fully-connected ansatz.



    ``hidden`` controls the residual stack.  Its length is the number of

    residual blocks, and each entry is that block's width.  For example,

    ``hidden=(512, 512, 512)`` builds three width-512 residual blocks.

    """
    if len(hidden) < 1:
        raise ValueError("resffn requires at least one hidden width.")
    n_blocks = len(hidden)
    n_keys = 2 + 3 * n_blocks
    keys = list(jax.random.split(key, n_keys))
    stem_key = keys.pop(0)
    out_key = keys.pop(0)
    first_width = int(hidden[0])
    W_in = scale * jax.random.normal(
        stem_key,
        (N, first_width),
        dtype=dtype,
    ) / jnp.sqrt(jnp.asarray(N, dtype=dtype))
    b_in = jnp.zeros((first_width,), dtype=dtype)
    blocks = []
    current = first_width
    for width in hidden:
        width = int(width)
        k1 = keys.pop(0)
        k2 = keys.pop(0)
        kskip = keys.pop(0)
        W1 = scale * jax.random.normal(
            k1,
            (current, width),
            dtype=dtype,
        ) / jnp.sqrt(jnp.asarray(current, dtype=dtype))
        b1 = jnp.zeros((width,), dtype=dtype)
        W2 = scale * jax.random.normal(
            k2,
            (width, width),
            dtype=dtype,
        ) / jnp.sqrt(jnp.asarray(width, dtype=dtype))
        b2 = jnp.zeros((width,), dtype=dtype)
        if current == width:
            Wskip = None
        else:
            Wskip = scale * jax.random.normal(
                kskip,
                (current, width),
                dtype=dtype,
            ) / jnp.sqrt(jnp.asarray(current, dtype=dtype))
        blocks.append({"W1": W1, "b1": b1, "W2": W2, "b2": b2, "Wskip": Wskip})
        current = width
    W_out = scale * jax.random.normal(
        out_key,
        (current, k),
        dtype=dtype,
    ) / jnp.sqrt(jnp.asarray(current, dtype=dtype))
    b_out = 0.01 * jnp.arange(k, dtype=dtype)
    return {"input": {"W": W_in, "b": b_in}, "blocks": blocks, "output": {"W": W_out, "b": b_out}}

def apply_resffn(params, spins):
    dtype = _param_dtype(params)
    x = spins.astype(dtype)
    x = jnp.tanh(x @ params["input"]["W"] + params["input"]["b"])
    residual_scale = 1.0 / jnp.sqrt(jnp.asarray(len(params["blocks"]), dtype=dtype))
    for block in params["blocks"]:
        y = jnp.tanh(x @ block["W1"] + block["b1"])
        y = y @ block["W2"] + block["b2"]
        skip = x if block["Wskip"] is None else x @ block["Wskip"]
        x = jnp.tanh(skip + residual_scale * y)
    return x @ params["output"]["W"] + params["output"]["b"]

# ---------- RBM ----------

def init_rbm(
    key,
    N: int,
    k: int,
    n_hidden: int = 32,
    scale: float = 0.03,
    dtype=jnp.float32,
):
    k1, k2, k3 = jax.random.split(key, 3)
    a = scale * jax.random.normal(k1, (k, N), dtype=dtype)
    b = scale * jax.random.normal(k2, (k, n_hidden), dtype=dtype)
    W = scale * jax.random.normal(
        k3,
        (k, N, n_hidden),
        dtype=dtype,
    ) / jnp.sqrt(jnp.asarray(N, dtype=dtype))
    pref = 0.01 * jnp.arange(k, dtype=dtype)
    return {"a": a, "b": b, "W": W, "pref": pref}

def apply_rbm(params, spins):
    dtype = _param_dtype(params)
    s = spins.astype(dtype)
    visible = jnp.einsum("...n,kn->...k", s, params["a"])
    theta = jnp.einsum("...n,knh->...kh", s, params["W"]) + params["b"]
    hidden = jnp.sum(jnp.logaddexp(theta, -theta), axis=-1)
    logpsi = params["pref"] + visible + hidden
    logpsi = logpsi - jnp.log(jnp.asarray(2.0, dtype=dtype)) * params["b"].shape[-1]
    return jnp.exp(jnp.clip(logpsi, -30.0, 30.0))

# ---------- Independent RBM head selection and lattice transfer ----------

def rbm_num_heads(params) -> int:
    """Number of independently parameterized RBM wavefunctions."""
    required = {"a", "b", "W", "pref"}
    if not isinstance(params, dict) or set(params) != required:
        raise ValueError("Expected RBM params with keys 'a', 'b', 'W', 'pref'.")
    a, b, W, pref = (params[name] for name in ("a", "b", "W", "pref"))
    if a.ndim != 2 or b.ndim != 2 or W.ndim != 3 or pref.ndim != 1:
        raise ValueError("RBM parameter ranks must be (2, 2, 3, 1).")
    k, n = a.shape
    if b.shape[0] != k or W.shape != (k, n, b.shape[1]) or pref.shape != (k,):
        raise ValueError("RBM parameter head, site or hidden dimensions disagree.")
    return int(k)


def _rbm_head_indices(params, head_indices):
    k = rbm_num_heads(params)
    indices = tuple(int(i) for i in head_indices)
    if not indices or len(indices) != len(set(indices)):
        raise ValueError("Select at least one distinct RBM head index.")
    if min(indices) < 0 or max(indices) >= k:
        raise IndexError(f"RBM head indices {indices} invalid for k={k}.")
    return indices


def select_rbm_heads(params, head_indices):
    """Compact differentiable RBM tree containing only selected heads.

    Used as the parameter coordinates of Adam or the restricted NES SR metric.
    This does NOT change the k-head wavefunction used for sampling or the loss.
    """
    indices = _rbm_head_indices(params, head_indices)
    return {name: jnp.take(value, jnp.asarray(indices), axis=0)
            for name, value in params.items()}


def replace_rbm_heads(base_params, replacement_params, head_indices):
    """Scatter selected RBM parameters into the full k-head tree (JAX differentiable)."""
    indices = _rbm_head_indices(base_params, head_indices)
    if rbm_num_heads(replacement_params) != len(indices):
        raise ValueError("Replacement RBM must have one head per selected index.")
    for name in ("a", "b", "W", "pref"):
        if base_params[name].shape[1:] != replacement_params[name].shape[1:]:
            raise ValueError(f"RBM {name} shape mismatch between active and frozen heads.")
    idx = jnp.asarray(indices, dtype=jnp.int32)
    return {name: base_params[name].at[idx].set(replacement_params[name])
            for name in ("a", "b", "W", "pref")}


def expand_rbm_heads(params, key, new_k: int, *, scale: float = 0.03):
    """Append new independent RBM heads, preserving all old parameters exactly.

    After changing k, start a fresh NES sampler and optimizer state. Pass the
    returned tree as train(initial_params=...) with cfg.k=new_k.
    """
    old_k = rbm_num_heads(params)
    new_k = int(new_k)
    if new_k <= old_k:
        raise ValueError("new_k must exceed the existing number of RBM heads.")
    fresh = init_rbm(key, params["a"].shape[1], new_k - old_k,
                     params["b"].shape[1], scale, params["W"].dtype)
    return {name: jnp.concatenate((params[name], fresh[name]), axis=0)
            for name in ("a", "b", "W", "pref")}


def transfer_rbm_lattice(params, old_shape, new_shape, *,
                         protocol="periodic_linear", new_site_scale=0.01,
                         rescale_input=False, seed=0):
    """Transfer ordinary RBM parameters between 2D toric-code lattice sizes.

    Edge convention: site index = 2*(x*Ly+y)+direction, as in lattice.py.
    The local edge orientation is preserved during resizing.

    protocol:
      periodic_linear  - periodic bilinear interpolation of spatial weights
      periodic_nearest - nearest-neighbor spatial extension
      periodic_tile    - repeat spatial weights by modulo indexing
      embed_random     - preserve old (x,y) weights, randomly init added sites

    Hidden-unit weights 'b' and prefactors 'pref' are copied unchanged.
    This transfers no hard-coded Wilson sectors or toric-code projectors.
    """
    import numpy as np
    old_shape = tuple(int(v) for v in old_shape)
    new_shape = tuple(int(v) for v in new_shape)
    if (len(old_shape) != 2 or len(new_shape) != 2
            or min(old_shape + new_shape) < 1):
        raise ValueError("old_shape and new_shape must contain positive (Lx, Ly).")
    rbm_num_heads(params)
    old_x, old_y = old_shape
    new_x, new_y = new_shape
    if params["a"].shape[1] != 2 * old_x * old_y:
        raise ValueError("RBM visible dimension does not match old toric lattice.")
    if protocol not in ("periodic_linear", "periodic_nearest",
                        "periodic_tile", "embed_random"):
        raise ValueError(f"Unknown RBM transfer protocol: {protocol!r}.")
    if protocol == "embed_random" and (new_x < old_x or new_y < old_y):
        raise ValueError("embed_random requires nondecreasing lattice extents.")

    def resize_spatial(array, new_rng):
        # array shape (k, old_x, old_y, 2, [n_hidden])
        if protocol == "embed_random":
            target = new_rng.standard_normal(
                (array.shape[0], new_x, new_y, *array.shape[3:])
            ).astype(np.float64) * float(new_site_scale)
            if np.iscomplexobj(array):
                target = target + 1j * new_rng.standard_normal(target.shape) * float(new_site_scale)
            target = target.astype(array.dtype)
            target[:, :old_x, :old_y, ...] = array
            return target
        if protocol == "periodic_tile":
            ix = np.arange(new_x) % old_x
            iy = np.arange(new_y) % old_y
            return np.take(np.take(array, ix, axis=1), iy, axis=2)
        if protocol == "periodic_nearest":
            ix = np.floor(np.arange(new_x) * old_x / new_x + 0.5).astype(int) % old_x
            iy = np.floor(np.arange(new_y) * old_y / new_y + 0.5).astype(int) % old_y
            return np.take(np.take(array, ix, axis=1), iy, axis=2)
        # Bilinear periodic interpolation; wrap both axes independently.
        x = np.arange(new_x) * old_x / new_x
        y = np.arange(new_y) * old_y / new_y
        ix0 = np.floor(x).astype(int) % old_x
        iy0 = np.floor(y).astype(int) % old_y
        ix1 = (ix0 + 1) % old_x
        iy1 = (iy0 + 1) % old_y
        fx = x - np.floor(x)
        fy = y - np.floor(y)
        extra = (None,) * (array.ndim - 3)
        fx = fx[(None, slice(None), None) + extra]
        fy = fy[(None, None, slice(None)) + extra]
        def gather(ix, iy):
            return np.take(np.take(array, ix, axis=1), iy, axis=2)
        return ((1 - fx) * (1 - fy) * gather(ix0, iy0)
                + fx * (1 - fy) * gather(ix1, iy0)
                + (1 - fx) * fy * gather(ix0, iy1)
                + fx * fy * gather(ix1, iy1)).astype(array.dtype)

    rng = np.random.default_rng(seed)
    a = np.asarray(jax.device_get(params["a"]))
    W = np.asarray(jax.device_get(params["W"]))
    new_a = resize_spatial(a.reshape(a.shape[0], old_x, old_y, 2), rng)
    new_W = resize_spatial(W.reshape(W.shape[0], old_x, old_y, 2, W.shape[-1]), rng)
    if rescale_input:
        scale = np.sqrt(float(old_x * old_y) / float(new_x * new_y))
        new_a = new_a * scale
        new_W = new_W * scale
    return {
        "a": jnp.asarray(new_a.reshape(a.shape[0], 2 * new_x * new_y), dtype=params["a"].dtype),
        "W": jnp.asarray(new_W.reshape(W.shape[0], 2 * new_x * new_y, W.shape[-1]), dtype=params["W"].dtype),
        "b": params["b"],
        "pref": params["pref"],
    }

# ---------- Toric-code sector RBM ----------

def init_toric_rbm(
    key,
    shape: tuple[int, ...],
    k: int,
    n_hidden: int = 32,
    scale: float = 0.03,
    dtype=jnp.float32,
):
    """RBM heads projected into toric-code flux and Wilson-loop sectors.



    This keeps the ordinary RBM untouched and only changes the support of this

    toric-specific ansatz.  Each head is assigned a Wilson sector by ``head % 4``

    and is exactly zero outside the flux-free ``B_p=+1`` manifold.

    """
    if len(shape) != 2:
        raise ValueError("toric_rbm requires a 2D toric-code shape.")
    n_edges = 2
    for L in shape:
        n_edges *= int(L)
    return init_rbm(key, n_edges, k, n_hidden, scale, dtype)

def _toric_projectors(spins: jnp.ndarray, shape: tuple[int, ...], k: int, dtype):
    """Exact flux-free and Wilson-sector projectors for flat edge spins."""
    if len(shape) != 2:
        raise ValueError("toric_rbm requires a 2D toric-code shape.")
    Lx, Ly = int(shape[0]), int(shape[1])
    _, plaquettes_np = toric_code_terms(shape, pbc=True)
    plaquettes = jnp.asarray(plaquettes_np)
    horizontal_loop = jnp.asarray(
        [toric_code_edge_index(x, 0, 0, shape) for x in range(Lx)]
    )
    vertical_loop = jnp.asarray(
        [toric_code_edge_index(0, y, 1, shape) for y in range(Ly)]
    )
    b_p = jnp.prod(spins[:, plaquettes], axis=-1)
    flux_free = jnp.prod(0.5 * (b_p + 1.0), axis=-1).astype(dtype)
    wx = jnp.prod(spins[:, horizontal_loop], axis=-1)
    wy = jnp.prod(spins[:, vertical_loop], axis=-1)
    labels = jnp.arange(k)
    target_x = (1 - 2 * (labels & 1)).astype(dtype)
    target_y = (1 - 2 * ((labels >> 1) & 1)).astype(dtype)
    sector_x = 0.5 * (wx[:, None].astype(dtype) * target_x[None, :] + 1.0)
    sector_y = 0.5 * (wy[:, None].astype(dtype) * target_y[None, :] + 1.0)
    return flux_free[:, None] * sector_x * sector_y

def apply_toric_rbm(params, spins, shape: tuple[int, ...]):
    """Apply independent RBM heads with exact toric-code sector support."""
    dtype = _param_dtype(params)
    s = spins.astype(dtype)
    orig_batch = s.shape[:-1]
    flat = s.reshape((-1, s.shape[-1]))
    rbm_vals = apply_rbm(params, flat)
    projectors = _toric_projectors(flat, shape, rbm_vals.shape[-1], dtype)
    out = rbm_vals * projectors
    return out.reshape((*orig_batch, out.shape[-1]))

# ---------- CNN ----------

def init_cnn(
    key,
    shape: tuple[int, ...],
    k: int,
    channels=(16, 16),
    kernel_size: int = 3,
    scale: float = 0.05,
    dtype=jnp.float32,
    input_channels: int = 1,
):
    if len(shape) == 1:
        if input_channels != 1:
            raise ValueError("1D CNN currently expects input_channels=1")
    elif len(shape) != 2:
        raise ValueError("CNN supports only 1D or 2D")
    keys = jax.random.split(key, len(channels) + 1)
    convs = []
    in_ch = int(input_channels)
    for out_ch, kk in zip(channels, keys[:-1]):
        fan_in = kernel_size * kernel_size * in_ch
        W = scale * jax.random.normal(
            kk,
            (kernel_size, kernel_size, in_ch, out_ch),
            dtype=dtype,
        ) / jnp.sqrt(jnp.asarray(fan_in, dtype=dtype))
        b = jnp.zeros((out_ch,), dtype=dtype)
        convs.append({"W": W, "b": b})
        in_ch = out_ch
    Wout = scale * jax.random.normal(
        keys[-1],
        (in_ch, k),
        dtype=dtype,
    ) / jnp.sqrt(jnp.asarray(in_ch, dtype=dtype))
    bout = 0.01 * jnp.arange(k, dtype=dtype)
    return {"convs": convs, "Wout": Wout, "bout": bout}

def _periodic_conv2d(x, W, b):
    kh, kw, _, _ = W.shape
    ph, pw = kh // 2, kw // 2
    xpad = jnp.pad(x, ((0, 0), (ph, ph), (pw, pw), (0, 0)), mode="wrap")
    y = jax.lax.conv_general_dilated(
        xpad,
        W,
        window_strides=(1, 1),
        padding="VALID",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    return y + b

def apply_cnn(params, spins, shape: tuple[int, ...]):
    dtype = _param_dtype(params)
    s = spins.astype(dtype)
    orig_batch = s.shape[:-1]
    flat = s.reshape((-1, s.shape[-1]))
    input_channels = params["convs"][0]["W"].shape[2]
    if len(shape) == 1:
        if input_channels != 1:
            raise ValueError("1D CNN expects one input channel")
        x = flat.reshape((flat.shape[0], 1, shape[0], 1))
    else:
        expected = shape[0] * shape[1] * input_channels
        if flat.shape[-1] != expected:
            raise ValueError(
                f"CNN expected {expected} spins for shape={shape} and input_channels={input_channels}, "
                f"got {flat.shape[-1]}."
            )
        x = flat.reshape((flat.shape[0], shape[0], shape[1], input_channels))
    for layer in params["convs"]:
        x = jnp.tanh(_periodic_conv2d(x, layer["W"], layer["b"]))
    pooled = jnp.mean(x, axis=(1, 2))
    out = pooled @ params["Wout"] + params["bout"]
    return out.reshape((*orig_batch, out.shape[-1]))

# ---------- CNN -> adaptive pooling -> FFN ----------

def init_cnn_pool_ffn(
    key,
    k: int,
    hidden=(64, 64),
    channels=(16,),
    kernel_size: int = 3,
    pool_shape: tuple[int, int] = (2, 2),
    scale: float = 0.05,
    dtype=jnp.float32,
    input_channels: int = 2,
):
    """Initialize a size-transferable CNN -> pooling -> FFN ansatz.



    Architecture:

        periodic CNN stack

        -> adaptive average pooling to a FIXED spatial grid

        -> flatten

        -> ordinary FFN hidden stack

        -> k linear output heads



    Because ``pool_shape`` and ``channels[-1]`` are fixed, the first dense

    layer has the same shape for 2x2, 3x3, 4x4, ... lattices. Therefore all

    trainable parameters can be copied exactly when changing lattice size.

    Only the parameter-free pooling operation changes how the LxL feature map

    is reduced to the fixed grid.

    """
    if len(channels) < 1:
        raise ValueError("cnn_pool_ffn requires at least one CNN channel width.")
    if len(hidden) < 1:
        raise ValueError("cnn_pool_ffn requires at least one FFN hidden width.")
    if len(pool_shape) != 2 or min(pool_shape) < 1:
        raise ValueError("cnn_ffn_pool_shape must be a positive 2D shape.")
    n_conv = len(channels)
    dense_sizes = [
        int(pool_shape[0]) * int(pool_shape[1]) * int(channels[-1]),
        *[int(h) for h in hidden],
        int(k),
    ]
    n_dense = len(dense_sizes) - 1
    keys = list(jax.random.split(key, n_conv + n_dense))
    conv_keys = keys[:n_conv]
    dense_keys = keys[n_conv:]
    convs = []
    in_ch = int(input_channels)
    for out_ch, kk in zip(channels, conv_keys):
        out_ch = int(out_ch)
        fan_in = kernel_size * kernel_size * in_ch
        W = scale * jax.random.normal(
            kk,
            (kernel_size, kernel_size, in_ch, out_ch),
            dtype=dtype,
        ) / jnp.sqrt(jnp.asarray(fan_in, dtype=dtype))
        b = jnp.zeros((out_ch,), dtype=dtype)
        convs.append({"W": W, "b": b})
        in_ch = out_ch
    layers = []
    for n_in, n_out, kk in zip(
        dense_sizes[:-1],
        dense_sizes[1:],
        dense_keys,
    ):
        W = scale * jax.random.normal(
            kk,
            (n_in, n_out),
            dtype=dtype,
        ) / jnp.sqrt(jnp.asarray(n_in, dtype=dtype))
        b = jnp.zeros((n_out,), dtype=dtype)
        layers.append({"W": W, "b": b})
    layers[-1]["b"] = 0.01 * jnp.arange(k, dtype=dtype)
    return {"convs": convs, "layers": layers}

def _adaptive_avg_pool2d(
    x: jnp.ndarray,
    output_shape: tuple[int, int],
) -> jnp.ndarray:
    """Adaptive average pooling for NHWC arrays.



    This is the same basic binning rule used by adaptive-average pooling:

    output bin i covers



        floor(i * L / L_out) : ceil((i+1) * L / L_out).



    For the pipeline used here:

        2x2 -> 2x2 : identity-size bins

        3x3 -> 2x2 : overlapping 2-site bins

        4x4 -> 2x2 : exact 2x2 block averages



    The operation is parameter-free and differentiable.

    """
    if x.ndim != 4:
        raise ValueError(f"Expected NHWC rank-4 input, got shape {x.shape}.")
    out_h, out_w = int(output_shape[0]), int(output_shape[1])
    H, W = int(x.shape[1]), int(x.shape[2])
    rows = []
    for oh in range(out_h):
        h0 = (oh * H) // out_h
        h1 = ((oh + 1) * H + out_h - 1) // out_h
        cols = []
        for ow in range(out_w):
            w0 = (ow * W) // out_w
            w1 = ((ow + 1) * W + out_w - 1) // out_w
            pooled = jnp.mean(
                x[:, h0:h1, w0:w1, :],
                axis=(1, 2),
            )
            cols.append(pooled)
        rows.append(jnp.stack(cols, axis=1))
    return jnp.stack(rows, axis=1)

def apply_cnn_pool_ffn(
    params,
    spins,
    shape: tuple[int, ...],
    *,
    pool_shape: tuple[int, int] = (2, 2),
    activation: str = "tanh",
):
    """Apply periodic CNN -> fixed adaptive pool -> FFN.



    ``activation`` is used for BOTH convolutional and dense hidden layers.

    Thus complex runs can safely use ``split_tanh`` everywhere and avoid

    reintroducing analytic-complex-tanh poles in the CNN stage.

    """
    if len(shape) != 2:
        raise ValueError("cnn_pool_ffn currently requires a 2D lattice.")
    dtype = _param_dtype(params)
    s = spins.astype(dtype)
    orig_batch = s.shape[:-1]
    flat = s.reshape((-1, s.shape[-1]))
    input_channels = params["convs"][0]["W"].shape[2]
    expected = int(shape[0]) * int(shape[1]) * int(input_channels)
    if flat.shape[-1] != expected:
        raise ValueError(
            f"cnn_pool_ffn expected {expected} spins for shape={shape} "
            f"and input_channels={input_channels}, got {flat.shape[-1]}."
        )
    x = flat.reshape(
        (
            flat.shape[0],
            int(shape[0]),
            int(shape[1]),
            int(input_channels),
        )
    )
    for layer in params["convs"]:
        z = _periodic_conv2d(x, layer["W"], layer["b"])
        x = _ffn_activation(z, activation)
    x = _adaptive_avg_pool2d(x, pool_shape)
    x = x.reshape((x.shape[0], -1))
    for layer in params["layers"][:-1]:
        z = x @ layer["W"] + layer["b"]
        x = _ffn_activation(z, activation)
    out = x @ params["layers"][-1]["W"] + params["layers"][-1]["b"]
    return out.reshape((*orig_batch, out.shape[-1]))
