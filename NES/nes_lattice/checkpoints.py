from __future__ import annotations

import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


CHECKPOINT_FORMAT_VERSION = 2


def _is_array_like(x):
    return isinstance(x, (np.ndarray, np.generic)) or (
        hasattr(x, "shape") and hasattr(x, "dtype")
    )


def _to_host_leaf(x):
    if _is_array_like(x):
        return np.asarray(jax.device_get(x))
    return x


def _to_jax_leaf(x):
    if isinstance(x, np.ndarray):
        return jnp.asarray(x)
    if isinstance(x, np.generic):
        return x.item()
    return x


def _to_host_tree(tree):
    if tree is None:
        return None
    return jax.tree_util.tree_map(_to_host_leaf, tree)


def _to_jax_tree(tree):
    if tree is None:
        return None
    return jax.tree_util.tree_map(_to_jax_leaf, tree)


def sampler_state_from_train_state(train_state: dict | None) -> dict | None:
    """Extract the persistent stochastic state from train()'s returned state."""
    if not train_state:
        return None
    excluded = {"params", "opt", "step"}
    out = {
        key: value
        for key, value in train_state.items()
        if key not in excluded
    }
    return out or None


def train_state_from_checkpoint(payload: dict) -> dict:
    """Rebuild the state dictionary accepted by nes_lattice.train.train()."""
    state = {
        "params": payload["params"],
        "opt": payload.get("opt"),
        "step": int(payload["step"]),
    }
    sampler_state = payload.get("sampler_state")
    if sampler_state:
        state.update(sampler_state)
    return state


def save_checkpoint(
    path,
    params,
    step: int,
    *,
    opt=None,
    sampler_state: dict | None = None,
    metadata: dict | None = None,
    **extra_metadata,
):
    """
    Save model, optimizer and persistent sampler state atomically.

    Extra keyword arguments are merged into metadata for compatibility with
    older transfer scripts that used save_checkpoint(..., protocol=..., L=...).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    merged_metadata = {}
    if metadata is not None:
        merged_metadata.update(dict(metadata))
    merged_metadata.update(extra_metadata)

    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "params": _to_host_tree(params),
        "opt": _to_host_tree(opt),
        "step": int(step),
        "sampler_state": _to_host_tree(sampler_state),
        "metadata": merged_metadata,
    }

    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)
    return path


def load_checkpoint(path):
    """Load new checkpoints and old params/step-only NES checkpoints."""
    path = Path(path)
    with path.open("rb") as f:
        payload = pickle.load(f)

    if "params" not in payload or "step" not in payload:
        raise ValueError(f"Invalid checkpoint payload in {path}")

    payload["params"] = _to_jax_tree(payload["params"])
    payload["opt"] = _to_jax_tree(payload.get("opt"))
    payload["sampler_state"] = _to_jax_tree(payload.get("sampler_state"))
    payload.setdefault("metadata", {})
    payload.setdefault("format_version", 1)
    return payload
