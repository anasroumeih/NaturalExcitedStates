from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp

from .nes import batch_logabsdet


def resolve_n_sites(shape: tuple[int, ...], n_sites: int | None = None) -> int:
    if n_sites is not None:
        return int(n_sites)

    n = 1
    for length in shape:
        n *= int(length)
    return n


def safe_rate(num: jnp.ndarray, den: jnp.ndarray) -> jnp.ndarray:
    zero = jnp.asarray(0.0, dtype=jnp.float32)
    return jnp.where(den > 0.0, num / den, zero)


def run_dynamic_warmup(
    step_fn: Callable,
    carry,
    key,
    n_steps: jnp.ndarray,
    *,
    metrics_size: int,
):
    """Run a dynamically sized warm-up loop with a disjoint PRNG stream.

    ``n_steps`` may be zero, which is how persistent chains skip warm-up after
    their first call. ``jax.random.fold_in`` avoids allocating a potentially
    large array of warm-up keys and obeys JAX's single-use-key discipline.
    """
    n_steps = jnp.asarray(n_steps, dtype=jnp.int32)
    metrics0 = jnp.zeros((metrics_size,), dtype=jnp.float32)

    def body(index, state):
        current_carry, metrics = state
        step_key = jax.random.fold_in(key, index)
        current_carry, step_metrics = step_fn(current_carry, step_key)
        return current_carry, metrics + step_metrics

    return jax.lax.fori_loop(
        0,
        n_steps,
        body,
        (carry, metrics0),
    )


def toric_move_metrics(
    accept: jnp.ndarray,
    is_star: jnp.ndarray,
    is_loop: jnp.ndarray,
    is_single: jnp.ndarray,
) -> jnp.ndarray:
    """Return accumulated toric move counters for one proposal step.

    Layout:
        accepted, attempted,
        accepted_star, attempted_star,
        accepted_loop, attempted_loop,
        accepted_single, attempted_single.
    """
    accept_f = accept.astype(jnp.float32)
    star_f = is_star.astype(jnp.float32)
    loop_f = is_loop.astype(jnp.float32)
    single_f = is_single.astype(jnp.float32)
    total = jnp.asarray(accept.shape[0], dtype=jnp.float32)

    return jnp.stack(
        [
            jnp.sum(accept_f),
            total,
            jnp.sum(accept_f * star_f),
            jnp.sum(star_f),
            jnp.sum(accept_f * loop_f),
            jnp.sum(loop_f),
            jnp.sum(accept_f * single_f),
            jnp.sum(single_f),
        ]
    )


def toric_metrics_to_stats(
    metrics: jnp.ndarray,
    prefix: str = "",
) -> dict[str, jnp.ndarray]:
    return {
        f"{prefix}accept_rate": safe_rate(metrics[0], metrics[1]),
        f"{prefix}star_accept_rate": safe_rate(metrics[2], metrics[3]),
        f"{prefix}loop_accept_rate": safe_rate(metrics[4], metrics[5]),
        f"{prefix}single_flip_accept_rate": safe_rate(metrics[6], metrics[7]),
        f"{prefix}star_move_fraction": safe_rate(metrics[3], metrics[1]),
        f"{prefix}loop_move_fraction": safe_rate(metrics[5], metrics[1]),
        f"{prefix}single_flip_move_fraction": safe_rate(metrics[7], metrics[1]),
        f"{prefix}pair_flip_accept_rate": jnp.asarray(0.0, dtype=jnp.float32),
        f"{prefix}pair_flip_move_fraction": jnp.asarray(0.0, dtype=jnp.float32),
    }


def generic_move_metrics(
    accept: jnp.ndarray,
    attempted: jnp.ndarray,
    is_single: bool,
) -> jnp.ndarray:
    """Return accepted and attempted counters for a generic proposal step."""
    accept_f = accept.astype(jnp.float32)
    attempted_f = attempted.astype(jnp.float32)
    accepted = jnp.sum(accept_f * attempted_f)
    n_attempted = jnp.sum(attempted_f)

    if is_single:
        return jnp.stack(
            [
                accepted,
                n_attempted,
                accepted,
                n_attempted,
                jnp.asarray(0.0, dtype=jnp.float32),
                jnp.asarray(0.0, dtype=jnp.float32),
            ]
        )

    return jnp.stack(
        [
            accepted,
            n_attempted,
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
            accepted,
            n_attempted,
        ]
    )


def generic_metrics_to_stats(
    metrics: jnp.ndarray,
    prefix: str = "",
) -> dict[str, jnp.ndarray]:
    total = metrics[1]
    return {
        f"{prefix}accept_rate": safe_rate(metrics[0], total),
        f"{prefix}single_flip_accept_rate": safe_rate(metrics[2], metrics[3]),
        f"{prefix}pair_flip_accept_rate": safe_rate(metrics[4], metrics[5]),
        f"{prefix}single_flip_move_fraction": safe_rate(metrics[3], total),
        f"{prefix}pair_flip_move_fraction": safe_rate(metrics[5], total),
        f"{prefix}star_accept_rate": jnp.asarray(0.0, dtype=jnp.float32),
        f"{prefix}loop_accept_rate": jnp.asarray(0.0, dtype=jnp.float32),
        f"{prefix}star_move_fraction": jnp.asarray(0.0, dtype=jnp.float32),
        f"{prefix}loop_move_fraction": jnp.asarray(0.0, dtype=jnp.float32),
    }


def initialize_valid_bundles_from_initializer(
    apply_fun,
    params,
    key,
    initializer: Callable,
    *,
    max_retries: int = 50,
):
    """Draw bundles until every determinant is finite.

    The initializer is sampler-specific. This helper never modifies the
    determinant or adds jitter; it only redraws invalid initial bundles.
    """
    key, key_init = jax.random.split(key)
    bundles = initializer(key_init)

    for _ in range(max_retries):
        invalid = ~jnp.isfinite(batch_logabsdet(apply_fun, params, bundles))
        if not bool(jnp.any(invalid)):
            return bundles, key

        key, key_replace = jax.random.split(key)
        replacement = initializer(key_replace)
        bundles = jnp.where(invalid[:, None, None], replacement, bundles)

    raise RuntimeError("Could not draw finite-det NES bundles at initialization.")
