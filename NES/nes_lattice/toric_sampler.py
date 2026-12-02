from __future__ import annotations

import jax
import jax.numpy as jnp

from .lattice import toric_code_move_masks
from .nes import batch_logabsdet
from .sampler_common import (
    initialize_valid_bundles_from_initializer,
    resolve_n_sites,
    run_dynamic_warmup,
    toric_metrics_to_stats,
    toric_move_metrics,
)


def _toric_masks(shape: tuple[int, ...]):
    """Return JAX star and noncontractible-loop masks."""
    star_masks_np, loop_masks_np = toric_code_move_masks(shape)
    return (
        jnp.asarray(star_masks_np, dtype=jnp.int8),
        jnp.asarray(loop_masks_np, dtype=jnp.int8),
    )


def _flip_by_mask(configs: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
    factor = (1 - 2 * mask).astype(configs.dtype)
    return configs * factor


def _validate_probs(loop_prob: float, single_flip_prob: float) -> None:
    if not (0.0 <= loop_prob <= 1.0):
        raise ValueError("toric_loop_prob must lie in [0, 1].")
    if not (0.0 <= single_flip_prob <= 1.0):
        raise ValueError("toric_single_flip_prob must lie in [0, 1].")
    if loop_prob + single_flip_prob > 1.0:
        raise ValueError(
            "toric_loop_prob + toric_single_flip_prob must be <= 1. "
            "The remaining probability is used for star moves."
        )


def configs_from_star_orbit(
    key,
    n_configs: int,
    shape: tuple[int, ...],
    sector_bits: jnp.ndarray | None = None,
):
    """Generate flux-free configurations from star products and loop sectors."""
    star_masks, loop_masks = _toric_masks(shape)
    n_stars, _ = star_masks.shape

    key_star, key_sector = jax.random.split(key)
    star_bits = jax.random.bernoulli(
        key_star,
        0.5,
        shape=(n_configs, n_stars),
    ).astype(jnp.int32)
    parity = (star_bits @ star_masks.astype(jnp.int32)) % 2

    if sector_bits is None:
        sector_bits = jax.random.bernoulli(
            key_sector,
            0.5,
            shape=(n_configs, 2),
        ).astype(jnp.int32)
    else:
        sector_bits = jnp.asarray(sector_bits, dtype=jnp.int32)
        expected = (n_configs, 2)
        if sector_bits.shape != expected:
            raise ValueError(
                f"sector_bits must have shape {expected}, got {sector_bits.shape}."
            )

    parity = (parity + sector_bits @ loop_masks.astype(jnp.int32)) % 2
    return (1 - 2 * parity).astype(jnp.int8)


def init_bundles(
    key,
    n_chains: int,
    k: int,
    shape: tuple[int, ...],
    cover_sectors: bool = True,
):
    """Initialize flux-free toric bundles.

    With ``cover_sectors=True``, replicas in each bundle are deliberately
    distributed over distinct Wilson sectors as far as k permits. With False,
    every replica receives an independently random sector label.

    For genuinely random full-Hilbert-space initialization use
    ``sampler='generic'`` in ``TrainConfig`` instead of this toric sampler.
    """
    key_sector, key_configs = jax.random.split(key)

    if cover_sectors:
        offsets = jax.random.randint(key_sector, (n_chains,), 0, 4)
        labels = (offsets[:, None] + jnp.arange(k)[None, :]) % 4
    else:
        labels = jax.random.randint(key_sector, (n_chains, k), 0, 4)

    sector_bits = jnp.stack(
        [labels & 1, (labels >> 1) & 1],
        axis=-1,
    ).reshape(n_chains * k, 2)

    configs = configs_from_star_orbit(
        key_configs,
        n_chains * k,
        shape,
        sector_bits=sector_bits,
    )
    return configs.reshape(n_chains, k, -1)


def initialize_valid_bundles(
    apply_fun,
    params,
    key,
    n_chains: int,
    k: int,
    shape: tuple[int, ...],
    cover_sectors: bool = True,
    max_retries: int = 50,
):
    def initializer(subkey):
        return init_bundles(
            subkey,
            n_chains,
            k,
            shape,
            cover_sectors=cover_sectors,
        )

    return initialize_valid_bundles_from_initializer(
        apply_fun,
        params,
        key,
        initializer,
        max_retries=max_retries,
    )


def init_configs(
    key,
    n_chains: int,
    shape: tuple[int, ...],
):
    """Initialize flux-free ordinary chains for Ritz-span evaluation."""
    return configs_from_star_orbit(key, n_chains, shape)


def make_bundle_sampler(
    apply_fun,
    shape: tuple[int, ...],
    k: int,
    n_chains: int,
    n_samples: int,
    sweep_steps: int,
    burn_in: int,
    n_sites: int | None = None,
    loop_prob: float = 0.10,
    single_flip_prob: float = 0.0,
):
    """Toric-specific determinant-weighted Metropolis sampler.

    Each proposal selects one replica and attempts exactly one star, winding
    loop, or optional single-edge move. Because a bundle contains ``k``
    replicas, configured sweep and burn-in counts are interpreted per replica
    and multiplied by ``k`` internally.

    Chains are persistent. The configured burn-in runs only on the first call
    to the returned sampler. Call ``sample.reset_warmup()`` to request it again.
    """
    _validate_probs(loop_prob, single_flip_prob)
    N = resolve_n_sites(shape, n_sites)
    star_masks, loop_masks = _toric_masks(shape)
    n_stars = int(star_masks.shape[0])
    effective_sweep_steps = max(1, int(k) * int(sweep_steps))
    effective_burn_in = max(0, int(k) * int(burn_in))

    @jax.jit
    def sample_impl(params, key, bundles, warmup_steps):
        def step_with_params(carry, step_key):
            bundles, logabs = carry
            C = bundles.shape[0]
            rows = jnp.arange(C)

            (
                key_rep,
                key_kind,
                key_star,
                key_loop,
                key_site,
                key_u,
            ) = jax.random.split(step_key, 6)

            reps = jax.random.randint(key_rep, (C,), 0, k)
            move_u = jax.random.uniform(key_kind, (C,))
            star_id = jax.random.randint(key_star, (C,), 0, n_stars)
            loop_id = jax.random.randint(key_loop, (C,), 0, 2)
            site = jax.random.randint(key_site, (C,), 0, N)

            selected = bundles[rows, reps]
            star_selected = _flip_by_mask(selected, star_masks[star_id])
            loop_selected = _flip_by_mask(selected, loop_masks[loop_id])
            single_selected = selected.at[rows, site].multiply(-1)

            is_single = move_u < single_flip_prob
            is_loop = (
                (move_u >= single_flip_prob)
                & (move_u < single_flip_prob + loop_prob)
            )
            is_star = ~(is_single | is_loop)

            proposed_selected = jnp.where(
                is_single[:, None],
                single_selected,
                jnp.where(
                    is_loop[:, None],
                    loop_selected,
                    star_selected,
                ),
            )
            proposal = bundles.at[rows, reps].set(proposed_selected)

            new_logabs = batch_logabsdet(apply_fun, params, proposal)
            current_valid = jnp.isfinite(logabs)
            proposal_valid = jnp.isfinite(new_logabs)

            logu = jnp.log(jax.random.uniform(key_u, (C,)) + 1e-12)
            log_ratio = 2.0 * (new_logabs - logabs)
            normal_accept = (
                current_valid
                & proposal_valid
                & (logu < jnp.minimum(log_ratio, 0.0))
            )
            rescue_accept = (~current_valid) & proposal_valid
            accept = normal_accept | rescue_accept

            bundles = jnp.where(accept[:, None, None], proposal, bundles)
            logabs = jnp.where(accept, new_logabs, logabs)

            metrics = toric_move_metrics(
                accept,
                is_star,
                is_loop,
                is_single,
            )
            return (bundles, logabs), metrics

        logabs0 = batch_logabsdet(apply_fun, params, bundles)
        key_warm, key_collect = jax.random.split(key)

        (bundles, logabs), warm_metrics = run_dynamic_warmup(
            step_with_params,
            (bundles, logabs0),
            key_warm,
            warmup_steps,
            metrics_size=8,
        )

        def collect(carry, sample_key):
            bundles, logabs = carry
            inner_keys = jax.random.split(
                sample_key,
                effective_sweep_steps,
            )
            (bundles, logabs), metrics = jax.lax.scan(
                step_with_params,
                (bundles, logabs),
                inner_keys,
            )
            return (
                bundles,
                logabs,
            ), (
                bundles,
                jnp.sum(metrics, axis=0),
            )

        sample_keys = jax.random.split(key_collect, n_samples)
        (bundles, logabs), (samples, sample_metrics) = jax.lax.scan(
            collect,
            (bundles, logabs),
            sample_keys,
        )

        metrics = jnp.sum(sample_metrics, axis=0)
        stats = toric_metrics_to_stats(metrics)
        stats.update(toric_metrics_to_stats(warm_metrics, prefix="warmup_"))
        stats["warmup_steps"] = warmup_steps.astype(jnp.float32)
        stats["effective_sweep_steps"] = jnp.asarray(
            effective_sweep_steps,
            dtype=jnp.float32,
        )
        stats["invalid_final_fraction"] = jnp.mean(
            (~jnp.isfinite(logabs)).astype(jnp.float32)
        )

        return samples.reshape(n_samples * n_chains, k, N), bundles, stats

    warmed_up = False

    def sample(params, key, bundles, *, warmup_steps: int | None = None):
        nonlocal warmed_up
        if warmup_steps is None:
            n_warmup = effective_burn_in if not warmed_up else 0
        else:
            n_warmup = max(0, int(warmup_steps))
        warmed_up = True
        return sample_impl(
            params,
            key,
            bundles,
            jnp.asarray(n_warmup, dtype=jnp.int32),
        )

    def reset_warmup() -> None:
        nonlocal warmed_up
        warmed_up = False

    sample.reset_warmup = reset_warmup
    sample.effective_sweep_steps = effective_sweep_steps
    sample.effective_burn_in = effective_burn_in
    return sample


def make_config_sampler(
    apply_fun,
    shape: tuple[int, ...],
    n_chains: int,
    n_samples: int,
    sweep_steps: int,
    burn_in: int,
    eps: float = 1e-12,
    n_sites: int | None = None,
    loop_prob: float = 0.10,
    single_flip_prob: float = 0.0,
):
    """Toric-specific sampler for q(sigma) proportional to sum_i |psi_i|^2.

    Ordinary configuration chains have no replica coordinate, so their sweep
    and burn-in counts are used directly. Warm-up is applied once per sampler
    instance.
    """
    _validate_probs(loop_prob, single_flip_prob)
    N = resolve_n_sites(shape, n_sites)
    star_masks, loop_masks = _toric_masks(shape)
    n_stars = int(star_masks.shape[0])
    effective_sweep_steps = max(1, int(sweep_steps))
    effective_burn_in = max(0, int(burn_in))

    def q_log(params, configs):
        vals = apply_fun(params, configs)
        return jnp.log(jnp.sum(jnp.abs(vals) ** 2, axis=-1) + eps)

    @jax.jit
    def sample_impl(params, key, configs, warmup_steps):
        def step_with_params(carry, step_key):
            configs, logq = carry
            C = configs.shape[0]
            rows = jnp.arange(C)

            key_kind, key_star, key_loop, key_site, key_u = jax.random.split(
                step_key,
                5,
            )
            move_u = jax.random.uniform(key_kind, (C,))
            star_id = jax.random.randint(key_star, (C,), 0, n_stars)
            loop_id = jax.random.randint(key_loop, (C,), 0, 2)
            site = jax.random.randint(key_site, (C,), 0, N)

            star_prop = _flip_by_mask(configs, star_masks[star_id])
            loop_prop = _flip_by_mask(configs, loop_masks[loop_id])
            single_prop = configs.at[rows, site].multiply(-1)

            is_single = move_u < single_flip_prob
            is_loop = (
                (move_u >= single_flip_prob)
                & (move_u < single_flip_prob + loop_prob)
            )
            is_star = ~(is_single | is_loop)

            proposal = jnp.where(
                is_single[:, None],
                single_prop,
                jnp.where(is_loop[:, None], loop_prop, star_prop),
            )

            new_logq = q_log(params, proposal)
            logu = jnp.log(jax.random.uniform(key_u, (C,)) + 1e-12)
            accept = logu < jnp.minimum(new_logq - logq, 0.0)

            configs = jnp.where(accept[:, None], proposal, configs)
            logq = jnp.where(accept, new_logq, logq)
            metrics = toric_move_metrics(
                accept,
                is_star,
                is_loop,
                is_single,
            )
            return (configs, logq), metrics

        logq0 = q_log(params, configs)
        key_warm, key_collect = jax.random.split(key)

        (configs, logq), warm_metrics = run_dynamic_warmup(
            step_with_params,
            (configs, logq0),
            key_warm,
            warmup_steps,
            metrics_size=8,
        )

        def collect(carry, sample_key):
            configs, logq = carry
            inner_keys = jax.random.split(
                sample_key,
                effective_sweep_steps,
            )
            (configs, logq), metrics = jax.lax.scan(
                step_with_params,
                (configs, logq),
                inner_keys,
            )
            return (
                configs,
                logq,
            ), (
                configs,
                jnp.sum(metrics, axis=0),
            )

        sample_keys = jax.random.split(key_collect, n_samples)
        (configs, logq), (samples, sample_metrics) = jax.lax.scan(
            collect,
            (configs, logq),
            sample_keys,
        )

        metrics = jnp.sum(sample_metrics, axis=0)
        stats = toric_metrics_to_stats(metrics)
        stats.update(toric_metrics_to_stats(warm_metrics, prefix="warmup_"))
        stats["warmup_steps"] = warmup_steps.astype(jnp.float32)
        stats["effective_sweep_steps"] = jnp.asarray(
            effective_sweep_steps,
            dtype=jnp.float32,
        )

        return samples.reshape(n_samples * n_chains, N), configs, stats

    warmed_up = False

    def sample(params, key, configs, *, warmup_steps: int | None = None):
        nonlocal warmed_up
        if warmup_steps is None:
            n_warmup = effective_burn_in if not warmed_up else 0
        else:
            n_warmup = max(0, int(warmup_steps))
        warmed_up = True
        return sample_impl(
            params,
            key,
            configs,
            jnp.asarray(n_warmup, dtype=jnp.int32),
        )

    def reset_warmup() -> None:
        nonlocal warmed_up
        warmed_up = False

    sample.reset_warmup = reset_warmup
    sample.effective_sweep_steps = effective_sweep_steps
    sample.effective_burn_in = effective_burn_in
    return sample
