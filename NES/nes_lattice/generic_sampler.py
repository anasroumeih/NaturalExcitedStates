from __future__ import annotations

from typing import Literal

import jax
import jax.numpy as jnp

from .nes import batch_logabsdet
from .sampler_common import (
    generic_metrics_to_stats,
    generic_move_metrics,
    initialize_valid_bundles_from_initializer,
    resolve_n_sites,
    run_dynamic_warmup,
)

GenericMoveType = Literal["single_flip", "pair_flip"]


def _validate_move_type(move_type: str) -> GenericMoveType:
    if move_type not in ("single_flip", "pair_flip"):
        raise ValueError(
            "generic move_type must be 'single_flip' or 'pair_flip', "
            f"got {move_type!r}"
        )
    return move_type


def init_bundles(
    key,
    n_chains: int,
    k: int,
    shape: tuple[int, ...],
    move_type: GenericMoveType = "single_flip",
    n_sites: int | None = None,
):
    """Initialize generic NES bundles without model-specific information.

    For ``single_flip`` this is genuine random-edge initialization over the
    full spin Hilbert space, including when the Hamiltonian is the toric code.
    """
    move_type = _validate_move_type(move_type)
    N = resolve_n_sites(shape, n_sites)

    if move_type == "single_flip":
        return (
            2
            * jax.random.bernoulli(
                key,
                0.5,
                shape=(n_chains, k, N),
            ).astype(jnp.int8)
            - 1
        )

    if N % 2:
        raise ValueError("pair_flip/Sz=0 requires an even number of spins")

    base = jnp.concatenate(
        [
            jnp.ones(N // 2, dtype=jnp.int8),
            -jnp.ones(N // 2, dtype=jnp.int8),
        ]
    )
    keys = jax.random.split(key, n_chains * k)
    return jax.vmap(lambda kk: jax.random.permutation(kk, base))(keys).reshape(
        n_chains,
        k,
        N,
    )


def initialize_valid_bundles(
    apply_fun,
    params,
    key,
    n_chains: int,
    k: int,
    shape: tuple[int, ...],
    move_type: GenericMoveType = "single_flip",
    n_sites: int | None = None,
    max_retries: int = 50,
):
    move_type = _validate_move_type(move_type)

    def initializer(subkey):
        return init_bundles(
            subkey,
            n_chains,
            k,
            shape,
            move_type=move_type,
            n_sites=n_sites,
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
    move_type: GenericMoveType = "single_flip",
    n_sites: int | None = None,
):
    """Initialize ordinary generic chains used by Ritz-span evaluation."""
    move_type = _validate_move_type(move_type)
    N = resolve_n_sites(shape, n_sites)

    if move_type == "single_flip":
        return (
            2
            * jax.random.bernoulli(
                key,
                0.5,
                shape=(n_chains, N),
            ).astype(jnp.int8)
            - 1
        )

    if N % 2:
        raise ValueError("pair_flip/Sz=0 requires an even number of spins")

    base = jnp.concatenate(
        [
            jnp.ones(N // 2, dtype=jnp.int8),
            -jnp.ones(N // 2, dtype=jnp.int8),
        ]
    )
    keys = jax.random.split(key, n_chains)
    return jax.vmap(lambda kk: jax.random.permutation(kk, base))(keys)


def make_bundle_sampler(
    apply_fun,
    shape: tuple[int, ...],
    k: int,
    move_type: GenericMoveType,
    n_chains: int,
    n_samples: int,
    sweep_steps: int,
    burn_in: int,
    n_sites: int | None = None,
):
    """Generic determinant-weighted Metropolis sampler.

    ``sweep_steps`` and ``burn_in`` are interpreted per replica. A bundle has
    ``k`` replicas and every proposal updates only one randomly selected
    replica, so the effective numbers of proposals are multiplied by ``k``.

    Chains are persistent. The configured burn-in is therefore applied only on
    the first call to the returned sampler. Call ``sample.reset_warmup()`` to
    request the one-time warm-up again.
    """
    move_type = _validate_move_type(move_type)
    N = resolve_n_sites(shape, n_sites)
    is_single_move = move_type == "single_flip"
    effective_sweep_steps = max(1, int(k) * int(sweep_steps))
    effective_burn_in = max(0, int(k) * int(burn_in))

    @jax.jit
    def sample_impl(params, key, bundles, warmup_steps):
        def step_with_params(carry, step_key):
            bundles, logabs = carry
            C = bundles.shape[0]
            rows = jnp.arange(C)

            if is_single_move:
                key_rep, key_site, key_u = jax.random.split(step_key, 3)
                reps = jax.random.randint(key_rep, (C,), 0, k)
                sites = jax.random.randint(key_site, (C,), 0, N)
                proposal = bundles.at[rows, reps, sites].multiply(-1)
                attempted = jnp.ones((C,), dtype=bool)
            else:
                key_rep, key_site1, key_site2, key_u = jax.random.split(
                    step_key,
                    4,
                )
                reps = jax.random.randint(key_rep, (C,), 0, k)
                site1 = jax.random.randint(key_site1, (C,), 0, N)
                site2 = jax.random.randint(key_site2, (C,), 0, N)

                attempted = (site1 != site2) & (
                    bundles[rows, reps, site1]
                    != bundles[rows, reps, site2]
                )
                flipped = (
                    bundles.at[rows, reps, site1]
                    .multiply(-1)
                    .at[rows, reps, site2]
                    .multiply(-1)
                )
                proposal = jnp.where(
                    attempted[:, None, None],
                    flipped,
                    bundles,
                )

            new_logabs = batch_logabsdet(apply_fun, params, proposal)
            current_valid = jnp.isfinite(logabs)
            proposal_valid = jnp.isfinite(new_logabs)

            logu = jnp.log(jax.random.uniform(key_u, (C,)) + 1e-12)
            log_ratio = 2.0 * (new_logabs - logabs)
            metropolis_accept = logu < jnp.minimum(log_ratio, 0.0)
            normal_accept = (
                attempted
                & current_valid
                & proposal_valid
                & metropolis_accept
            )
            rescue_accept = attempted & (~current_valid) & proposal_valid
            accept = normal_accept | rescue_accept

            bundles = jnp.where(accept[:, None, None], proposal, bundles)
            logabs = jnp.where(accept, new_logabs, logabs)

            metrics = generic_move_metrics(
                accept,
                attempted,
                is_single=is_single_move,
            )
            return (bundles, logabs), metrics

        logabs0 = batch_logabsdet(apply_fun, params, bundles)
        key_warm, key_collect = jax.random.split(key)

        (bundles, logabs), warm_metrics = run_dynamic_warmup(
            step_with_params,
            (bundles, logabs0),
            key_warm,
            warmup_steps,
            metrics_size=6,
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
        stats = generic_metrics_to_stats(metrics)
        stats.update(generic_metrics_to_stats(warm_metrics, prefix="warmup_"))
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
    move_type: GenericMoveType,
    n_chains: int,
    n_samples: int,
    sweep_steps: int,
    burn_in: int,
    eps: float = 1e-12,
    n_sites: int | None = None,
):
    """Generic Metropolis sampler for q(sigma) proportional to sum_i |psi_i|^2.

    Ordinary configuration chains contain no replica coordinate, so their
    configured sweep and burn-in counts are used directly. Warm-up is applied
    once per sampler instance.
    """
    move_type = _validate_move_type(move_type)
    N = resolve_n_sites(shape, n_sites)
    is_single_move = move_type == "single_flip"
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

            if is_single_move:
                key_site, key_u = jax.random.split(step_key, 2)
                site = jax.random.randint(key_site, (C,), 0, N)
                proposal = configs.at[rows, site].multiply(-1)
                attempted = jnp.ones((C,), dtype=bool)
            else:
                key_site1, key_site2, key_u = jax.random.split(step_key, 3)
                site1 = jax.random.randint(key_site1, (C,), 0, N)
                site2 = jax.random.randint(key_site2, (C,), 0, N)
                attempted = (site1 != site2) & (
                    configs[rows, site1] != configs[rows, site2]
                )
                flipped = (
                    configs.at[rows, site1]
                    .multiply(-1)
                    .at[rows, site2]
                    .multiply(-1)
                )
                proposal = jnp.where(attempted[:, None], flipped, configs)

            new_logq = q_log(params, proposal)
            logu = jnp.log(jax.random.uniform(key_u, (C,)) + 1e-12)
            accept = attempted & (
                logu < jnp.minimum(new_logq - logq, 0.0)
            )

            configs = jnp.where(accept[:, None], proposal, configs)
            logq = jnp.where(accept, new_logq, logq)
            metrics = generic_move_metrics(
                accept,
                attempted,
                is_single=is_single_move,
            )
            return (configs, logq), metrics

        logq0 = q_log(params, configs)
        key_warm, key_collect = jax.random.split(key)

        (configs, logq), warm_metrics = run_dynamic_warmup(
            step_with_params,
            (configs, logq0),
            key_warm,
            warmup_steps,
            metrics_size=6,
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
        stats = generic_metrics_to_stats(metrics)
        stats.update(generic_metrics_to_stats(warm_metrics, prefix="warmup_"))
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
