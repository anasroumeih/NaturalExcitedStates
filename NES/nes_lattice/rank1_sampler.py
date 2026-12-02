"""Optional cached-column, rank-one determinant Metropolis sampler.

Both generic and toric bundle proposals are supported. This module deliberately
leaves the historical samplers intact. Ordinary configuration samplers (for Ritz
importance sampling) do NOT use determinants and are unchanged.

No determinant jitter, no objective modification. All proposals are symmetric.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .lattice import toric_code_move_masks
from .sampler_common import (
    generic_metrics_to_stats, generic_move_metrics, resolve_n_sites,
    run_dynamic_warmup, toric_metrics_to_stats, toric_move_metrics,
)


def make_bundle_sampler(
    apply_fun, shape, k, move_type, n_chains, n_samples,
    sweep_steps, burn_in, *, n_sites=None, sampler_kind="generic",
    toric_loop_prob=0.10, toric_single_flip_prob=0.0,
    recompute_every=128, fallback=True, condition_threshold=1.0e8,
    ratio_floor=1.0e-12, report_fallback=True,
):
    """Return a sampler with the SAME public result shape as the old samplers.

    recompute_every=0 disables scheduled rebuilds (initial rebuild mandatory).
    fallback=False disables direct-slogdet rescue, not the mandatory initial
    matrix factorization. A rejected nonfinite ratio then leaves the chain
    unchanged; disabling fallback is intended for controlled benchmarking only.

    A conservative Frobenius inverse-condition bound ||A||_F ||G||_F is
    monitored once per proposal, at O(k^2) matrix work. If it exceeds the
    threshold, if G is nonfinite, or if the determinant ratio is nonfinite or
    too small, the affected chains' acceptance decisions use *direct slogdet*
    of the cached physical A and candidate A'. This work is performed as a
    batched fallback when at least one chain is affected. On accepted fallback
    moves, G is recomputed by solve. The threshold is NOT the SR overlap S.
    """
    if int(recompute_every) < 0:
        raise ValueError("recompute_every must be >= 0; use 0 to disable")
    if float(condition_threshold) <= 1 or float(ratio_floor) < 0:
        raise ValueError("condition_threshold must be >1 and ratio_floor >=0")
    if sampler_kind not in ("generic", "toric"):
        raise ValueError(sampler_kind)
    if sampler_kind == "generic" and move_type not in ("single_flip", "pair_flip"):
        raise ValueError(move_type)
    if sampler_kind == "toric" and (
        not (0 <= toric_loop_prob <= 1) or
        not (0 <= toric_single_flip_prob <= 1) or
        toric_loop_prob + toric_single_flip_prob > 1
    ):
        raise ValueError("invalid toric move probabilities")

    N = resolve_n_sites(shape, n_sites)
    effective_sweep_steps = max(1, int(k) * int(sweep_steps))
    effective_burn_in = max(0, int(k) * int(burn_in))
    primary_metric_size = 8 if sampler_kind == "toric" else 6
    metrics_size = primary_metric_size + 6
    eye = jnp.eye(k)
    if sampler_kind == "toric":
        stars_np, loops_np = toric_code_move_masks(shape)
        star_masks = jnp.asarray(stars_np, dtype=jnp.int8)
        loop_masks = jnp.asarray(loops_np, dtype=jnp.int8)
        n_stars = star_masks.shape[0]

    def evaluate_matrix(params, bundles):
        C = bundles.shape[0]
        values = apply_fun(params, bundles.reshape(C * k, N))
        return jnp.swapaxes(values.reshape(C, k, k), 1, 2)

    def rebuild(params, bundles):
        A = evaluate_matrix(params, bundles)
        sign, logabs = jnp.linalg.slogdet(A)
        del sign
        G = jnp.linalg.solve(A, jnp.broadcast_to(eye.astype(A.dtype), A.shape))
        return A, G, logabs

    def condition_bound(A, G):
        return jnp.linalg.norm(A, axis=(-2, -1)) * jnp.linalg.norm(G, axis=(-2, -1))

    @jax.jit
    def sample_impl(params, key, bundles, warmup_steps):
        A0, G0, logabs0 = rebuild(params, bundles)
        C = bundles.shape[0]
        rows = jnp.arange(C)
        # counter spans warmup and collection; periodic rebuilds therefore
        # occur at the requested per-chain proposal interval.
        carry0 = (bundles, A0, G0, logabs0, jnp.asarray(0, dtype=jnp.int32))

        def propose(bundles, step_key):
            selected_rows = jnp.arange(bundles.shape[0])
            if sampler_kind == "toric":
                kr, kk, ks, kl, ki, ku = jax.random.split(step_key, 6)
                reps = jax.random.randint(kr, (C,), 0, k)
                uu = jax.random.uniform(kk, (C,))
                star_id = jax.random.randint(ks, (C,), 0, n_stars)
                loop_id = jax.random.randint(kl, (C,), 0, 2)
                site = jax.random.randint(ki, (C,), 0, N)
                selected = bundles[selected_rows, reps]
                star_spins = selected * (1 - 2 * star_masks[star_id])
                loop_spins = selected * (1 - 2 * loop_masks[loop_id])
                single_spins = selected.at[selected_rows, site].multiply(-1)
                is_single = uu < toric_single_flip_prob
                is_loop = ((uu >= toric_single_flip_prob) &
                           (uu < toric_single_flip_prob + toric_loop_prob))
                is_star = ~(is_single | is_loop)
                new_spins = jnp.where(is_single[:, None], single_spins,
                    jnp.where(is_loop[:, None], loop_spins, star_spins))
                attempted = jnp.ones((C,), dtype=bool)
                proposal = bundles.at[selected_rows, reps].set(new_spins)
                flags = (is_star, is_loop, is_single)
            elif move_type == "single_flip":
                kr, ks, ku = jax.random.split(step_key, 3)
                reps = jax.random.randint(kr, (C,), 0, k)
                sites = jax.random.randint(ks, (C,), 0, N)
                proposal = bundles.at[selected_rows, reps, sites].multiply(-1)
                attempted = jnp.ones((C,), dtype=bool)
                new_spins = proposal[selected_rows, reps]
                flags = ()
            else:
                kr, ki, kj, ku = jax.random.split(step_key, 4)
                reps = jax.random.randint(kr, (C,), 0, k)
                i = jax.random.randint(ki, (C,), 0, N)
                j = jax.random.randint(kj, (C,), 0, N)
                attempted = ((i != j) &
                    (bundles[selected_rows, reps, i] != bundles[selected_rows, reps, j]))
                flipped = bundles.at[selected_rows, reps, i].multiply(-1).at[selected_rows, reps, j].multiply(-1)
                proposal = jnp.where(attempted[:, None, None], flipped, bundles)
                new_spins = proposal[selected_rows, reps]
                flags = ()
            return proposal, new_spins, reps, attempted, flags, ku

        def step(carry, step_key):
            bundles, A, G, logabs, counter = carry
            proposal, new_spins, reps, attempted, flags, ku = propose(bundles, step_key)
            newcol = apply_fun(params, new_spins)  # one FFN call, shape (C,k)
            rowG = G[rows, reps, :]
            ratio = jnp.einsum("ci,ci->c", rowG, newcol)
            absratio = jnp.abs(ratio)

            # Protect float32 runs more aggressively: require roughly
            # eps * estimated_cond < 1e-3. Float64 keeps the user's limit.
            real_eps = jnp.finfo(jnp.real(A).dtype).eps
            effective_cond_limit = min(condition_threshold, 1.0e-3 / real_eps)
            effective_ratio_floor = max(ratio_floor, 10.0 * real_eps)
            inv_bad = ~jnp.all(jnp.isfinite(G), axis=(1, 2))
            cond = condition_bound(A, G)
            cond_bad = ~jnp.isfinite(cond) | (cond > effective_cond_limit)
            ratio_bad = ~jnp.isfinite(absratio)
            ratio_small = jnp.isfinite(absratio) & (absratio < effective_ratio_floor)
            unsafe = inv_bad | cond_bad | ratio_bad | ratio_small
            use_direct = unsafe & attempted if fallback else jnp.zeros_like(unsafe)
            # JAX keeps the batch dimension fixed. Only execute the batch
            # slogdet path if ANY chain requires a fallback.
            def direct_branch(_):
                Aprime = A.at[rows, :, reps].set(newcol)
                return jnp.linalg.slogdet(A)[1], jnp.linalg.slogdet(Aprime)[1]
            old_direct, new_direct = jax.lax.cond(
                jnp.any(use_direct), direct_branch,
                lambda _: (logabs, logabs), operand=None,
            )
            safe_absratio = jnp.where((absratio > 0) & jnp.isfinite(absratio), absratio, 1.)
            rank_log_ratio = jnp.where(
                absratio > 0, 2 * jnp.log(safe_absratio), -jnp.inf)
            log_ratio = jnp.where(use_direct, 2 * (new_direct - old_direct), rank_log_ratio)
            logu = jnp.log(jax.random.uniform(ku, (C,)) + 1e-12)
            direct_cur_valid = jnp.isfinite(old_direct)
            direct_new_valid = jnp.isfinite(new_direct)
            direct_accept = (direct_new_valid &
                ((~direct_cur_valid) | (logu < jnp.minimum(log_ratio, 0.))))
            # Without optional fallback, finite (even very small) ratios still
            # obey Metropolis; only nonfinite ratios/inverses must be rejected.
            rank_usable = (~unsafe) if fallback else (~inv_bad & ~ratio_bad)
            rank_accept = rank_usable & (logu < jnp.minimum(log_ratio, 0.)) & jnp.isfinite(logabs)
            accept = attempted & jnp.where(use_direct, direct_accept, rank_accept)

            # Full inverse for Sherman--Morrison, O(K^2); rejected chains keep G.
            w = jnp.einsum("cij,cj->ci", G, newcol)
            e = jax.nn.one_hot(reps, k, dtype=G.dtype)
            safe_r = jnp.where(accept & ~use_direct, ratio, jnp.ones_like(ratio))
            deltaG = ((w - e)[:, :, None] * rowG[:, None, :]) / safe_r[:, None, None]
            G_sm = jnp.where((accept & ~use_direct)[:, None, None], G - deltaG, G)
            Anew = jnp.where(accept[:, None, None], A.at[rows, :, reps].set(newcol), A)
            bundle_new = jnp.where(accept[:, None, None], proposal, bundles)
            logabs_new = jnp.where(use_direct, old_direct, logabs)
            logabs_new = jnp.where(accept & ~use_direct,
                logabs_new + jnp.log(safe_absratio), logabs_new)
            logabs_new = jnp.where(accept & use_direct, new_direct, logabs_new)

            # Fallback can be active when G has become unusable. Rebuild it
            # from accepted physical matrices, not from unreliable updates.
            def fallback_rebuild(_):
                eye_batch = jnp.broadcast_to(eye.astype(Anew.dtype), Anew.shape)
                fresh = jnp.linalg.solve(Anew, eye_batch)
                return jnp.where((accept & use_direct)[:, None, None], fresh, G_sm)
            Gnew = jax.lax.cond(jnp.any(accept & use_direct), fallback_rebuild,
                                lambda _: G_sm, operand=None)

            counter += 1
            if recompute_every > 0:
                def scheduled_rebuild(_):
                    a, g, la = rebuild(params, bundle_new)
                    return a, g, la
                Anew, Gnew, logabs_new = jax.lax.cond(
                    counter % recompute_every == 0,
                    scheduled_rebuild, lambda _: (Anew, Gnew, logabs_new), operand=None)
                rebuild_count = (counter % recompute_every == 0).astype(jnp.float32) * C
            else:
                rebuild_count = jnp.asarray(0., dtype=jnp.float32)

            if sampler_kind == "toric":
                primary = toric_move_metrics(accept, *flags)
            else:
                primary = generic_move_metrics(accept, attempted, is_single=(move_type == "single_flip"))
            # Counters are per-chain proposals, not global scan iterations.
            extra = jnp.stack([
                jnp.sum(use_direct.astype(jnp.float32)),
                jnp.sum((use_direct & cond_bad).astype(jnp.float32)),
                jnp.sum((use_direct & ratio_bad).astype(jnp.float32)),
                jnp.sum((use_direct & ratio_small).astype(jnp.float32)),
                jnp.sum((use_direct & inv_bad).astype(jnp.float32)),
                rebuild_count,
            ])
            return (bundle_new, Anew, Gnew, logabs_new, counter), jnp.concatenate([primary, extra])

        key_warm, key_collect = jax.random.split(key)
        carry, warm_metrics = run_dynamic_warmup(step, carry0, key_warm,
                                               warmup_steps, metrics_size=metrics_size)

        def collect(carry, sample_key):
            inner_keys = jax.random.split(sample_key, effective_sweep_steps)
            carry, m = jax.lax.scan(step, carry, inner_keys)
            return carry, (carry[0], jnp.sum(m, axis=0))

        sample_keys = jax.random.split(key_collect, n_samples)
        carry, (samples, sample_metrics) = jax.lax.scan(collect, carry, sample_keys)
        bundles, A, G, logabs, counter = carry
        metrics = jnp.sum(sample_metrics, axis=0)
        primary = metrics[:primary_metric_size]
        warm_primary = warm_metrics[:primary_metric_size]
        if sampler_kind == "toric":
            stats = toric_metrics_to_stats(primary)
            stats.update(toric_metrics_to_stats(warm_primary, prefix="warmup_"))
        else:
            stats = generic_metrics_to_stats(primary)
            stats.update(generic_metrics_to_stats(warm_primary, prefix="warmup_"))
        reasons = (
            "rank1_fallback_moves", "rank1_condition_alerts",
            "rank1_nonfinite_ratio_alerts", "rank1_small_ratio_alerts",
            "rank1_inverse_alerts", "rank1_periodic_rebuilds",
        )
        for i, name in enumerate(reasons):
            stats[name] = metrics[primary_metric_size + i] + warm_metrics[primary_metric_size + i]
        real_eps = jnp.finfo(jnp.real(A).dtype).eps
        stats["rank1_effective_condition_limit"] = jnp.asarray(
            min(condition_threshold, 1.0e-3 / real_eps), dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)
        stats["rank1_effective_ratio_floor"] = jnp.asarray(
            max(ratio_floor, 10.0 * real_eps), dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)
        stats["warmup_steps"] = warmup_steps.astype(jnp.float32)
        stats["effective_sweep_steps"] = jnp.asarray(effective_sweep_steps, dtype=jnp.float32)
        stats["invalid_final_fraction"] = jnp.mean((~jnp.isfinite(logabs)).astype(jnp.float32))
        return samples.reshape(n_samples * n_chains, k, N), bundles, stats

    warmed_up = False
    def sample(params, key, bundles, *, warmup_steps=None):
        nonlocal warmed_up
        n_warm = (effective_burn_in if not warmed_up else 0) if warmup_steps is None else max(0, int(warmup_steps))
        warmed_up = True
        samples, final, stats = sample_impl(params, key, bundles,
                                           jnp.asarray(n_warm, dtype=jnp.int32))
        if report_fallback and fallback:
            count = int(jax.device_get(stats["rank1_fallback_moves"]))
            if count > 0:
                reason = {name: int(jax.device_get(stats[name])) for name in (
                    "rank1_condition_alerts", "rank1_nonfinite_ratio_alerts",
                    "rank1_small_ratio_alerts", "rank1_inverse_alerts")}
                print(f"[rank1 fallback] sampler={sampler_kind}, direct-slogdet proposals={count}, "
                      f"reasons(overlapping)={reason}, condition_limit={condition_threshold:g}, "
                      f"ratio_floor={ratio_floor:g}, rebuild_R={recompute_every}, "
                      f"effective_limits=(cond<{float(stats['rank1_effective_condition_limit']):.4g}, "
                      f"ratio>={float(stats['rank1_effective_ratio_floor']):.4g})", flush=True)
        return samples, final, stats

    def reset_warmup():
        nonlocal warmed_up
        warmed_up = False

    sample.reset_warmup = reset_warmup
    sample.effective_sweep_steps = effective_sweep_steps
    sample.effective_burn_in = effective_burn_in
    return sample
