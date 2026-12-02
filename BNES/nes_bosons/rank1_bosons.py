"""Cached-column rank-one determinant Metropolis for fixed-N bosonic NES.

Uses the same inverse/Sherman-Morrison/direct-slogdet safeguards as the NES
rank1_sampler, but retains the bosonic number-weighted hopping proposals and
Hastings correction of sampler.metropolis_step. No Hamiltonian modification.

The cache is rebuilt at the start of each call: neural parameters may have
changed since the previous SGD/SPRING step. Head-wise amplitude scaling is
constant during a call, so determinant ratios are exactly unchanged.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp


def make_rank1_nes_sample_collector(model, ansatz, *, n_samples=1, sweeps=8,
                                    sweeps_per_replica=None,
                                    recompute_every=128, fallback=True,
                                    condition_threshold=1e8, ratio_floor=1e-12,
                                    report_fallback=True):
    """Return sampler(key, walkers, params) -> (key, walkers, bundles, acc, stats).

    `sweeps` is a legacy TOTAL number of proposals between samples, unless
    sweeps_per_replica is given, in which case K * sweeps_per_replica proposals
    are attempted per saved bundle. Each proposal moves one boson in one replica.
    Inverse cache is kept only within this call, never across changes of params.
    """
    if not isinstance(n_samples, int) or n_samples < 1:
        raise ValueError('n_samples must be a positive integer')
    if not isinstance(recompute_every, int) or recompute_every < 0:
        raise ValueError('recompute_every must be a nonnegative integer')
    if condition_threshold <= 1 or ratio_floor < 0:
        raise ValueError('condition_threshold must exceed 1 and ratio_floor >= 0')
    k = int(ansatz.cfg.k)
    n = int(model.cfg.sites)
    proposals = (int(sweeps) if sweeps_per_replica is None else
                 k * int(sweeps_per_replica))
    if proposals < 1:
        raise ValueError('proposals must be positive')

    eye = jnp.eye(k, dtype=jnp.complex128)
    # accepted, attempted (including invalid proposals), invalid, fallback,
    # condition, nonfinite ratio, small ratio, bad inverse, periodic rebuild
    N_STATS = 9

    def build(params, bundles):
        C = bundles.shape[0]
        logs = ansatz.log_psi(params, bundles)  # (C, replica, head)
        shift = jnp.max(jnp.real(logs), axis=1)  # (C, head)
        A = jnp.swapaxes(jnp.exp(logs - shift[:, None, :]), 1, 2)
        logabs = jnp.linalg.slogdet(A)[1]
        G = jnp.linalg.solve(A, jnp.broadcast_to(eye.astype(A.dtype), A.shape))
        return A, G, logabs, shift

    @jax.jit
    def compiled(key, bundles, params):
        C = bundles.shape[0]
        ix = jnp.arange(C)
        A, G, logabs, shift = build(params, bundles)
        count0 = jnp.array(0, dtype=jnp.int32)
        initial = (bundles, A, G, logabs, shift, count0)
        zero_stats = jnp.zeros((N_STATS,), dtype=jnp.float64)

        def step(carry, step_key):
            bundles, A, G, logabs, shift, counter = carry
            kr, ks, kd, ku = jax.random.split(step_key, 4)
            r = jax.random.randint(kr, (C,), 0, k)
            counts = bundles[ix, r, :]
            # Pick an occupied source with probability n_src/N_bosons.
            src = jax.random.categorical(
                ks, jnp.where(counts > 0, jnp.log(counts), -1e10), axis=-1)
            direction = jax.random.randint(kd, (C,), 0, 4)
            dst = model.dst[model.outgoing[src, direction]]
            nsrc = bundles[ix, r, src]
            ndst = bundles[ix, r, dst]
            attempted = (nsrc > 0) & (ndst < model.cfg.nmax) & (src != dst)
            newrow = counts.at[ix, src].add(jnp.where(attempted, -1, 0))
            newrow = newrow.at[ix, dst].add(attempted.astype(counts.dtype))
            proposal = bundles.at[ix, r, :].set(newrow)

            # Column a'_r of the same *scaled* physical amplitude matrix.
            newlog = ansatz.log_psi(params, newrow)
            newcol = jnp.exp(newlog - shift)
            rowG = G[ix, r, :]
            ratio = jnp.einsum('ci,ci->c', rowG, newcol)
            aratio = jnp.abs(ratio)
            eps = jnp.finfo(jnp.real(A).dtype).eps
            cond_limit = min(float(condition_threshold), float(1e-3 / eps))
            ratio_limit = max(float(ratio_floor), float(10.0 * eps))
            inv_bad = ~jnp.all(jnp.isfinite(G), axis=(1, 2))
            cond = jnp.linalg.norm(A, axis=(1, 2)) * jnp.linalg.norm(G, axis=(1, 2))
            cond_bad = (~jnp.isfinite(cond)) | (cond > cond_limit)
            nonfinite = ~jnp.isfinite(aratio)
            too_small = jnp.isfinite(aratio) & (aratio < ratio_limit)
            unsafe = inv_bad | cond_bad | nonfinite | too_small
            use_direct = attempted & unsafe & fallback

            Aprime = A.at[ix, :, r].set(newcol)
            def det_fallback(_):
                return jnp.linalg.slogdet(A)[1], jnp.linalg.slogdet(Aprime)[1]
            old_direct, new_direct = jax.lax.cond(
                jnp.any(use_direct), det_fallback,
                lambda _: (logabs, logabs), operand=None)
            safe_abs = jnp.where(jnp.isfinite(aratio) & (aratio > 0), aratio, 1.)
            rank_lr = jnp.where(aratio > 0, 2*jnp.log(safe_abs), -jnp.inf)
            det_lr = 2*(new_direct - old_direct)
            hastings = jnp.log(ndst.astype(jnp.float64) + 1.) - jnp.log(
                jnp.maximum(nsrc, 1).astype(jnp.float64))
            log_accept = jnp.where(use_direct, det_lr, rank_lr) + hastings
            logu = jnp.log(jax.random.uniform(ku, (C,)))
            rank_ok = (~unsafe if fallback else (~inv_bad & ~nonfinite)) & jnp.isfinite(logabs)
            direct_ok = jnp.isfinite(new_direct) & jnp.isfinite(old_direct)
            accept = attempted & jnp.where(use_direct, direct_ok, rank_ok) & (
                logu < jnp.minimum(log_accept, 0.))

            w = jnp.einsum('cij,cj->ci', G, newcol)
            e = jax.nn.one_hot(r, k, dtype=G.dtype)
            sm_accept = accept & ~use_direct
            safe_ratio = jnp.where(sm_accept, ratio, jnp.ones_like(ratio))
            G_sm = G - jnp.where(sm_accept[:, None, None],
                ((w-e)[:, :, None]*rowG[:, None, :])/safe_ratio[:, None, None],
                jnp.zeros_like(G))
            newA = jnp.where(accept[:, None, None], Aprime, A)
            new_bundles = jnp.where(accept[:, None, None], proposal, bundles)
            new_logabs = jnp.where(use_direct, old_direct, logabs)
            new_logabs = jnp.where(sm_accept,
                                   new_logabs + jnp.log(safe_abs), new_logabs)
            new_logabs = jnp.where(accept & use_direct, new_direct, new_logabs)

            def inverse_fallback(_):
                fresh = jnp.linalg.solve(newA,
                           jnp.broadcast_to(eye.astype(newA.dtype), newA.shape))
                return jnp.where((accept & use_direct)[:, None, None], fresh, G_sm)
            newG = jax.lax.cond(jnp.any(accept & use_direct), inverse_fallback,
                                 lambda _: G_sm, operand=None)
            counter = counter + 1
            rebuilds = jnp.asarray(0., jnp.float64)
            if recompute_every > 0:
                do_rebuild = counter % recompute_every == 0
                newA, newG, new_logabs, new_shift = jax.lax.cond(
                    do_rebuild, lambda _: build(params, new_bundles),
                    lambda _: (newA, newG, new_logabs, shift), operand=None)
                rebuilds = do_rebuild.astype(jnp.float64) * C
            else:
                new_shift = shift
            stats = jnp.stack([
                jnp.sum(accept), jnp.asarray(C, jnp.float64),
                jnp.sum(~attempted), jnp.sum(use_direct),
                jnp.sum(use_direct & cond_bad), jnp.sum(use_direct & nonfinite),
                jnp.sum(use_direct & too_small), jnp.sum(use_direct & inv_bad),
                rebuilds,
            ]).astype(jnp.float64)
            return (new_bundles, newA, newG, new_logabs, new_shift, counter), stats

        def one_sample(carry, sample_key):
            state, totals = carry
            keys = jax.random.split(sample_key, proposals)
            state, metrics = jax.lax.scan(step, state, keys)
            return (state, totals + jnp.sum(metrics, axis=0)), state[0]

        key, sampling_key = jax.random.split(key)
        keys = jax.random.split(sampling_key, n_samples)
        (end, totals), samples = jax.lax.scan(
            one_sample, (initial, zero_stats), keys)
        states, _, _, final_logabs, _, _ = end
        eps_final = jnp.finfo(jnp.real(A).dtype).eps
        stats = {
            'rank1_fallback_moves': totals[3],
            'rank1_condition_alerts': totals[4],
            'rank1_nonfinite_ratio_alerts': totals[5],
            'rank1_small_ratio_alerts': totals[6],
            'rank1_inverse_alerts': totals[7],
            'rank1_periodic_rebuilds': totals[8],
            'rank1_invalid_proposals': totals[2],
            'rank1_invalid_final_fraction': jnp.mean(~jnp.isfinite(final_logabs)),
            'rank1_effective_condition_limit': jnp.asarray(min(float(condition_threshold), float(1e-3 / eps_final)), jnp.float64),
            'rank1_effective_ratio_floor': jnp.asarray(max(float(ratio_floor), float(10.0 * eps_final)), jnp.float64),
        }
        return (key, states, samples.reshape((n_samples*C, k, n)),
                totals[0] / jnp.maximum(totals[1], 1.), stats)

    def sample(key, states, params):
        result = compiled(key, states, params)
        if report_fallback and fallback:
            count = int(jax.device_get(result[-1]['rank1_fallback_moves']))
            if count:
                print('[boson rank1] direct-slogdet fallbacks:', count, flush=True)
        return result
    return sample
