"""Independent, higher-statistics MC Ritz diagnostics for saved NES parameters.

These diagnostics do not change neural-network parameters or training walkers.
The five replicate estimates are statistically independent *between runs* at the
PRNG level; samples within each Markov chain remain autocorrelated.
"""
from __future__ import annotations

import numpy as np
import jax

from .evaluation import mc_ritz, _ritz


def normalized_overlap_diagnostics(S):
    """Return normalized Gram matrix G and diagnostics for a complex Ritz S.

    G_ij = S_ij / sqrt(S_ii*S_jj). Diagonal rescaling removes the effect of
    different norms of the K neural wavefunctions. It does NOT solve a
    potentially ill-conditioned generalized eigenproblem or prove mixing.
    """
    S = np.asarray(S, dtype=np.complex128)
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError('S must be a square matrix')
    S = (S + S.conj().T) / 2.0
    diag = np.real(np.diag(S))
    if not np.all(np.isfinite(diag)) or not np.all(diag > 0):
        raise ValueError('MC Ritz overlap has non-positive/non-finite diagonal; cannot normalize')
    scales = np.sqrt(diag)
    G = S / scales[:, None] / scales[None, :]
    G = (G + G.conj().T) / 2.0
    eigenvalues = np.linalg.eigvalsh(G)
    off_diag = np.abs(G[np.triu_indices(G.shape[0], 1)])
    return {
        'G': G,
        'S_diagonal': diag,
        'S_condition_raw': float(np.linalg.cond(S)),
        'G_condition': float(np.linalg.cond(G)),
        'G_eigenvalues': eigenvalues,
        'G_smallest_eigenvalue': float(eigenvalues[0]),
        'G_largest_eigenvalue': float(eigenvalues[-1]),
        'G_max_abs_off_diagonal': float(np.max(off_diag)) if off_diag.size else 0.0,
        'G_rank_rcond_1e_12': int(np.linalg.matrix_rank(G, tol=1e-12)),
    }


def replicated_mc_ritz_diagnostics(model, ansatz, params, *, eval_config,
                                   seed=7, step=10000):
    """Re-evaluate unchanged parameters and return report + full MC matrices.

    Each replicate uses fresh single-Fock-configuration mixture-distribution
    chains. The diagonalized pooled S/H spectrum is separately labeled:
    it is NOT the mean of the per-replicate eigenvalues.
    """
    if eval_config.replicates < 2:
        raise ValueError('Need >=2 replicates to estimate Monte Carlo SEM')
    reports = []
    levels, overlaps, projected, normalized = [], [], [], []
    for i in range(eval_config.replicates):
        # Disjoint deterministic PRNG streams, independent of the training RNG.
        key = jax.random.fold_in(jax.random.PRNGKey(int(seed) + 700000), int(step))
        key = jax.random.fold_in(key, i)
        res = mc_ritz(model, ansatz, params, key,
                      chains=eval_config.chains, samples=eval_config.samples,
                      sweeps=eval_config.sweeps, warmup=eval_config.warmup,
                      mc_backend=getattr(eval_config, 'mc_backend', 'original'),
                      bond_chunk_size=getattr(eval_config, 'mc_bond_chunk_size', 16))
        norm = normalized_overlap_diagnostics(res['S'])
        energies = np.asarray(res['levels'], dtype=np.float64)
        if len(energies) < 4:
            raise ValueError('K>=4 is required for the triplet spread and fourth-state gap')
        levels.append(energies)
        overlaps.append(np.asarray(res['S']))
        projected.append(np.asarray(res['H_sub']))
        normalized.append(norm['G'])
        report = {
            'replicate': i + 1,
            'E_ritz': energies.tolist(),
            'triplet_spread': float(energies[2] - energies[0]),
            'gap_to_fourth': float(energies[3] - energies[2]),
            'S_condition_raw': norm['S_condition_raw'],
            'G_condition': norm['G_condition'],
            'G_eigenvalues': norm['G_eigenvalues'].tolist(),
            'G_max_abs_off_diagonal': norm['G_max_abs_off_diagonal'],
            'S_diagonal': norm['S_diagonal'].tolist(),
            'S_rank_ritz': int(res['overlap_diagnostics']['S_rank']),
            'G_rank_rcond_1e_12': norm['G_rank_rcond_1e_12'],
            'acceptance': float(res['acceptance']),
        }
        reports.append(report)
        print(f'[Ritz recheck] replicate {i+1}/{eval_config.replicates} '
              f'E={np.array2string(energies, precision=7)} '
              f'cond(S)={norm["S_condition_raw"]:.3g} '
              f'cond(G)={norm["G_condition"]:.3g} '
              f'rank={report["S_rank_ritz"]}', flush=True)
    energies = np.stack(levels)
    S_all = np.stack(overlaps)
    H_all = np.stack(projected)
    G_all = np.stack(normalized)
    S_mean, H_mean = S_all.mean(axis=0), H_all.mean(axis=0)
    pooled = _ritz(S_mean, H_mean)
    pooled_norm = normalized_overlap_diagnostics(S_mean)
    spreads = energies[:, 2] - energies[:, 0]
    gaps = energies[:, 3] - energies[:, 2]
    sem = lambda v: np.std(v, axis=0, ddof=1) / np.sqrt(eval_config.replicates)
    summary = {
        'step': int(step), 'eval_method': 'mixture_MC_Ritz',
        'training_parameters_changed': False,
        'chains': int(eval_config.chains), 'samples_per_chain': int(eval_config.samples),
        'proposals_between_saved_samples': int(eval_config.sweeps),
        'warmup_sampler_calls': int(eval_config.warmup),
        'replicates': int(eval_config.replicates),
        'total_single_configuration_samples': int(eval_config.chains * eval_config.samples * eval_config.replicates),
        'mean_E_ritz': energies.mean(axis=0).tolist(),
        'sem_E_ritz': sem(energies).tolist(),
        'mean_triplet_spread': float(spreads.mean()),
        'sem_triplet_spread': float(sem(spreads)),
        'mean_gap_to_fourth': float(gaps.mean()),
        'sem_gap_to_fourth': float(sem(gaps)),
        'pooled_matrix_E_ritz': np.asarray(pooled['levels'], dtype=float).tolist(),
        'pooled_matrix_S_condition_raw': pooled_norm['S_condition_raw'],
        'pooled_matrix_G_condition': pooled_norm['G_condition'],
        'pooled_matrix_G_eigenvalues': pooled_norm['G_eigenvalues'].tolist(),
        'pooled_matrix_G_max_abs_off_diagonal': pooled_norm['G_max_abs_off_diagonal'],
        'min_Ritz_S_rank_over_replicates': int(min(r['S_rank_ritz'] for r in reports)),
        'max_G_condition_over_replicates': float(max(r['G_condition'] for r in reports)),
        'max_S_condition_over_replicates': float(max(r['S_condition_raw'] for r in reports)),
        'mean_acceptance': float(np.mean([r['acceptance'] for r in reports])),
        'replicate_results': reports,
        'interpretation': ('G normalizes individual wavefunction norms. A large cond(G) may '
                           'indicate nearly dependent neural states; even small MC SEM does '
                           'not quantify variational bias or autocorrelation/mixing errors.'),
    }
    matrices = {'S_each': S_all, 'H_each': H_all, 'G_each': G_all,
                'E_each': energies, 'S_pooled': S_mean,
                'H_pooled': H_mean, 'G_pooled': pooled_norm['G'],
                'E_pooled': np.asarray(pooled['levels'], dtype=float)}
    return summary, matrices
