"""NES/NEX and Hermitian Ritz evaluations using NES complex conventions."""
import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from nes_lattice.evaluation import span_energies_from_matrices
from .nes import local_energy_matrix
from .sampler import make_nes_sampler, make_mixture_sampler, initial_samples


def nes_estimate(model, ansatz, params, key, chains=128, sweeps=16, warmup=200, samples=100):
    """Returns full averaged KxK complex NES matrix and raw eigenvalues."""
    key, states = initial_samples(key, chains, ansatz.cfg.k, model)
    sampler = make_nes_sampler(model, ansatz, sweeps)
    for _ in range(warmup):
        key, states, _ = sampler(key, states, params)
    local = jax.jit(lambda x: local_energy_matrix(model, ansatz, params, x))
    chunks, acc = [], []
    for _ in range(samples):
        key, states, acceptance = sampler(key, states, params)
        em = np.asarray(local(states))
        good = np.all(np.isfinite(em), axis=(1, 2))
        if good.any():
            chunks.append(em[good])
        acc.append(float(acceptance))
    if not chunks:
        raise RuntimeError('No valid NES walkers; examine determinant singularity.')
    full = np.concatenate(chunks, axis=0)
    estimate = np.mean(full, axis=0)
    eig = np.linalg.eigvals(estimate)
    eig = eig[np.argsort(eig.real)]
    return {'matrix': estimate, 'levels': eig, 'trace': np.trace(estimate),
            'n_valid': len(full), 'acceptance': float(np.mean(acc)),
            'per_entry_std': np.std(full, axis=0),
            'matrix_hermiticity_residual': float(np.linalg.norm(estimate-estimate.conj().T))}


def _ritz(S, H):
    """Reuse the original NES canonical Hermitian generalized Ritz solver."""
    S = np.asarray(S)
    H = np.asarray(H)
    energies, condition, diagnostics = span_energies_from_matrices(
        S, H, jitter=1e-10, rcond=1e-12, return_info=True)
    return {'S': (S+S.conj().T)/2, 'H_sub': (H+H.conj().T)/2,
            'levels': energies, 'condition_S': condition,
            'overlap_diagnostics': diagnostics}


def exact_ritz(model, ansatz, params, limit=30000, batch_size=256):
    basis = model.enumerate_basis(limit)
    forward = jax.jit(lambda n: ansatz.log_psi(params, n))
    logs = np.concatenate([np.asarray(forward(jnp.asarray(basis[i:i+batch_size])))
                           for i in range(0, len(basis), batch_size)])
    # Constant per column is safe in GLOBAL Ritz evaluation (unlike NES local averages).
    wavefunctions = np.exp(logs-np.max(logs.real, axis=0, keepdims=True))
    Hfull = model.sparse_matrix(basis)
    S = wavefunctions.conj().T @ wavefunctions
    Hsub = wavefunctions.conj().T @ (Hfull @ wavefunctions)
    result = _ritz(S, Hsub)
    result['basis_dimension'] = len(basis)
    return result


def _mc_batch_reference(model, ansatz, params, n):
    logs = ansatz.log_psi(params, n)
    neighbors, coeff, valid = model.neighbors(n)
    other = ansatz.log_psi(params, neighbors)
    logq = logsumexp(2.0*logs.real, axis=-1)
    a = jnp.exp(logs-0.5*logq[..., None])
    b = (model.diagonal(n)[..., None] * a
         + jnp.sum(coeff[..., None] * valid[..., None]
             * jnp.exp(other-0.5*logq[..., None, None]), axis=-2))
    S = jnp.einsum('bi,bj->ij', a.conj(), a) / n.shape[0]
    Hsub = jnp.einsum('bi,bj->ij', a.conj(), b) / n.shape[0]
    return S, Hsub



def _mc_batch_occupied(model, ansatz, params, n, *, bond_chunk_size=16):
    """Exact MC Ritz matrices using only outgoing edges of occupied sites.

    Unlike the reference, evaluates at most 4*N_bosons neighbors per
    configuration (instead of 4*N_sites). All complex Peierls phases,
    bosonic factors, and mixture importance weights are unchanged.
    ``bond_chunk_size`` is static at compilation time.
    """
    if n.ndim != 2:
        raise ValueError("MC Ritz input must have shape (chains, sites)")
    if not isinstance(bond_chunk_size, int) or bond_chunk_size < 1:
        raise ValueError("bond_chunk_size must be a positive integer")
    batch, sites = n.shape
    n_sources = min(model.cfg.particles, sites)
    n_candidates = 4 * n_sources
    n_chunks = (n_candidates + bond_chunk_size - 1) // bond_chunk_size

    logbase = ansatz.log_psi(params, n)  # (batch, K)
    logq = logsumexp(2.0 * logbase.real, axis=-1)
    weights = jnp.exp(logbase - .5 * logq[..., None])
    hpsi = model.diagonal(n)[..., None] * weights

    available = jnp.where(n > 0, jnp.arange(sites, dtype=jnp.int32), sites)
    sources = jnp.argsort(available, axis=-1)[:, :n_sources]
    edges = model.outgoing[sources].reshape((batch, n_candidates))
    chunks = jnp.arange(n_chunks * bond_chunk_size, dtype=jnp.int32).reshape(
        (n_chunks, bond_chunk_size))

    def accumulate(hpsi, positions):
        edge_ids = jnp.take(edges, jnp.minimum(positions, n_candidates - 1), axis=1)
        src = model.src[edge_ids]
        dst = model.dst[edge_ids]
        src_n = jnp.take_along_axis(n, src, axis=-1)
        dst_n = jnp.take_along_axis(n, dst, axis=-1)
        valid = ((src_n > 0) & (dst_n < model.cfg.nmax)
                 & (positions[None, :] < n_candidates))

        # Inactive hops are harmless copies of their original configurations.
        # They have zero matrix-element weights below.
        proposed = n[:, None, :] + model.delta[edge_ids]
        proposed = jnp.where(valid[..., None], proposed, n[:, None, :])
        logother = ansatz.log_psi(params,
                                  proposed.reshape((batch * bond_chunk_size, sites)))
        logother = logother.reshape((batch, bond_chunk_size, -1))
        other_weights = jnp.exp(logother - .5 * logq[:, None, None])

        coeff = (jnp.conj(model.hop[edge_ids]) *
                 jnp.sqrt(src_n.astype(jnp.float64) *
                          (dst_n.astype(jnp.float64) + 1.0)))
        coeff = jnp.where(valid, coeff, jnp.zeros_like(coeff))
        # hpsi[:,j] = H psi_j(n) / sqrt(q(n)).
        hpsi = hpsi + jnp.einsum('bc,bck->bk', coeff, other_weights)
        return hpsi, None

    hpsi, _ = jax.lax.scan(accumulate, hpsi, chunks)
    S = jnp.einsum('bi,bj->ij', weights.conj(), weights) / batch
    Hsub = jnp.einsum('bi,bj->ij', weights.conj(), hpsi) / batch
    return S, Hsub


def _mc_batch(model, ansatz, params, n):
    """Default legacy MC Ritz kernel, preserved for downstream scripts."""
    return _mc_batch_reference(model, ansatz, params, n)


def mc_ritz(model, ansatz, params, key, chains=128, sweeps=16, warmup=200, samples=100, *, mc_backend="original", bond_chunk_size=16):
    key, states = initial_samples(key, chains, 1, model)
    sampler = make_mixture_sampler(model, ansatz, sweeps)
    if mc_backend == "original":
        calc = jax.jit(lambda x: _mc_batch_reference(model, ansatz, params, x))
    elif mc_backend == "occupied":
        calc = jax.jit(lambda x: _mc_batch_occupied(
            model, ansatz, params, x, bond_chunk_size=bond_chunk_size))
    else:
        raise ValueError("mc_backend must be original or occupied")
    for _ in range(warmup):
        key, states, _ = sampler(key, states, params)
    S = np.zeros((ansatz.cfg.k, ansatz.cfg.k), dtype=np.complex128)
    H = np.zeros_like(S)
    acc = []
    for _ in range(samples):
        key, states, ar = sampler(key, states, params)
        s, h = calc(states[:, 0, :])
        S += np.asarray(s)
        H += np.asarray(h)
        acc.append(float(ar))
    result = _ritz(S/samples, H/samples)
    result.update(acceptance=float(np.mean(acc)), n_samples=chains*samples)
    return result


def replicated_mc_ritz(model, ansatz, params, *, eval_config, seed, step):
    """Independent mixture-sampled MC Ritz estimates and replicate SEM.

    The Monte Carlo SEM measures variation across replicas, not variational
    bias from a finite NQS ansatz or inadequate chain mixing. Eigenvalues
    of noisy generalized Ritz matrices need not be variational bounds.
    """
    replicates = []
    conditions, ranks, acceptances = [], [], []
    for replicate in range(eval_config.replicates):
        key = jax.random.PRNGKey(int(seed) + 100000 + int(step) * 11 + replicate)
        result = mc_ritz(model, ansatz, params, key,
                         chains=eval_config.chains,
                         samples=eval_config.samples,
                         sweeps=eval_config.sweeps,
                         warmup=eval_config.warmup,
                         mc_backend=eval_config.mc_backend,
                         bond_chunk_size=eval_config.mc_bond_chunk_size)
        replicates.append(np.asarray(result['levels'], dtype=np.float64))
        conditions.append(float(result['condition_S']))
        ranks.append(int(result['overlap_diagnostics']['S_rank']))
        acceptances.append(float(result['acceptance']))
    energies = np.stack(replicates, axis=0)
    sem = np.std(energies, ddof=1, axis=0) / np.sqrt(eval_config.replicates)
    output = {
        'levels': np.mean(energies, axis=0),
        'levels_sem': sem,
        'condition_S': float(max(conditions)),
        'overlap_diagnostics': {'S_rank': int(min(ranks))},
        'acceptance': float(np.mean(acceptances)),
        'n_samples': eval_config.chains * eval_config.samples * eval_config.replicates,
    }
    if energies.shape[1] >= 4:
        spread = energies[:, 2] - energies[:, 0]
        gap = energies[:, 3] - energies[:, 2]
        output.update(
            triplet_spread=float(np.mean(spread)),
            triplet_spread_sem=float(np.std(spread, ddof=1) /
                                     np.sqrt(eval_config.replicates)),
            gap_to_fourth=float(np.mean(gap)),
            gap_to_fourth_sem=float(np.std(gap, ddof=1) /
                                    np.sqrt(eval_config.replicates)),
        )
    return output
