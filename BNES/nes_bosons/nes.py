"""Bosonic neural excited states: vectorized local-energy evaluation.

Physics unchanged: local matrix E_L(X)=B(X) A(X)^(-1), with
A[j, i] = psi_j(n_i) and B[j, i] = (H psi_j)(n_i).

Optimization: evaluate all walkers/replicas as one neural-network batch,
first select outgoing bonds from occupied sites only, then use
``jax.lax.scan`` over small groups of those bonds. This skips the many
zero-weight hops from empty sites, while bounding intermediate memory.
For an exact reference implementation, see ``local_energy_matrix_reference``.
"""
import jax
import jax.numpy as jnp
from nes_lattice.nes import amplitude_matrix, batch_complex_logdet


# Static XLA compile-time knob; change only after benchmarking your GPU.
DEFAULT_BOND_CHUNK_SIZE = 16


def local_energy_matrix_reference(model, ansatz, params, states):
    """Original bosonic implementation, retained for comparison/tests."""
    def one(bundle):
        a = amplitude_matrix(ansatz.apply, params, bundle)
        neighbors, coeff, valid = model.neighbors(bundle)
        hpsi = (model.diagonal(bundle)[:, None] * ansatz.apply(params, bundle)
                + jnp.sum(coeff[..., None] * ansatz.apply(params, neighbors), axis=-2))
        b = hpsi.T
        return jnp.linalg.solve(a.T, b.T).T
    return jax.vmap(one)(states)


def local_energy_matrix(model, ansatz, params, states, *, bond_chunk_size=DEFAULT_BOND_CHUNK_SIZE):
    """Vectorized bosonic NES local-energy matrices (batch, K, K).

    The input ``states`` has shape ``(batch, K, n_sites)``. Every *valid*
    one-boson hop is evaluated with the original Peierls phases and bosonic
    square-root coefficients, using the same convention as ``model.neighbors``.
    Only the first ``min(N_bosons, n_sites)`` occupied source sites per
    replica are considered: all other hopping terms have identically zero
    weight. This reduces 4*n_sites candidates to at most 4*N_bosons.
    Invalid neighbors are evaluated at the original configuration and have
    exactly zero matrix-element weight.

    ``bond_chunk_size`` controls speed-vs-intermediate-memory on the target
    accelerator. Multiple of 4/8/16/32 are natural candidates. This is a
    Python static argument; pass a constant when using jax.jit.
    """
    if states.ndim != 3:
        raise ValueError('states must have shape (batch, K, sites)')
    if not isinstance(bond_chunk_size, int) or bond_chunk_size < 1:
        raise ValueError('bond_chunk_size must be a positive Python integer')

    n_batch, k, n_sites = states.shape
    n_source_slots = min(int(model.cfg.particles), n_sites)
    # Every occupied source appears exactly once in the sorted prefix.
    # Entries after all occupied sites are padded with arbitrary empty sites,
    # whose matrix elements are masked out below.
    indexed_sites = jnp.where(states > 0,
                              jnp.arange(n_sites, dtype=jnp.int32), n_sites)
    occupied_sites = jnp.argsort(indexed_sites, axis=-1)[..., :n_source_slots]
    possible_edges = model.outgoing[occupied_sites].reshape(
        (n_batch, k, 4 * n_source_slots))
    n_candidates = 4 * n_source_slots
    n_chunks = (n_candidates + bond_chunk_size - 1) // bond_chunk_size

    # A[i,j] = psi_j(n_i), represented as psi[n_i,j] (replica, head).
    base = ansatz.apply(params, states.reshape((n_batch * k, n_sites)))
    base = base.reshape((n_batch, k, k))

    # H matrix on each replica starts with the diagonal interaction term.
    hpsi0 = model.diagonal(states)[..., None] * base
    edge_ids = jnp.arange(n_chunks * bond_chunk_size, dtype=jnp.int32)
    edge_ids = edge_ids.reshape((n_chunks, bond_chunk_size))

    def add_hopping(hpsi, chunk_ids):
        # Clamp padded proposal slots and mask them below. Edge IDs now
        # depend on the current occupied sites of each replica/walker.
        slot = jnp.minimum(chunk_ids, n_candidates - 1)
        idx = jnp.take(possible_edges, slot, axis=-1)  # (B,K,C)
        src = model.src[idx]
        dst = model.dst[idx]

        n_src = jnp.take_along_axis(states, src, axis=-1)
        n_dst = jnp.take_along_axis(states, dst, axis=-1)
        valid = ((n_src > 0) & (n_dst < model.cfg.nmax)
                 & (chunk_ids[None, None, :] < n_candidates))

        # Use original states for disallowed moves, avoiding neural-network
        # evaluation outside the permitted fixed-N capped Hilbert space.
        shifts = model.delta[idx]  # (B,K,C,sites)
        proposed = states[:, :, None, :] + shifts
        proposed = jnp.where(valid[..., None], proposed, states[:, :, None, :])
        neighbor_amplitudes = ansatz.apply(
            params, proposed.reshape((n_batch * k * bond_chunk_size, n_sites))).reshape(
            (n_batch, k, bond_chunk_size, k))

        # Coefficients equal those of BoseHubbard.neighbors; no change to
        # flux phases, hopping convention, bosonic factors or boundary twists.
        coeff = (jnp.conj(model.hop[idx])
                 * jnp.sqrt(n_src.astype(jnp.float64)
                            * (n_dst.astype(jnp.float64) + 1.0)))
        coeff = jnp.where(valid, coeff, jnp.zeros_like(coeff))
        hopping = jnp.einsum('brc,brch->brh', coeff, neighbor_amplitudes)
        return hpsi + hopping, None

    hpsi, _ = jax.lax.scan(add_hopping, hpsi0, edge_ids)
    # E_L = B @ A^{-1}; batched solve, no explicit inverse.
    # base[replica,head] = A[head,replica].
    return jnp.swapaxes(jnp.linalg.solve(base, hpsi), -1, -2)


def local_energy_trace(model, ansatz, params, states):
    return jnp.trace(local_energy_matrix(model, ansatz, params, states), axis1=-2, axis2=-1)


def vmc_surrogate(model, ansatz, params, states, *, return_local_energies=False):
    """Same complex VMC covariance estimator and determinant-phase gradient."""
    e = local_energy_trace(model, ansatz, params, states)
    good = jnp.isfinite(e.real) & jnp.isfinite(e.imag)
    count = jnp.maximum(jnp.sum(good), 1)
    mean = jnp.sum(jnp.where(good, e, 0j)) / count
    residual = jax.lax.stop_gradient(jnp.where(good, e - mean, 0j))
    correction = count / jnp.maximum(count - 1, 1)
    logs = batch_complex_logdet(ansatz.apply, params, states)
    logs = jnp.where(good, logs, 0j)
    loss = 2. * correction / count * jnp.sum(jnp.real(jnp.conj(residual) * logs))
    if return_local_energies:
        # The original bosonic surrogate has a Bessel correction count/(count-1).
        # To make the NES sample-space SPRING b vector consistent with its
        # gradient, weight the centered valid local energies by M/(count-1).
        # Invalid walkers contribute exactly zero centered energy.
        effective = mean + (states.shape[0] / jnp.maximum(count - 1, 1)) * (
            jnp.where(good, e - mean, 0j))
        return loss, (mean, count, jnp.std(e.real), jax.lax.stop_gradient(effective))
    return loss, (mean, count, jnp.std(e.real))
