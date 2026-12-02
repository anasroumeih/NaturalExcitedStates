from __future__ import annotations

from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from .hamiltonians import (
    HamiltonianSpec,
    apply_hamiltonian_to_state_values,
    basis_shape_for_hamiltonian,
    dense_hamiltonian_np,
)
from .lattice import make_basis
from .sampler import init_configs, make_config_sampler

SamplerKind = Literal["generic", "toric"]
GenericMoveType = Literal["single_flip", "pair_flip"]


def _resolve_evaluation_sampler(
    hspec: HamiltonianSpec,
    sampler_kind: SamplerKind | None,
    generic_move_type: GenericMoveType | None,
) -> tuple[SamplerKind, GenericMoveType]:
    if sampler_kind is None:
        sampler_kind = "toric" if hspec.move_type == "toric" else "generic"

    if sampler_kind not in ("generic", "toric"):
        raise ValueError("sampler_kind must be 'generic' or 'toric'.")

    if generic_move_type is None:
        generic_move_type = (
            "pair_flip"
            if hspec.move_type == "pair_flip"
            else "single_flip"
        )

    if generic_move_type not in ("single_flip", "pair_flip"):
        raise ValueError(
            "generic_move_type must be 'single_flip' or 'pair_flip'."
        )
    return sampler_kind, generic_move_type


def exact_span_matrices(
    apply_fun,
    params,
    hspec: HamiltonianSpec,
    bonds: jnp.ndarray,
    *, vectorized: bool = False, chunk_size: int = 2048,
):
    basis_np = make_basis(
        basis_shape_for_hamiltonian(hspec),
        hspec.magnetization,
    )
    basis = jnp.asarray(basis_np)

    psi = apply_fun(params, basis)
    Hpsi = apply_hamiltonian_to_state_values(
        apply_fun,
        params,
        basis,
        hspec,
        bonds,
        vectorized=vectorized, chunk_size=chunk_size,
    )

    # Quantum-mechanical inner product: conjugate the bra.
    S = jnp.conj(psi).T @ psi
    H = jnp.conj(psi).T @ Hpsi

    return np.asarray(S), np.asarray(H)


def sampled_span_matrices(
    apply_fun,
    params,
    hspec: HamiltonianSpec,
    bonds: jnp.ndarray,
    key,
    n_chains: int = 128,
    n_samples: int = 32,
    sweep_steps: int | None = None,
    burn_in: int | None = None,
    toric_loop_prob: float = 0.10,
    toric_single_flip_prob: float = 0.0,
    sampler_kind: SamplerKind | None = None,
    generic_move_type: GenericMoveType | None = None,
    vectorized: bool = False, chunk_size: int = 2048,
):
    N = hspec.N
    sampler_kind, generic_move_type = _resolve_evaluation_sampler(
        hspec,
        sampler_kind,
        generic_move_type,
    )

    if sweep_steps is None:
        sweep_steps = max(1, N)
    if burn_in is None:
        burn_in = 10 * max(1, N)

    move_type = "toric" if sampler_kind == "toric" else generic_move_type

    sampler = make_config_sampler(
        apply_fun,
        hspec.shape,
        move_type,
        n_chains,
        n_samples,
        sweep_steps,
        burn_in,
        n_sites=hspec.N,
        toric_loop_prob=toric_loop_prob,
        toric_single_flip_prob=toric_single_flip_prob,
        sampler_kind=sampler_kind,
    )

    key_init, key_sample = jax.random.split(key)
    configs0 = init_configs(
        key_init,
        n_chains,
        hspec.shape,
        move_type,
        n_sites=hspec.N,
        sampler_kind=sampler_kind,
    )
    samples, _, stats = sampler(params, key_sample, configs0)

    psi = apply_fun(params, samples)
    Hpsi = apply_hamiltonian_to_state_values(
        apply_fun,
        params,
        samples,
        hspec,
        bonds,
        vectorized=vectorized, chunk_size=chunk_size,
    )

    # q(sigma) proportional to sum_i |psi_i(sigma)|^2.
    q = jnp.sum(jnp.abs(psi) ** 2, axis=1) + 1e-12
    invq = 1.0 / q

    S = (
        jnp.einsum(
            "ma,mb,m->ab",
            jnp.conj(psi),
            psi,
            invq,
        )
        / samples.shape[0]
    )
    H = (
        jnp.einsum(
            "ma,mb,m->ab",
            jnp.conj(psi),
            Hpsi,
            invq,
        )
        / samples.shape[0]
    )

    stats_out = {name: float(value) for name, value in stats.items()}
    stats_out["sampler_kind"] = sampler_kind
    stats_out["generic_move_type"] = generic_move_type
    stats_out["requested_sweep_steps"] = int(sweep_steps)
    stats_out["requested_burn_in"] = int(burn_in)

    return np.asarray(S), np.asarray(H), stats_out


def span_energies_from_matrices(
    S: np.ndarray,
    H: np.ndarray,
    jitter: float = 1e-6,
    rcond: float = 1e-10,
    return_info: bool = False,
):
    """Solve H c = E S c for real or complex span matrices.

    Canonical orthogonalization drops unsupported overlap directions.  Both S
    and H are Hermitized using the conjugate transpose before diagonalization.
    """
    S = np.asarray(S)
    H = np.asarray(H)

    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError(f"S must be square, got shape {S.shape}")
    if H.shape != S.shape:
        raise ValueError(
            f"H and S must have equal shapes, got H={H.shape}, S={S.shape}"
        )

    k = S.shape[0]
    S = 0.5 * (S + S.conj().T)
    H = 0.5 * (H + H.conj().T)

    if not np.all(np.isfinite(S)) or not np.all(np.isfinite(H)):
        vals = np.full((k,), np.nan, dtype=np.float64)
        info = {
            "S_min_eig": np.nan,
            "S_max_eig": np.nan,
            "S_rank": 0,
            "S_floor": float(jitter),
            "S_num_dropped": k,
            "S_num_clipped": k,
            "S_eigenvalues": [],
        }
        return (vals, np.inf, info) if return_info else (vals, np.inf)

    overlap_eigs, U = np.linalg.eigh(S)
    overlap_eigs = np.real(np.asarray(overlap_eigs, dtype=np.float64))

    smax = float(max(np.max(overlap_eigs), jitter, 1e-30))
    sfloor = float(max(jitter, rcond * smax))
    keep = overlap_eigs > sfloor
    rank = int(np.sum(keep))
    num_dropped = int(k - rank)

    vals = np.full((k,), np.nan, dtype=np.float64)
    cond = np.inf

    if rank > 0:
        retained_eigs = overlap_eigs[keep]
        retained_vectors = U[:, keep]

        # X^dagger S X = I.
        X = retained_vectors / np.sqrt(retained_eigs)[None, :]
        Heff = X.conj().T @ H @ X
        Heff = 0.5 * (Heff + Heff.conj().T)

        retained_energies = np.linalg.eigvalsh(Heff)
        retained_energies = np.real(retained_energies)
        retained_energies.sort()
        vals[:rank] = retained_energies
        cond = float(np.max(retained_eigs) / np.min(retained_eigs))

    info = {
        "S_min_eig": float(np.min(overlap_eigs)),
        "S_max_eig": float(np.max(overlap_eigs)),
        "S_rank": rank,
        "S_floor": sfloor,
        "S_num_dropped": num_dropped,
        "S_num_clipped": num_dropped,
        "S_eigenvalues": [float(value) for value in overlap_eigs],
    }

    if return_info:
        return vals, cond, info
    return vals, cond


def evaluate_span(
    apply_fun,
    params,
    hspec: HamiltonianSpec,
    bonds: jnp.ndarray,
    key,
    exact_if_sites_leq: int = 16,
    eval_samples: int = 32,
    eval_chains: int = 128,
    jitter: float = 1e-6,
    sweep_steps: int | None = None,
    burn_in: int | None = None,
    toric_loop_prob: float = 0.10,
    toric_single_flip_prob: float = 0.0,
    sampler_kind: SamplerKind | None = None,
    generic_move_type: GenericMoveType | None = None,
    vectorized: bool = False, chunk_size: int = 2048,
):
    sampler_kind, generic_move_type = _resolve_evaluation_sampler(
        hspec,
        sampler_kind,
        generic_move_type,
    )

    if hspec.N <= exact_if_sites_leq:
        S, H = exact_span_matrices(apply_fun, params, hspec, bonds, vectorized=vectorized, chunk_size=chunk_size)
        energies, cond, info = span_energies_from_matrices(
            S,
            H,
            jitter,
            return_info=True,
        )
        info["method"] = "exact_span"
        info["accept_rate"] = None
        info["sampler_kind"] = sampler_kind
        info["generic_move_type"] = generic_move_type
        return energies, cond, info

    S, H, stats = sampled_span_matrices(
        apply_fun,
        params,
        hspec,
        bonds,
        key,
        n_chains=eval_chains,
        n_samples=eval_samples,
        sweep_steps=sweep_steps,
        burn_in=burn_in,
        toric_loop_prob=toric_loop_prob,
        toric_single_flip_prob=toric_single_flip_prob,
        sampler_kind=sampler_kind,
        generic_move_type=generic_move_type,
        vectorized=vectorized, chunk_size=chunk_size,
    )
    energies, cond, info = span_energies_from_matrices(
        S,
        H,
        jitter,
        return_info=True,
    )

    stats.update(info)
    stats["method"] = "sampled_span_q"
    return energies, cond, stats


def own_ed_reference(
    hspec: HamiltonianSpec,
    k: int,
    max_sites: int = 14,
):
    if hspec.N > max_sites:
        return None, (
            f"own ED skipped because N={hspec.N} > max_sites={max_sites}"
        )

    basis = make_basis(
        basis_shape_for_hamiltonian(hspec),
        hspec.magnetization,
    )
    H = dense_hamiltonian_np(hspec, basis)
    vals = np.linalg.eigvalsh(H)
    vals.sort()
    return vals[:k], "own_dense_ed"
