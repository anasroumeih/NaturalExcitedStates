from __future__ import annotations

import jax
import jax.numpy as jnp

from .hamiltonians import HamiltonianSpec, diag_energy


def amplitude_matrix(apply_fun, params, bundle: jnp.ndarray) -> jnp.ndarray:
    """Physical NES matrix A[i,j] = psi_i(sigma_j), with no determinant jitter."""
    return apply_fun(params, bundle).T


def signed_logdet_bundle(apply_fun, params, bundle: jnp.ndarray):
    """Return determinant phase/sign and log absolute determinant.

    For a complex amplitude matrix, the first return value is a unit-modulus
    complex phase.  The second return value is always real.
    """
    return jnp.linalg.slogdet(amplitude_matrix(apply_fun, params, bundle))


def logabsdet_bundle(apply_fun, params, bundle: jnp.ndarray):
    return signed_logdet_bundle(apply_fun, params, bundle)[1]


def complex_logdet_bundle(apply_fun, params, bundle: jnp.ndarray):
    """Stable complex log(det A) used for complex VMC/SR derivatives.

    slogdet avoids explicitly forming a potentially very small/large
    determinant.  angle(sign) supplies the determinant phase.  Away from
    det(A)=0 its directional derivative is Tr(A^{-1} dA), as required.
    """
    sign, logabs = signed_logdet_bundle(apply_fun, params, bundle)
    return logabs + 1j * jnp.angle(sign)


def batch_logabsdet(apply_fun, params, bundles: jnp.ndarray):
    return jax.vmap(
        lambda bundle: logabsdet_bundle(apply_fun, params, bundle)
    )(bundles)


def batch_complex_logdet(apply_fun, params, bundles: jnp.ndarray):
    return jax.vmap(
        lambda bundle: complex_logdet_bundle(apply_fun, params, bundle)
    )(bundles)


def amplitude_matrix_diagnostics_bundle(
    apply_fun,
    params,
    bundle: jnp.ndarray,
):
    """Return smallest/largest singular values and condition number of A."""
    A = amplitude_matrix(apply_fun, params, bundle)
    singular_values = jnp.linalg.svd(A, compute_uv=False)
    smax = singular_values[0]
    smin = singular_values[-1]
    real_dtype = singular_values.dtype
    cond = jnp.where(
        smin > 0,
        smax / smin,
        jnp.asarray(jnp.inf, dtype=real_dtype),
    )
    return smin, smax, cond


def batch_amplitude_matrix_diagnostics(
    apply_fun,
    params,
    bundles: jnp.ndarray,
):
    return jax.vmap(
        lambda bundle: amplitude_matrix_diagnostics_bundle(
            apply_fun,
            params,
            bundle,
        )
    )(bundles)


def local_energy_matrix_bundle_vectorized(
    apply_fun, params, bundle, hspec, bonds, chunk_size: int = 128,
):
    """Batch Hamiltonian connections across replicas and terms.

    Each FFN call receives up to k * terms_per_chunk configurations.
    A and B retain the exact determinant NES definitions; gradient sees
    precisely the same physical local energies as the original implementation.
    """
    from .hamiltonians import connected_configs_and_coeffs
    A = amplitude_matrix(apply_fun, params, bundle)
    k, N = bundle.shape
    flips, coeff = connected_configs_and_coeffs(bundle, hspec, bonds)
    T = int(coeff.shape[1])
    per_chunk = max(1, int(chunk_size) // k) if chunk_size > 0 else T
    nchunks = (T + per_chunk - 1) // per_chunk
    tpad = nchunks * per_chunk - T
    flips = jnp.pad(flips, ((0, 0), (0, tpad), (0, 0)))
    coeff = jnp.pad(coeff, ((0, 0), (0, tpad)))
    chunks = flips.reshape(k, nchunks, per_chunk, N).transpose(1, 0, 2, 3)
    weights = coeff.reshape(k, nchunks, per_chunk).transpose(1, 0, 2)

    def add_chunk(B, data):
        x, c = data
        val = apply_fun(params, x.reshape(k * per_chunk, N))
        val = val.reshape(k, per_chunk, k)
        contribution = jnp.einsum("rti,rt->ir", val, c)
        return B + contribution, None

    d = diag_energy(bundle, hspec, bonds).astype(A.dtype)
    B0 = A * d[None, :]
    B, _ = jax.lax.scan(add_chunk, B0, (chunks, weights))
    Ainv = jnp.linalg.solve(A, jnp.eye(k, dtype=A.dtype))
    return B @ Ainv


def local_energy_matrix_bundle(
    apply_fun,
    params,
    bundle: jnp.ndarray,
    hspec: HamiltonianSpec,
    bonds: jnp.ndarray,
    *, vectorized: bool = False, chunk_size: int = 128,
):
    """NES local energy matrix E_L(X)=B(X) A(X)^{-1}.

    This expression is valid for both real and complex neural amplitudes.
    """
    if vectorized:
        return local_energy_matrix_bundle_vectorized(apply_fun, params, bundle, hspec, bonds, chunk_size)
    A = amplitude_matrix(apply_fun, params, bundle)
    dtype = A.dtype
    k, N = bundle.shape
    Ainv = jnp.linalg.solve(A, jnp.eye(k, dtype=dtype))

    d = diag_energy(bundle, hspec, bonds).astype(dtype)
    B = A * d[None, :]

    if hspec.name == "tfim":
        g = jnp.asarray(hspec.g, dtype=dtype)
        for rep in range(k):
            for site in range(N):
                new_config = bundle[rep].at[site].multiply(-1)
                values = apply_fun(params, new_config[None, :])[0].astype(dtype)
                B = B.at[:, rep].add(-g * values)

    elif hspec.name == "heisenberg":
        J = jnp.asarray(hspec.J, dtype=dtype)
        for rep in range(k):
            spins = bundle[rep]
            for bond in range(bonds.shape[0]):
                i = bonds[bond, 0]
                j = bonds[bond, 1]
                active = spins[i] != spins[j]
                new_config = (
                    spins.at[i]
                    .multiply(-1)
                    .at[j]
                    .multiply(-1)
                )
                values = apply_fun(params, new_config[None, :])[0].astype(dtype)
                B = B.at[:, rep].add(
                    jnp.where(active, 0.5 * J, 0.0) * values
                )

    elif hspec.name == "toric_code":
        Je = jnp.asarray(hspec.Je, dtype=dtype)
        stars = bonds[0]
        for rep in range(k):
            spins = bundle[rep]
            for star in range(stars.shape[0]):
                indices = stars[star]
                new_config = spins.at[indices].multiply(-1)
                values = apply_fun(params, new_config[None, :])[0].astype(dtype)
                B = B.at[:, rep].add(-Je * values)
    else:
        raise ValueError(hspec.name)

    return B @ Ainv


def batch_local_energy_matrix(
    apply_fun,
    params,
    bundles: jnp.ndarray,
    hspec: HamiltonianSpec,
    bonds: jnp.ndarray,
    *, vectorized: bool = False, chunk_size: int = 128,
):
    return jax.vmap(
        lambda bundle: local_energy_matrix_bundle(
            apply_fun,
            params,
            bundle,
            hspec,
            bonds,
            vectorized=vectorized, chunk_size=chunk_size,
        )
    )(bundles)


def _local_energy_bundle_valid(
    apply_fun,
    params,
    bundle: jnp.ndarray,
    hspec: HamiltonianSpec,
    bonds: jnp.ndarray,
    *, vectorized: bool = False, chunk_size: int = 128,
):
    return jnp.trace(
        local_energy_matrix_bundle(
            apply_fun,
            params,
            bundle,
            hspec,
            bonds,
            vectorized=vectorized, chunk_size=chunk_size,
        )
    )


def local_energy_bundle(
    apply_fun,
    params,
    bundle: jnp.ndarray,
    hspec: HamiltonianSpec,
    bonds: jnp.ndarray,
    *, vectorized: bool = False, chunk_size: int = 128,
):
    return _local_energy_bundle_valid(
        apply_fun,
        params,
        bundle,
        hspec,
        bonds,
        vectorized=vectorized, chunk_size=chunk_size,
    )


def batch_local_energy(
    apply_fun,
    params,
    bundles: jnp.ndarray,
    hspec: HamiltonianSpec,
    bonds: jnp.ndarray,
    *, vectorized: bool = False, chunk_size: int = 128,
):
    return jax.vmap(
        lambda bundle: local_energy_bundle(
            apply_fun,
            params,
            bundle,
            hspec,
            bonds,
            vectorized=vectorized, chunk_size=chunk_size,
        )
    )(bundles)


def vmc_surrogate_loss(
    apply_fun,
    params,
    bundles: jnp.ndarray,
    hspec: HamiltonianSpec,
    bonds: jnp.ndarray,
    *, vectorized: bool = False, chunk_size: int = 128,
    return_local_energies: bool = False,
):
    """Real-valued VMC surrogate valid for real or complex NES amplitudes.

    Let Psi(X)=det A(X), O_a=d log Psi / d theta_a for real parameter
    coordinates theta_a, and E_L be the expanded-system local energy.  The
    energy gradient is

        dE/dtheta_a = 2 Re < O_a^* (E_L - E) >.

    Differentiating the real surrogate below produces exactly this expression.
    Unlike a surrogate using only log|Psi|, it keeps derivatives of the
    determinant phase and is therefore suitable for genuinely complex NQS.
    """
    e_loc = batch_local_energy(
        apply_fun,
        params,
        bundles,
        hspec,
        bonds,
        vectorized=vectorized, chunk_size=chunk_size,
    )
    e_mean = jnp.mean(e_loc)

    logpsi = batch_complex_logdet(apply_fun, params, bundles)
    centered_e = jax.lax.stop_gradient(e_loc - e_mean)

    loss = jnp.mean(
        2.0 * jnp.real(jnp.conj(centered_e) * logpsi)
    )

    # For a Hermitian Hamiltonian the exact energy is real.  A finite Monte
    # Carlo sample can leave a small imaginary component; do not feed that
    # sampling noise into Python float/logging code.
    # Legacy calls keep their exact scalar energy auxiliary value. SPRING's
    # sample-space mode can reuse these already-computed local energies without
    # an additional expensive Hamiltonian evaluation.
    if return_local_energies:
        return loss, (jnp.real(e_mean), jax.lax.stop_gradient(e_loc))
    return loss, jnp.real(e_mean)
