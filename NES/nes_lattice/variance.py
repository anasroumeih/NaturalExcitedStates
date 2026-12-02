from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .nes import (
    batch_amplitude_matrix_diagnostics,
    batch_local_energy_matrix,
)


def _finite_quantile(values: np.ndarray, quantile: float) -> float:
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    return float(np.quantile(finite, quantile))


def amplitude_matrix_condition_stats(
    smin: np.ndarray,
    smax: np.ndarray,
    condition_numbers: np.ndarray,
) -> dict:
    smin = np.asarray(smin, dtype=np.float64)
    smax = np.asarray(smax, dtype=np.float64)
    condition_numbers = np.asarray(condition_numbers, dtype=np.float64)

    finite_cond = condition_numbers[np.isfinite(condition_numbers)]
    cond_max = float(np.max(finite_cond)) if finite_cond.size else float("inf")

    return {
        "amplitude_smin_min": _finite_quantile(smin, 0.0),
        "amplitude_smin_q01": _finite_quantile(smin, 0.01),
        "amplitude_smin_q05": _finite_quantile(smin, 0.05),
        "amplitude_smin_median": _finite_quantile(smin, 0.50),
        "amplitude_smax_median": _finite_quantile(smax, 0.50),
        "amplitude_cond_median": _finite_quantile(condition_numbers, 0.50),
        "amplitude_cond_q95": _finite_quantile(condition_numbers, 0.95),
        "amplitude_cond_q99": _finite_quantile(condition_numbers, 0.99),
        "amplitude_cond_max": cond_max,
        "amplitude_cond_fraction_gt_1e4": float(
            np.mean(condition_numbers > 1.0e4)
        ),
        "amplitude_cond_fraction_gt_1e6": float(
            np.mean(condition_numbers > 1.0e6)
        ),
        "amplitude_cond_nonfinite_fraction": float(
            np.mean(~np.isfinite(condition_numbers))
        ),
    }


def local_energy_matrix_norm_stats(local_energy_mats: np.ndarray) -> dict:
    """Heavy-tail diagnostics; preserves complex local-energy matrices."""
    mats = np.asarray(local_energy_mats)
    norms = np.linalg.norm(mats, axis=(1, 2))
    return {
        "local_energy_matrix_norm_median": _finite_quantile(norms, 0.50),
        "local_energy_matrix_norm_q95": _finite_quantile(norms, 0.95),
        "local_energy_matrix_norm_q99": _finite_quantile(norms, 0.99),
        "local_energy_matrix_norm_max": _finite_quantile(norms, 1.0),
        "local_energy_matrix_nonfinite_fraction": float(
            np.mean(~np.isfinite(norms))
        ),
    }


def nes_energy_matrix_stats(
    local_energy_mats,
    *,
    compute_variance: bool = True,
) -> dict:
    """NES matrix statistics for real or complex amplitudes.

    Complex local-energy matrices must not be cast to float.  The exact
    eigenvalues of the mean matrix are real for a Hermitian Hamiltonian, while
    finite-sample noise can leave small imaginary components; both are logged.

    The complex state-wise variance is estimated as
        mean |e_i(X)-mean(e_i)|^2
    after transforming each sample to the eigenbasis of the mean matrix.
    """
    mats = np.asarray(local_energy_mats)
    if mats.ndim != 3:
        raise ValueError(
            "local_energy_mats must have shape (n,k,k), "
            f"got {mats.shape}"
        )
    n, k, k2 = mats.shape
    if k != k2:
        raise ValueError(
            "local_energy_mats must be square in last axes, "
            f"got {mats.shape}"
        )

    mean_mat = np.mean(mats, axis=0)
    eigvals, eigvecs = np.linalg.eig(mean_mat)
    order = np.argsort(eigvals.real)
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    eigvec_cond = float(np.linalg.cond(eigvecs))

    out = {
        # Backward-compatible real part plus explicit imaginary part.
        "energy_matrix_mean": mean_mat.real.tolist(),
        "energy_matrix_mean_imag": mean_mat.imag.tolist(),
        "energy_matrix_eigvals": eigvals.real.tolist(),
        "energy_matrix_eigvals_imag": eigvals.imag.tolist(),
        "n_energy_matrix_samples": int(n),
        "energy_matrix_eigvec_cond": eigvec_cond,
        "energy_matrix_reliable": bool(
            np.isfinite(eigvec_cond) and eigvec_cond < 1.0e3
        ),
    }
    out.update(local_energy_matrix_norm_stats(mats))

    if compute_variance:
        eigvecs_inv = np.linalg.inv(eigvecs)
        demixed = np.einsum(
            "ab,nbc,cd->nad",
            eigvecs_inv,
            mats,
            eigvecs,
        )
        diag_samples = np.diagonal(
            demixed,
            axis1=1,
            axis2=2,
        )

        if n > 1:
            centered = diag_samples - np.mean(diag_samples, axis=0)
            state_variances = (
                np.sum(np.abs(centered) ** 2, axis=0) / (n - 1)
            )
        else:
            state_variances = np.zeros((k,), dtype=np.float64)

        state_variances = np.real(state_variances)
        state_mean_energy_std_errors = np.sqrt(
            np.maximum(state_variances, 0.0) / max(n, 1)
        )

        out.update(
            {
                "state_energy_variances": state_variances.tolist(),
                "state_energy_std_errors": (
                    state_mean_energy_std_errors.tolist()
                ),
                "state_mean_energy_std_errors": (
                    state_mean_energy_std_errors.tolist()
                ),
                "n_variance_samples": int(n),
                "state_variance_reliable": bool(
                    np.isfinite(eigvec_cond) and eigvec_cond < 1.0e3
                ),
            }
        )

    return out


def energy_matrix_from_bundles(
    apply_fun,
    params,
    bundles,
    hspec,
    bonds,
    *,
    compute_variance: bool = False,
    vectorized: bool = False, chunk_size: int = 128,
) -> dict:
    mats = batch_local_energy_matrix(
        apply_fun,
        params,
        bundles,
        hspec,
        bonds,
        vectorized=vectorized,
        chunk_size=chunk_size,
    )
    smin, smax, condition_numbers = batch_amplitude_matrix_diagnostics(
        apply_fun,
        params,
        bundles,
    )

    mats_np = np.asarray(jax.device_get(mats))
    out = nes_energy_matrix_stats(
        mats_np,
        compute_variance=compute_variance,
    )
    out.update(
        amplitude_matrix_condition_stats(
            np.asarray(jax.device_get(smin)),
            np.asarray(jax.device_get(smax)),
            np.asarray(jax.device_get(condition_numbers)),
        )
    )
    return out


def variance_from_bundles(apply_fun, params, bundles, hspec, bonds) -> dict:
    return energy_matrix_from_bundles(
        apply_fun,
        params,
        bundles,
        hspec,
        bonds,
        compute_variance=True,
    )


def nes_energy_matrix_variance(local_energy_mats) -> dict:
    return nes_energy_matrix_stats(
        local_energy_mats,
        compute_variance=True,
    )


@jax.jit
def scalar_local_energy_variance(
    apply_fun,
    params,
    bundles,
    hspec,
    bonds,
):
    mats = batch_local_energy_matrix(
        apply_fun,
        params,
        bundles,
        hspec,
        bonds,
    )
    traces = jnp.trace(mats, axis1=-2, axis2=-1)
    mean = jnp.mean(traces)
    variance = jnp.mean(jnp.abs(traces - mean) ** 2)
    return variance, mean
