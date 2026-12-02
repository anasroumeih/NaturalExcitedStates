from __future__ import annotations

import numpy as np

from .hamiltonians import HamiltonianSpec, toric_code_exact_ground_energy
from .evaluation import own_ed_reference


def toric_code_ground_reference(hspec: HamiltonianSpec, k: int):
    """Analytic toric-code low-energy reference on a periodic square lattice."""
    if hspec.name != "toric_code":
        return None, "not a toric-code Hamiltonian"
    if not hspec.pbc:
        return None, "toric-code analytic degeneracy reference requires pbc=True"
    if k > 5:
        return None, "toric-code analytic reference currently covers k <= 5 only"

    e0 = float(toric_code_exact_ground_energy(hspec))

    if k <= 4:
        return (
            np.full(k, e0, dtype=np.float64),
            "toric_code_exact_4fold_ground_degeneracy",
        )

    gap = 4.0 * min(float(hspec.Je), float(hspec.Jm))
    vals = np.asarray([e0, e0, e0, e0, e0 + gap], dtype=np.float64)
    return vals, "toric_code_exact_4fold_ground_plus_first_excitation"



def heisenberg_4x4_reference(hspec: HamiltonianSpec, k: int):
    """Stored lowest 10 energies for the 4x4 periodic spin-1/2 AFM.

    H = J * sum_<ij> S_i . S_j, with J > 0, total S^z = 0.
    Each distinct eigenvector counts toward k, including repeated energies
    from exact degeneracies. Numbers were calculated *once* with sparse
    diagonalization in the C(16, 8) = 12,870 dimensional Sz=0 sector.

    No reference diagonalization is performed when this function is called.
    """
    if hspec.name != "heisenberg":
        return None, "not a Heisenberg Hamiltonian"
    if tuple(hspec.shape) != (4, 4):
        return None, "stored 4x4 Heisenberg reference requires shape=(4,4)"
    if not hspec.pbc:
        return None, "stored 4x4 Heisenberg reference requires pbc=True"
    if hspec.magnetization != 0:
        return None, "stored 4x4 Heisenberg reference requires magnetization=0"
    if float(hspec.J) <= 0.0:
        return None, "stored 4x4 Heisenberg reference requires J > 0"

    # Sorted eigenvalues; degeneracies are intentionally repeated.
    vals_j1 = np.asarray(
        [
            -11.228483208429,
            -10.649884872663,
            -9.517687983937,
            -8.886442407807,
            -8.886442407807,
            -8.886442407807,
            -8.886442407807,
            -8.794378908138,
            -8.794378908138,
            -8.794378908138,
        ],
        dtype=np.float64,
    )
    if not 1 <= k <= len(vals_j1):
        return None, "stored 4x4 Heisenberg reference covers only 1 <= k <= 10"

    return (
        vals_j1[:k] * float(hspec.J),
        "stored_exact_heisenberg_4x4_pbc_mz0",
    )


def heisenberg_6x6_reference(hspec: HamiltonianSpec, k: int):
    """Stored exact reference for the 6x6 periodic Heisenberg AFM.

    Hamiltonian convention:
        H = J * sum_<ij> S_i . S_j

    Stored J=1 values in the Mz=0 sector:
        E0 = -24.4393974
        E1 = E0 + 0.287538 = -24.1518594

    The first excitation is the S=1 triplet; its Mz=0 component is therefore
    present in the zero-magnetization sector used by NES.
    """
    if hspec.name != "heisenberg":
        return None, "not a Heisenberg Hamiltonian"
    if tuple(hspec.shape) != (6, 6):
        return None, "stored Heisenberg reference is only for shape=(6,6)"
    if not hspec.pbc:
        return None, "stored 6x6 Heisenberg reference requires pbc=True"
    if hspec.magnetization != 0:
        return None, "stored 6x6 Heisenberg reference requires magnetization=0"
    if float(hspec.J) <= 0.0:
        return None, "stored 6x6 Heisenberg reference requires antiferromagnetic J > 0"

    vals_j1 = np.asarray(
        [-24.4393974, -24.1518594],
        dtype=np.float64,
    )

    if k > len(vals_j1):
        return (
            None,
            "stored 6x6 Heisenberg reference currently covers k <= 2 only; "
            "refusing to launch a 6x6 ED/Lanczos calculation",
        )

    return (
        vals_j1[:k] * float(hspec.J),
        "stored_exact_heisenberg_6x6_pbc_mz0",
    )


def netket_reference_energies(
    hspec: HamiltonianSpec,
    k: int,
    max_states: int = 2_000_000,
):
    """Optional NetKet Lanczos/exact reference."""
    if hspec.name == "toric_code":
        return (
            None,
            "NetKet reference for toric_code is not implemented in this "
            "project; using analytic/own ED instead",
        )

    try:
        import netket as nk
    except Exception as exc:  # pragma: no cover
        return None, f"NetKet unavailable: {type(exc).__name__}: {exc}"

    try:
        shape = hspec.shape

        if len(shape) == 1:
            graph = nk.graph.Chain(length=shape[0], pbc=hspec.pbc)
        elif len(shape) == 2:
            graph = nk.graph.Grid(extent=shape, pbc=hspec.pbc)
        else:
            return None, f"NetKet reference supports 1D/2D only, got {shape}"

        if hspec.name == "tfim":
            hi = nk.hilbert.Spin(s=0.5, N=hspec.N)
            op = nk.operator.Ising(
                hilbert=hi,
                graph=graph,
                h=hspec.g,
                J=hspec.J,
            )
        elif hspec.name == "heisenberg":
            if hspec.magnetization == 0:
                hi = nk.hilbert.Spin(
                    s=0.5,
                    N=hspec.N,
                    total_sz=0,
                )
            else:
                hi = nk.hilbert.Spin(
                    s=0.5,
                    N=hspec.N,
                )

            op = nk.operator.Heisenberg(
                hilbert=hi,
                graph=graph,
                J=hspec.J,
            )
        else:
            return None, f"unknown Hamiltonian {hspec.name}"

        if hi.n_states > max_states:
            return (
                None,
                f"NetKet ED skipped because hilbert size {hi.n_states} "
                f"> max_states={max_states}",
            )

        vals = nk.exact.lanczos_ed(
            op,
            k=k,
            compute_eigenvectors=False,
        )
        vals = np.asarray(vals, dtype=np.float64)

        if hspec.name == "heisenberg":
            vals /= 4.0

        vals.sort()

        source = (
            "netket_lanczos_ed_rescaled_spin_operator"
            if hspec.name == "heisenberg"
            else "netket_lanczos_ed"
        )

        return vals[:k], source

    except Exception as exc:  # pragma: no cover
        return None, f"NetKet reference failed: {type(exc).__name__}: {exc}"


def get_reference_energies(
    hspec: HamiltonianSpec,
    k: int,
    prefer: str = "auto",
    own_ed_max_sites: int = 14,
    netket_max_states: int = 2_000_000,
):
    """Return (energies_or_None, source_message)."""
    prefer = prefer.lower()

    if prefer == "none":
        return None, "reference disabled"

    if (
        hspec.name == "toric_code"
        and prefer in ("auto", "toric", "analytic")
    ):
        vals, msg = toric_code_ground_reference(hspec, k)

        if vals is not None:
            return vals, msg

        if prefer in ("toric", "analytic"):
            return None, msg

    # Heisenberg reference="auto" is stored-only, with NO NetKet/ED fallback.
    # An unsupported shape or k simply returns (None, reason), rather than
    # unexpectedly launching an expensive reference computation.
    # Explicit reference="netket" or "ed" still opts into those methods.
    if hspec.name == "heisenberg" and prefer == "auto":
        if tuple(hspec.shape) == (4, 4):
            return heisenberg_4x4_reference(hspec, k)
        if tuple(hspec.shape) == (6, 6):
            return heisenberg_6x6_reference(hspec, k)
        return None, (
            f"no stored Heisenberg energies for shape={tuple(hspec.shape)}; "
            "automatic reference diagonalization disabled"
        )

    if prefer in ("netket", "auto"):
        vals, msg = netket_reference_energies(
            hspec,
            k,
            max_states=netket_max_states,
        )

        if vals is not None:
            return vals, msg

        if prefer == "netket":
            return None, msg

    if prefer in ("ed", "own_ed", "auto"):
        vals, msg = own_ed_reference(
            hspec,
            k,
            max_sites=own_ed_max_sites,
        )

        if vals is not None:
            return vals, msg

        return None, msg

    return None, f"unknown reference mode: {prefer}"
