"""Physical observables for the fixed-N bosonic NES / Hofstadter-Bose-Hubbard code.

Drop into the SAME package as config.py, hamiltonian.py, ansatz.py, sampler.py.
Does not modify training, parameters, or persistent training walkers.

Conventions (MATCH hamiltonian.py):
    model.hop[e] multiplies a^dagger_dst a_src in H, with directed edge
    model.src[e] -> model.dst[e]. Both directions of each bond are stored.
    j_{src->dst} := i[H_bond,n_dst]
                   = -i hop a^dagger_dst a_src + i hop* a^dagger_src a_dst.
    Positive j means particle flow from src to dst.
    Fock amplitudes are for NORMALIZED occupation-number basis vectors.

IMPORTANT PHYSICS LIMITATIONS:
 * The new BoseHubbard supports explicit open/periodic boundaries.
   Current textures and pair lists respect physical boundaries.
 * SystemConfig.nmax=2 is the three-body-hard-core constraint. nmax=3 is not.
 * Each neural head is not necessarily an energy eigenstate. For physical
   excited-state observables, supply a coefficient column from the Ritz
   generalized eigenproblem (ritz_coefficients) rather than assuming head j.
 * Finite-MC energies, SWAP estimates, and particle entanglement are not proofs
   of topological order. Check finite-size/boundary effects and MC mixing.

Main API:
    ritz_coefficients(S,H)          Ritz energies and normalized head vectors
    sample_state(...)              independent chains for |sum c_j psi_j|^2
    measure_observables(...)        densities, currents, correlations, S2, etc.
    spatial_renyi2(...)            fixed-N 2-replica SWAP estimator
    particle_entanglement_spectrum(...)  EXACT particle RDM on small Fock bases
    current_current_correlations(...)   quantum <J_e J_f>, NOT products of means
    fit_central_charge(...)        open/periodic Calabrese-Cardy fit
    chern_number_from_twist_states(...) exact-basis twist-grid Chern diagnostic

All Monte Carlo error bars should be obtained from independent chain-blocks or
independent runs. Autocorrelated sweeps within a chain are never independent.
"""
from __future__ import annotations

from math import comb, pi

import numpy as np
import jax
import jax.numpy as jnp

from .sampler import initial_samples, metropolis_step


# ---------------------------------------------------------------------------
# State selection and Ritz-space mixing
# ---------------------------------------------------------------------------

def head_coefficients(ansatz, index: int = 0) -> np.ndarray:
    """Select one neural head; no guarantee that this is an eigenstate."""
    k = int(ansatz.cfg.k)
    if not 0 <= index < k:
        raise ValueError(f"head index must be between 0 and {k-1}")
    c = np.zeros(k, dtype=np.complex128)
    c[index] = 1
    return c


def _coefficients(ansatz, coefficients=None, head=0):
    c = head_coefficients(ansatz, head) if coefficients is None else np.asarray(coefficients, dtype=np.complex128)
    if c.shape != (int(ansatz.cfg.k),) or not np.all(np.isfinite(c)) or not np.any(abs(c) > 0):
        raise ValueError(f"Need nonzero, finite complex coefficients of shape ({ansatz.cfg.k},)")
    return jnp.asarray(c)


def ritz_coefficients(S, H, *, rcond=1e-10):
    """Solve H c = E S c, returning (energies, columns c, diagnostics).

    Rank-deficient overlap directions are REMOVED, not silently jitter-shifted.
    The returned vectors obey c^dagger S c=I to numerical precision. Both input
    matrices are Hermitized to remove Monte-Carlo anti-Hermitian noise.
    """
    S, H = np.asarray(S, np.complex128), np.asarray(H, np.complex128)
    if S.ndim != 2 or S.shape[0] != S.shape[1] or H.shape != S.shape:
        raise ValueError('S and H must be square matrices of identical shape')
    S = (S + S.conj().T) / 2
    H = (H + H.conj().T) / 2
    w, U = np.linalg.eigh(S)
    cutoff = max(float(np.max(w)) * rcond, 1e-14)
    keep = w > cutoff
    if not np.any(keep):
        raise ValueError('No supported Ritz directions in overlap matrix')
    X = U[:, keep] / np.sqrt(w[keep])[None, :]
    He = X.conj().T @ H @ X
    E, V = np.linalg.eigh((He + He.conj().T)/2)
    C = X @ V
    return E.real, C, {'rank': int(np.sum(keep)), 'dropped': int(np.sum(~keep)),
                       'overlap_condition': float(w[keep].max()/w[keep].min()),
                       'discarded_overlap_eigenvalues': w[~keep]}


def log_state_amplitude(ansatz, params, configs, coefficients):
    """Stable log(sum_j c_j psi_j(n)); accepts (..., sites)."""
    logs = ansatz.log_psi(params, configs)
    c = jnp.asarray(coefficients, dtype=jnp.complex128)
    max_real = jnp.max(jnp.real(logs), axis=-1)
    centered = jnp.exp(logs - max_real[..., None])
    total = jnp.sum(centered*c, axis=-1)
    return max_real + jnp.log(total)


# ---------------------------------------------------------------------------
# Pure-state Metropolis samples: distinct from determinant NES distribution
# ---------------------------------------------------------------------------

def sample_state(model, ansatz, params, key, *, coefficients=None, head=0,
                 chains=128, samples=64, sweeps=24, warmup=100):
    """Sample pure |phi(n)|^2, phi=sum_j coefficients[j]*psi_j(n).

    Returns (new_key, configs, stats). configs.shape=(samples, chains, sites).
    Chains are independent PRNG streams but measurements along each chain are
    correlated. The supplied key is consumed; training walkers are untouched.
    The existing sampler uses particle-number-weighted proposals with Hastings
    correction and respects the occupation cap.
    """
    chains, samples, sweeps, warmup = map(int, (chains, samples, sweeps, warmup))
    if chains < 2 or samples < 1 or sweeps < 1 or warmup < 0:
        raise ValueError('Require chains>=2, samples>=1, sweeps>=1 and warmup>=0')
    c = _coefficients(ansatz, coefficients, head)
    key, states = initial_samples(key, chains, 1, model)

    def transition_step(carry, unused):
        k, x = carry
        k, y, accept = metropolis_step(
            k, x, model,
            lambda theta, n: 2*jnp.real(log_state_amplitude(
                ansatz, theta, n[:, 0, :], c)),
            params)
        return (k, y), jnp.mean(accept.astype(jnp.float64))

    @jax.jit
    def run(k, x):
        def one_sweep(carry, unused):
            (k1, x1), rate = jax.lax.scan(transition_step, carry, None, length=sweeps)
            return (k1, x1), jnp.mean(rate)
        (k, x), _ = jax.lax.scan(one_sweep, (k, x), None, length=warmup)
        def one_saved(carry, unused):
            (new_key, new_states), rate = one_sweep(carry, None)
            return (new_key, new_states), (new_states[:, 0, :], rate)
        (k, x), (draws, rates) = jax.lax.scan(one_saved, (k, x), None, length=samples)
        return k, draws, jnp.mean(rates)

    key, draws, acceptance = run(key, states)
    out = np.asarray(jax.device_get(draws), dtype=np.int32)
    if not np.all(out.sum(axis=-1) == model.cfg.particles):
        raise AssertionError('Sampler violated fixed-particle-number constraint')
    return key, out, {'acceptance': float(acceptance), 'chains': chains,
                      'samples_per_chain': samples, 'proposals_between_samples': sweeps,
                      'sampler': 'pure_state_metropolis',
                      'state': 'Ritz_linear_combination' if coefficients is not None else f'neural_head_{head}'}


def _samples(samples, model):
    x = np.asarray(samples)
    if x.ndim not in (2, 3) or x.shape[-1] != model.cfg.sites:
        raise ValueError('samples must have shape (batch, sites) or (draws, chains, sites)')
    if np.any(x < 0) or np.any(x > model.cfg.nmax) or np.any(x.sum(-1) != model.cfg.particles):
        raise ValueError('Invalid bosonic configurations: occupation cap / particle number')
    return x.reshape(-1, x.shape[-1]).astype(np.int32, copy=False)


def _chain_sem(values, original_shape):
    """SEM of chain means; cannot remove between-chain mixing failures."""
    if len(original_shape) != 3 or original_shape[1] < 2:
        return np.full(np.shape(values)[1:], np.nan)
    a = np.asarray(values).reshape((original_shape[0], original_shape[1]) + np.shape(values)[1:])
    means = a.mean(axis=0)
    return means.std(axis=0, ddof=1) / np.sqrt(original_shape[1])


# ---------------------------------------------------------------------------
# Diagonal observables, all computed from |phi|^2 samples
# ---------------------------------------------------------------------------

def density_observables(model, samples):
    """Local density, occupation histogram, doublons and density covariance.

    covariance[i,j] = <n_i n_j>-<n_i><n_j> (includes i=j).
    pair_density[i,j] = <n_i(n_j-delta_ij)> (normal ordered).
    """
    x = _samples(samples, model)
    N, M = x.shape
    density = np.mean(x, axis=0)
    density2 = x.T @ x.astype(np.float64) / N
    covariance = density2 - np.outer(density, density)
    pair_density = density2 - np.diag(density)
    occ = np.stack([(x == v).mean(axis=0) for v in range(model.cfg.nmax+1)], axis=-1)
    return {'density': density.reshape(model.cfg.lx, model.cfg.ly),
            'density_flat': density,
            'density_sem': _chain_sem(x, np.shape(samples)),
            'occupation_probabilities': occ.reshape(model.cfg.lx, model.cfg.ly, -1),
            'doublon_density': np.mean(x*(x-1)/2, axis=0).reshape(model.cfg.lx, model.cfg.ly),
            'triple_density': np.mean(x*(x-1)*(x-2)/6, axis=0).reshape(model.cfg.lx, model.cfg.ly),
            'density_density': density2,
            'connected_density': covariance,
            'normal_ordered_pair_density': pair_density,
            'number_variance': np.diag(covariance).reshape(model.cfg.lx, model.cfg.ly),
            'particle_number_mean': float(x.sum(-1).mean())}


def density_structure_factor(model, samples, *, connected=True):
    """S(qx,qy)=1/M sum_ij exp[i q.(r_i-r_j)] C_ij.

    Uses allowed lattice momenta 2*pi*(mx/lx,my/ly). When connected=False
    includes Bragg/mean-density contribution.
    """
    d = density_observables(model, samples)
    C = d['connected_density'] if connected else d['density_density']
    coords = np.array([(x,y) for x in range(model.cfg.lx) for y in range(model.cfg.ly)])
    qx = 2*np.pi*np.fft.fftfreq(model.cfg.lx)
    qy = 2*np.pi*np.fft.fftfreq(model.cfg.ly)
    xx, yy = np.meshgrid(qx, qy, indexing='ij')
    wavevectors = np.column_stack([xx.ravel(), yy.ravel()])
    F = np.exp(1j*wavevectors@coords.T)
    S = np.einsum('qi,ij,qj->q', F, C, F.conj()).real / model.cfg.sites
    return {'qx': qx, 'qy': qy, 'S': S.reshape(model.cfg.lx, model.cfg.ly),
            'connected': bool(connected)}


# ---------------------------------------------------------------------------
# Normal ordered off-diagonal expectation values
# ---------------------------------------------------------------------------

def _log_numpy(ansatz, params, configurations, c, *, batch_size=512, log_fn=None):
    """Evaluate log(phi) in bounded JAX batches, with stable complex head mixing."""
    x = np.asarray(configurations, np.int32)
    if x.ndim != 2:
        raise ValueError('Configurations must be 2D')
    out = np.empty(len(x), np.complex128)
    fn = log_fn if log_fn is not None else jax.jit(lambda n: log_state_amplitude(ansatz, params, n, c))
    for start in range(0, len(x), batch_size):
        part = jnp.asarray(x[start:start+batch_size])
        out[start:start+len(part)] = np.asarray(fn(part))
    return out


def _local_monomials(model, ansatz, params, configurations, monomials, c, *,
                     batch_size=512, base_logs=None, log_fn=None):
    """Local (product of operators * psi)(n)/psi(n) for normal-ordered hops.

    Each operator is a tuple (dest,src,power). The operator list is in LEFT TO
    RIGHT order. Thus [(d1,s1,1),(d2,s2,1)] means a_d1^dag a_s1 a_d2^dag a_s2.
    Values with zero matrix element are zero. For dest==src, power 1 or 2,
    returns the correct falling factorial of n rather than a transition.
    """
    cfg = model.cfg
    n = np.asarray(configurations, dtype=np.int32)
    if n.ndim != 2 or n.shape[1] != cfg.sites:
        raise ValueError('Configurations must have shape (batch, sites)')
    proposed = n.copy()
    factor = np.ones(len(n), dtype=np.float64)
    valid = np.ones(len(n), dtype=bool)
    for dest, src, power in monomials:
        dest, src, power = int(dest), int(src), int(power)
        if not (0 <= dest < cfg.sites and 0 <= src < cfg.sites and power in (1,2)):
            raise ValueError('Invalid site index or operator power (must be 1 or 2)')
        if src == dest:
            coeff = np.ones(len(n), np.float64)
            for j in range(power):
                coeff *= np.maximum(proposed[:, src]-j, 0)
            factor *= coeff
        else:
            nd = proposed[:, dest]
            ns = proposed[:, src]
            ok = (nd >= power) & (ns + power <= cfg.nmax)
            valid &= ok
            coeff_sq = np.ones(len(n), dtype=np.float64)
            for j in range(power):
                coeff_sq *= np.maximum(nd-j, 0) * np.maximum(ns+j+1, 0)
            factor *= np.sqrt(coeff_sq)
            proposed[:, dest] -= np.where(ok, power, 0)
            proposed[:, src] += np.where(ok, power, 0)
    valid &= factor != 0
    out = np.zeros(len(n), np.complex128)
    if np.any(valid):
        base = (_log_numpy(ansatz, params, n, c, batch_size=batch_size, log_fn=log_fn)
                if base_logs is None else base_logs)
        shifted = _log_numpy(ansatz, params, proposed[valid], c, batch_size=batch_size, log_fn=log_fn)
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            out[valid] = factor[valid] * np.exp(shifted - base[valid])
    return out


def operator_expectations(model, ansatz, params, samples, operators, *,
                          coefficients=None, head=0, batch_size=512):
    """Return complex <prod of boson monomials> for each operator sequence.

    operators: iterable of sequences [(dest,src,power), ...] with left-to-right
    operator order; for example [[(i,j,1)]] computes <a_i^dag a_j>.
    """
    x = _samples(samples, model)
    c = _coefficients(ansatz, coefficients, head)
    log_fn = jax.jit(lambda n: log_state_amplitude(ansatz, params, n, c))
    base = _log_numpy(ansatz, params, x, c, batch_size=batch_size, log_fn=log_fn)
    values, sem = [], []
    for seq in operators:
        loc = _local_monomials(model, ansatz, params, x, seq, c,
                               batch_size=batch_size, base_logs=base, log_fn=log_fn)
        values.append(np.mean(loc))
        sem.append(_chain_sem(loc, np.shape(samples)))
    return np.asarray(values), np.asarray(sem)


def one_body_correlations(model, ansatz, params, samples, pairs, **kwargs):
    """<a_i^dag a_j> for (i,j) site pairs. Returns complex means and real SEMs."""
    return operator_expectations(model, ansatz, params, samples,
                                 [[(i,j,1)] for i,j in pairs], **kwargs)


def pair_correlations(model, ansatz, params, samples, pairs, **kwargs):
    """<(a_i^dag)^2 a_j^2> for (i,j); onsite i=j is <n_i(n_i-1)>.

    A capped nmax=2 system has nonzero pair motion between sites, even though
    three-body hard-core forbids triple occupancy.
    """
    if model.cfg.nmax < 2:
        raise ValueError('Pair operator vanishes identically when nmax=1')
    return operator_expectations(model, ansatz, params, samples,
                                 [[(i,j,2)] for i,j in pairs], **kwargs)


def full_one_body_density_matrix(model, ansatz, params, samples, **kwargs):
    """rho[i,j]=<a_i^dag a_j>. O(M^2) neural matrix elements; EXPENSIVE."""
    M = model.cfg.sites
    pairs = [(i,j) for i in range(M) for j in range(M)]
    rho, sem = one_body_correlations(model, ansatz, params, samples, pairs, **kwargs)
    rho = rho.reshape(M,M)
    return {'rho': (rho+rho.conj().T)/2, 'sem': sem.reshape(M,M),
            'natural_occupations': np.linalg.eigvalsh((rho+rho.conj().T)/2)[::-1],
            'trace': float(np.trace(rho).real)}


def longitudinal_pairs(model, separations, *, transverse_offsets=(0,), periodic=None):
    """(dest,src,dx,dy) pairs; respects each physical boundary by default.

    periodic=None uses model.cfg.boundary_x/boundary_y. A bool overrides BOTH
    directions for backward compatibility with older standalone callers.
    """
    cfg=model.cfg
    px=(getattr(cfg,'boundary_x','periodic')=='periodic') if periodic is None else bool(periodic)
    py=(getattr(cfg,'boundary_y','periodic')=='periodic') if periodic is None else bool(periodic)
    result=[]
    for dx in separations:
        for dy in transverse_offsets:
            dx,dy=int(dx),int(dy)
            for x in range(cfg.lx):
                for y in range(cfg.ly):
                    if (not px and not 0<=x+dx<cfg.lx) or (not py and not 0<=y+dy<cfg.ly):
                        continue
                    dest=((x+dx)%cfg.lx)*cfg.ly+(y+dy)%cfg.ly
                    result.append((dest,x*cfg.ly+y,dx,dy))
    return result


def longitudinal_correlations(model, ansatz, params, samples, *,
                              separations=None, transverse_offsets=(0,),
                              power=1, **kwargs):
    """Average <(a_{x+dx,y+dy}^dag)^p a_{x,y}^p> over origins.

    Periodicity follows the supplied model. Returns per-distance complex mean.
    A single-particle correlator can be compared to pair correlations to look
    for paired regimes. Symmetry breaking must not be inferred from a few sites.
    """
    if separations is None:
        separations = tuple(range(1, model.cfg.lx//2+1))
    entries = longitudinal_pairs(model, separations, transverse_offsets=transverse_offsets)
    pairs = [(a,b) for a,b,dx,dy in entries]
    if not pairs:
        raise ValueError('No pairs supplied')
    if power == 1:
        vals, errs = one_body_correlations(model, ansatz, params, samples, pairs, **kwargs)
    elif power == 2:
        vals, errs = pair_correlations(model, ansatz, params, samples, pairs, **kwargs)
    else:
        raise ValueError('power must be 1 or 2')
    out = {}
    for label in sorted(set((dx,dy) for _,_,dx,dy in entries)):
        mask = np.array([(dx,dy)==label for _,_,dx,dy in entries])
        out[label] = {'value': np.mean(vals[mask]),
                      'site_pairs': int(mask.sum()),
                      'spatial_spread': np.std(vals[mask])}
    return out


# ---------------------------------------------------------------------------
# Physical bond currents and vortex textures
# ---------------------------------------------------------------------------

def forward_bonds(model):
    """All +x/+y edge slots. Missing open-boundary slots have zero hopping.

    Returns 2*sites indices to preserve the geometry of current_x/current_y.
    Use model.active_edges[forward_bonds(model)] to select physical bonds.
    """
    cfg=model.cfg
    M=cfg.sites
    if model.n_edges!=4*M:
        raise ValueError('Expected 4 directed edge slots per site')
    src,dst=[np.asarray(v) for v in (model.src,model.dst)]
    for x in range(cfg.lx):
        for y in range(cfg.ly):
            site=x*cfg.ly+y
            bx=getattr(cfg,'boundary_x','periodic')
            by=getattr(cfg,'boundary_y','periodic')
            dx=((x+1)%cfg.lx)*cfg.ly+y if x+1<cfg.lx or bx=='periodic' else site
            dy=x*cfg.ly+(y+1)%cfg.ly if y+1<cfg.ly or by=='periodic' else site
            if (src[2*site]!=site or src[2*site+1]!=site or
                dst[2*site]!=dx or dst[2*site+1]!=dy):
                raise ValueError('Unexpected +x/+y forward edge ordering')
    return np.arange(2*M,dtype=np.int32)


def bond_currents(model, ansatz, params, samples, *, coefficients=None,
                  head=0, batch_size=512):
    """True expectation of j_{src->dst}, in original hopping convention.

    Also gives bond kinetic expectation 2*Re(hop*<a_dst^dag a_src>).
    These are gauge invariant under simultaneous transformations of hopping
    amplitudes and wavefunctions.
    """
    edges = forward_bonds(model)
    src, dst, hopping = [np.asarray(a)[edges] for a in (model.src,model.dst,model.hop)]
    rho, rho_sem = one_body_correlations(
        model, ansatz, params, samples, list(zip(dst,src)),
        coefficients=coefficients, head=head, batch_size=batch_size)
    expectation = hopping * rho
    j = 2*np.imag(expectation)
    kinetic = 2*np.real(expectation)
    xj = j[0::2].reshape(model.cfg.lx,model.cfg.ly)
    yj = j[1::2].reshape(model.cfg.lx,model.cfg.ly)
    # Circulation around PHYSICAL plaquettes, without rolling past open edges.
    cfg=model.cfg
    nx=cfg.lx if getattr(cfg,'boundary_x','periodic')=='periodic' else cfg.lx-1
    ny=cfg.ly if getattr(cfg,'boundary_y','periodic')=='periodic' else cfg.ly-1
    xs=np.arange(nx)
    ys=np.arange(ny)
    x_right=(xs+1)%cfg.lx
    y_up=(ys+1)%cfg.ly
    vortex=(xj[np.ix_(xs,ys)]+yj[np.ix_(x_right,ys)]
            -xj[np.ix_(xs,y_up)]-yj[np.ix_(xs,ys)])
    ft=np.fft.fft(vortex-vortex.mean(axis=0,keepdims=True),axis=0)
    chiral=(float(.5*(xj[:,0].mean()-xj[:,-1].mean()))
            if getattr(cfg,'boundary_y','periodic')=='open' else float('nan'))
    return {'edge_indices':edges,'src':src,'dst':dst,
            'physical_forward_mask':np.asarray(model.active_edges)[edges],
            'hopping':hopping,'one_body_on_edges':rho,
            'one_body_sem_on_edges':rho_sem,
            'current_x':xj,'current_y':yj,'current_edges':j,
            'kinetic_energy_edges':kinetic,
            'kinetic_energy_total':float(kinetic.sum()),
            'chiral_boundary_current':chiral,
            'average_current_per_leg':xj.mean(axis=0),
            'plaquette_circulation':vortex,
            'plaquette_shape':(nx,ny),
            'circulation_fourier_power_x':(np.abs(ft)**2/nx),
            'circulation_qx':2*np.pi*np.fft.fftfreq(nx),
            'note':('Circulation Fourier power is a classical MEAN-CURRENT texture, '
                    'not the quantum connected current-current structure factor. '
                    'For open x, its Fourier transform is descriptive, not crystal momentum. '
                    'The boundary-current diagnostic exists only for open y.')}


def current_current_correlations(model, ansatz, params, samples, edge_pairs, *,
                                 coefficients=None, head=0, batch_size=512):
    """Ordered <J_e J_f> and connected <J_e J_f>-<J_e><J_f>.

    Uses the operator product (four two-hop terms). DOES NOT multiply local
    estimators, which would be incorrect for noncommuting operators. For e!=f
    the ordered product can be complex. Use (C_ef+C_fe*)/2 for a symmetrized
    Hermitian covariance. This can be very expensive for many bond pairs.
    """
    edges = set(map(int, forward_bonds(model)))
    pairs = [(int(e),int(f)) for e,f in edge_pairs]
    if any(e not in edges or f not in edges for e,f in pairs):
        raise ValueError('Choose indices of forward_bonds(model) for current operators')
    src, dst, hop = [np.asarray(a) for a in (model.src,model.dst,model.hop)]
    ordered_terms = lambda e: [(-1j*hop[e],(int(dst[e]),int(src[e]),1)),
                               (1j*np.conj(hop[e]),(int(src[e]),int(dst[e]),1))]
    single_edges = sorted({e for p in pairs for e in p})
    singles, _ = operator_expectations(model,ansatz,params,samples,
        [[op] for e in single_edges for _,op in ordered_terms(e)],
        coefficients=coefficients,head=head,batch_size=batch_size)
    means = {e: sum(factor*value for (factor,_),value in zip(ordered_terms(e),
                    singles[2*i:2*i+2])) for i,e in enumerate(single_edges)}
    operators, factors = [], []
    for e,f in pairs:
        combinations = [(a,b) for a in ordered_terms(e) for b in ordered_terms(f)]
        for (coef1,op1),(coef2,op2) in combinations:
            operators.append([op1,op2])
            factors.append(coef1*coef2)
    vals,_ = operator_expectations(model,ansatz,params,samples,operators,
                                  coefficients=coefficients,head=head,batch_size=batch_size)
    ordered = np.sum((vals*np.asarray(factors)).reshape((-1,4)),axis=-1) if pairs else np.empty(0,complex)
    conn = np.asarray([v-means[e]*means[f] for v,(e,f) in zip(ordered,pairs)])
    return {'edge_pairs':np.asarray(pairs,dtype=int).reshape(-1,2),
            'ordered':ordered, 'connected':conn, 'current_means':means}


# ---------------------------------------------------------------------------
# NES excited-state / transition observables using q(n) = sum_h |psi_h(n)|^2
# ---------------------------------------------------------------------------

def sample_mixture_state_space(model, ansatz, params, key, *,
                               chains=128, samples=64, sweeps=24, warmup=100):
    """Samples the MULTI-HEAD mixture q(n), not the determinant NES measure.

    Appropriate for overlap, projected operator matrices and transition matrix
    elements. Do NOT use these samples as if they were pure-head |psi_h|^2.
    """
    from .sampler import make_mixture_sampler
    chains,samples,sweeps,warmup=map(int,(chains,samples,sweeps,warmup))
    if chains<2 or samples<1 or sweeps<1 or warmup<0:
        raise ValueError('Invalid mixture sampling dimensions')
    key,states=initial_samples(key,chains,1,model)
    transition=make_mixture_sampler(model,ansatz,sweeps)
    @jax.jit
    def run(k,x):
        def step(carry,unused):
            k,x=carry
            k,x,rate=transition(k,x,params)
            return (k,x),(x[:,0,:],rate)
        (k,x),_=jax.lax.scan(step,(k,x),None,length=warmup)
        (k,x),(saved,rates)=jax.lax.scan(step,(k,x),None,length=samples)
        return k,saved,jnp.mean(rates)
    key,draws,rate=run(key,states)
    return key,np.asarray(jax.device_get(draws),dtype=np.int32),{
        'acceptance':float(rate),'chains':chains,'samples_per_chain':samples,
        'proposals_between_samples':sweeps,'sampler':'multi_head_mixture'}


def transition_observable_matrices(model, ansatz, params, samples, *,
                                   edge_indices=None, batch_size=512,
                                   ritz_vectors=None):
    """Measure S, <psi_i|n_site|psi_j>, <psi_i|J_edge|psi_j>, kinetic matrices.

    Samples MUST come from sample_mixture_state_space (distribution q proportional
    to sum |psi_h|^2). All returned matrices are normalized by sum_n q(n), so
    S has trace approximately 1. Ritz vectors from ritz_coefficients(S,H) can
    optionally be projected into these matrices. The projected matrices are
    normalized by diagonal Ritz norms measured on THESE samples.

    When degenerate states are present, individual eigenvectors need not be
    invariant; use subspace projectors or symmetry/flux tracking for physics.
    """
    n=_samples(samples,model)
    k=int(ansatz.cfg.k)
    M=model.cfg.sites
    if edge_indices is None:
        edges=forward_bonds(model)
    else:
        edges=np.asarray(edge_indices,dtype=np.int32)
        if edges.ndim!=1 or np.any(edges<0) or np.any(edges>=model.n_edges):
            raise ValueError('edge_indices out of range')
    fun=jax.jit(lambda x: ansatz.log_psi(params,x))
    def logheads(x):
        result=[]
        for start in range(0,len(x),batch_size):
            chunk=jnp.asarray(x[start:start+batch_size])
            result.append(np.asarray(fun(chunk),np.complex128))
        return np.concatenate(result) if result else np.empty((0,k),complex)
    base=logheads(n)
    maxreal=np.max(base.real,axis=1)
    z=np.exp(base-maxreal[:,None])
    q=np.sum(np.abs(z)**2,axis=1)
    if not np.all(q>0) or not np.all(np.isfinite(q)):
        raise ValueError('Mixture samples include zero/nonfinite q; inspect ansatz')
    weight=z/np.sqrt(q[:,None])
    S=weight.conj().T@weight/len(n)
    densities=np.einsum('bi,bj,bs->sij',weight.conj(),weight,n,optimize=True)/len(n)
    currents=np.empty((len(edges),k,k),np.complex128)
    kinetics=np.empty_like(currents)
    src=np.asarray(model.src);dst=np.asarray(model.dst);hop=np.asarray(model.hop)
    for row,e in enumerate(edges):
        dest,source=int(dst[e]),int(src[e])
        valid=(n[:,dest]>0)&(n[:,source]<model.cfg.nmax)
        R=np.zeros((k,k),np.complex128)
        if np.any(valid):
            prior=n[valid].copy()
            prior[:,dest]-=1
            prior[:,source]+=1
            shifted=logheads(prior)
            ket=np.exp(shifted-maxreal[valid,None])/np.sqrt(q[valid,None])
            factor=np.sqrt(n[valid,dest].astype(float)*(n[valid,source]+1.))
            R=weight[valid].conj().T@(factor[:,None]*ket)/len(n)
        # R := <a_dest^dag a_source>, R^dag is the reverse operator.
        currents[row]=-1j*hop[e]*R+1j*np.conj(hop[e])*R.conj().T
        kinetics[row]=hop[e]*R+np.conj(hop[e])*R.conj().T
    result={'S':(S+S.conj().T)/2,'density_matrices':densities,
            'current_matrices':currents,'kinetic_matrices':kinetics,
            'edge_indices':edges,'sites':M,'n_samples':len(n),
            'note':('S and projected matrices are mixture-normalized estimates. '
                    'Excited-state transition elements require correctly mixed '
                    'Ritz eigenvectors; not all K raw heads are eigenstates.')}
    if ritz_vectors is not None:
        C=np.asarray(ritz_vectors,dtype=np.complex128)
        if C.ndim!=2 or C.shape[0]!=k:
            raise ValueError('ritz_vectors must be (neural_heads, retained_states)')
        normmat=C.conj().T@S@C
        norms=np.real(np.diag(normmat))
        if np.any(norms<=0):
            raise ValueError('One or more Ritz combinations have zero measured norm')
        D=C/np.sqrt(norms)[None,:]
        result['ritz']={'S':D.conj().T@S@D,
            'densities':np.einsum('ia,sij,jb->sab',D.conj(),densities,D,optimize=True),
            'currents':np.einsum('ia,sij,jb->sab',D.conj(),currents,D,optimize=True),
            'kinetics':np.einsum('ia,sij,jb->sab',D.conj(),kinetics,D,optimize=True),
            'normalizations':norms}
    return result


def gap_scaling(lengths, gaps, *, standard_errors=None):
    """Fit gap(L)=Delta_infinity + a/L, optionally weighted.

    A zero intercept is compatible with a gapless sector but not a proof of CFT
    or Majorana modes: inspect velocity, momenta, edge localization and errors.
    """
    L=np.asarray(lengths,dtype=float).reshape(-1)
    G=np.asarray(gaps,dtype=float).reshape(-1)
    if L.shape!=G.shape or len(G)<3 or np.any(L<=0):
        raise ValueError('Need >=3 aligned positive lengths and gaps')
    D=np.column_stack([np.ones(len(L)),1/L])
    if standard_errors is None:
        w=np.ones(len(L))
    else:
        s=np.asarray(standard_errors,dtype=float).reshape(-1)
        if s.shape!=G.shape or np.any(s<=0) or not np.all(np.isfinite(s)):
            raise ValueError('Need positive finite gap uncertainties')
        w=1/s
    X=D*w[:,None]
    p,_,rank,_=np.linalg.lstsq(X,G*w,rcond=None)
    if rank!=2:
        raise ValueError('Cannot fit gap: insufficient variation in lengths')
    residual=G-D@p
    covariance=np.linalg.inv(X.T@X)
    if standard_errors is None and len(G)>2:
        covariance*=np.sum(residual**2)/(len(G)-2)
    return {'gap_infinite_length':float(p[0]),'slope_inv_length':float(p[1]),
            'gap_infinite_length_sem':float(np.sqrt(max(covariance[0,0],0))),
            'fit':D@p,'residuals':residual,
            'warning':'A simple 1/L fit omits nonuniversal and finite-width corrections.'}


# ---------------------------------------------------------------------------
# Spatial entanglement: replica SWAP in the strict fixed-N space
# ---------------------------------------------------------------------------

def spatial_renyi2(model, ansatz, params, samples, region_sites, *,
                   coefficients=None, head=0, batch_size=512):
    """S2(A)=-log Tr(rho_A^2) from two independent |phi|^2 replicas.

    samples MUST be (time, chains, sites), with >=2 DISTINCT chains. Pairs
    chains (0,1),(2,3), etc at the same time; no same-chain pairing. In the
    fixed-N ensemble a swapped configuration is invalid unless both replica
    configurations have the same number of bosons in A; such swaps contribute
    EXACTLY ZERO (not an unconstrained/variable-N wavefunction value).

    Returns swap expectation, imaginary part (MC diagnostic), chain-pair SEM,
    fraction of particle-number-matched swaps and S2. This naive estimator can
    have severe variance at larger entanglement; use a ratio trick / sector-
    resolved importance sampling if the swap expectation becomes tiny.
    """
    samples = np.asarray(samples,dtype=np.int32)
    if samples.ndim != 3 or samples.shape[1] < 2:
        raise ValueError('SWAP requires (draws, independent_chains>=2, sites)')
    _samples(samples,model)
    A = np.unique(np.asarray(region_sites,dtype=int))
    if A.ndim != 1 or len(A)==0 or len(A)==model.cfg.sites or np.any(A<0) or np.any(A>=model.cfg.sites):
        raise ValueError('Region must be a nonempty proper subset of site indices')
    n_pairs = samples.shape[1]//2
    left = samples[:,:2*n_pairs:2,:].reshape(-1,model.cfg.sites)
    right = samples[:,1:2*n_pairs:2,:].reshape(-1,model.cfg.sites)
    matched = left[:,A].sum(axis=-1) == right[:,A].sum(axis=-1)
    v = np.zeros(len(left),np.complex128)
    c = _coefficients(ansatz, coefficients, head)
    if np.any(matched):
        log_fn = jax.jit(lambda n: log_state_amplitude(ansatz, params, n, c))
        L,R = left[matched],right[matched]
        lnew,rnew = L.copy(),R.copy()
        lnew[:,A],rnew[:,A] = R[:,A],L[:,A]
        base = _log_numpy(ansatz,params,L,c,batch_size=batch_size,log_fn=log_fn)+_log_numpy(ansatz,params,R,c,batch_size=batch_size,log_fn=log_fn)
        exchanged = (_log_numpy(ansatz,params,lnew,c,batch_size=batch_size,log_fn=log_fn)
                     +_log_numpy(ansatz,params,rnew,c,batch_size=batch_size,log_fn=log_fn))
        with np.errstate(over='ignore', invalid='ignore'):
            v[matched] = np.exp(exchanged-base)
    # Distinct chain-pair means. Consecutive time samples remain correlated.
    pair_means = v.reshape(samples.shape[0],n_pairs).mean(axis=0)
    avg = np.mean(pair_means)
    sem = (np.std(pair_means.real,ddof=1)/np.sqrt(n_pairs) if n_pairs>=2 else np.nan)
    s2 = float(-np.log(avg.real)) if avg.real>0 and np.isfinite(avg.real) else np.nan
    s2_sem = float(sem/avg.real) if avg.real>0 and np.isfinite(sem) else np.nan
    return {'S2':s2,'S2_sem_delta_method':s2_sem,
            'swap_real':float(avg.real),'swap_imag':float(avg.imag),
            'swap_real_sem':float(sem),'matched_particle_sector_fraction':float(matched.mean()),
            'replica_pairs':n_pairs,'samples_per_pair':int(samples.shape[0]),
            'region_sites':A,'reliable_sign_check':bool(avg.real>0 and abs(avg.imag)<max(3*sem if np.isfinite(sem) else 0,0.05*avg.real)),
            'warning': ('Error bar uses independent chain pairs only; autocorrelation '
                        'within chains, finite-NQS bias and rare-swap variance remain.')}


def renyi2_cut_profile(model, ansatz, params, samples, *, cuts=None,
                       coefficients=None, head=0, batch_size=512):
    """S2 versus x cut: A={x<ell, all y}.

    For open x the region meets a physical boundary (one entanglement cut);
    for periodic x it has two entanglement cuts. Use the matching CFT formula.
    """
    if cuts is None:
        cuts = range(1,model.cfg.lx)
    out = {}
    for ell in cuts:
        ell=int(ell)
        if not 0<ell<model.cfg.lx:
            raise ValueError('x cut must be strictly between 0 and lx')
        out[ell] = spatial_renyi2(model,ansatz,params,samples,
            np.arange(ell*model.cfg.ly),coefficients=coefficients,head=head,
            batch_size=batch_size)
    return out


def fit_central_charge(lengths, cuts, entropies, *, order=2, boundary='periodic',
                       standard_errors=None):
    """Fit CFT S_n(ell,L)= [c/6(1+1/n)]log(sin(pi ell/L))+offset_L (PBC),
    or coefficient c/12(1+1/n) for open x boundaries.

    A separate offset is FIT for each length (universal collapse concerns the
    cut-dependent curve, not absolute offsets). This is meaningful only if a
    critical 1+1D CFT describes the system and boundary matches your model.
    """
    L=np.asarray(lengths,dtype=float).reshape(-1)
    cuts=np.asarray(cuts,dtype=float).reshape(-1)
    S=np.asarray(entropies,dtype=float).reshape(-1)
    if L.shape!=cuts.shape or L.shape!=S.shape or len(S)<4 or np.any(cuts<=0) or np.any(cuts>=L):
        raise ValueError('Require aligned lengths, cuts, entropies with 0<cut<length and >=4 rows')
    if boundary not in ('open','periodic') or order<=0:
        raise ValueError("boundary must be 'open' or 'periodic', Renyi order positive")
    coefficient=(1+1/order)/(12 if boundary=='open' else 6)
    unique, group=np.unique(L,return_inverse=True)
    x=coefficient*np.log(np.sin(np.pi*cuts/L))
    D=np.column_stack([x,np.eye(len(unique))[group]])
    if standard_errors is None:
        w=np.ones(len(S))
    else:
        e=np.asarray(standard_errors,dtype=float).reshape(-1)
        if e.shape!=S.shape or np.any(~np.isfinite(e)) or np.any(e<=0):
            raise ValueError('standard_errors must be positive finite numbers')
        w=1/e
    W=D*w[:,None]
    sol,resid,rank,_=np.linalg.lstsq(W,S*w,rcond=None)
    if rank<D.shape[1]:
        raise ValueError('Not enough distinct cuts to resolve common c and all offsets')
    residuals=S-D@sol
    dof=len(S)-D.shape[1]
    covariance=np.linalg.pinv(W.T@W)
    if standard_errors is None and dof>0:
        covariance*=np.sum(residuals**2)/dof
    return {'c':float(sol[0]),'c_sem_linear_fit':float(np.sqrt(max(covariance[0,0],0))),
            'lengths':unique,'offsets':sol[1:], 'fitted_entropy':D@sol,
            'residuals':residuals,'dof':dof,'boundary':boundary,
            'renyi_order':order,
            'note':'Fit error omits finite-size corrections, extrapolation and NQS systematic error.'}


# ---------------------------------------------------------------------------
# Exact spatial RDM, spatial entanglement spectrum and exact S1/S2 benchmark
# ---------------------------------------------------------------------------

def spatial_entanglement_spectrum(model, ansatz, params, region_sites, *,
                                  coefficients=None, head=0,
                                  max_full_basis=100_000,
                                  max_block_entries=4_000_000,
                                  batch_size=1024):
    """Exact spatial bipartition spectrum on a SMALL fixed-N Fock basis.

    Unlike the particle entanglement spectrum, the A/B tensor product is the
    spatial site partition; amplitudes are simply C[a,b]=psi(a+b), without
    binomial factors. rho_A is block diagonal in the number N_A of A bosons.
    Returns exact S1, exact S2 and charge-resolved entanglement energies.
    This validates the MC SWAP and is NOT suitable for large ladder systems.
    """
    sites=int(model.cfg.sites)
    A=np.unique(np.asarray(region_sites,dtype=int))
    if A.ndim!=1 or not 0<len(A)<sites or np.any(A<0) or np.any(A>=sites):
        raise ValueError('Need nonempty proper subset of sites')
    B=np.setdiff1d(np.arange(sites),A)
    basis=model.enumerate_basis(limit=int(max_full_basis))
    c=_coefficients(ansatz,coefficients,head)
    logamp=_log_numpy(ansatz,params,basis,c,batch_size=batch_size)
    amp=np.exp(logamp-np.max(logamp.real))
    amp/=np.linalg.norm(amp)
    sectors={}
    for n,psi in zip(basis,amp):
        na=tuple(map(int,n[A])); nb=tuple(map(int,n[B])); q=sum(na)
        if q not in sectors:
            sectors[q]={'a':{},'b':{},'entries':[]}
        block=sectors[q]
        if na not in block['a']:
            block['a'][na]=len(block['a'])
        if nb not in block['b']:
            block['b'][nb]=len(block['b'])
        block['entries'].append((block['a'][na],block['b'][nb],psi))
    nelements=sum(len(blk['a'])*len(blk['b']) for blk in sectors.values())
    if nelements>max_block_entries:
        raise ValueError(f'Spatial RDM amplitude blocks require {nelements:,} entries; limit is {max_block_entries:,}')
    blocks={}
    full=[]
    for charge,blk in sorted(sectors.items()):
        C=np.zeros((len(blk['a']),len(blk['b'])),np.complex128)
        for i,j,z in blk['entries']:
            C[i,j]=z
        sv=np.linalg.svd(C,compute_uv=False)
        vals=np.maximum(sv.real**2,0)
        vals=vals[vals>max(1e-14,1e-12*vals[0])] if len(vals) else vals
        blocks[charge]={'number_A':charge,'eigenvalues':vals,
                        'entanglement_energies':-np.log(vals),
                        'trace':float(vals.sum()),
                        'shape':C.shape}
        full.extend(vals)
    eig=np.sort(np.asarray(full,dtype=float))[::-1]
    trace=float(eig.sum())
    S1=float(-np.sum(eig*np.log(eig)))
    S2=float(-np.log(np.sum(eig**2)))
    return {'S1':S1,'S2':S2,'trace':trace,
            'eigenvalues':eig,'entanglement_energies':-np.log(eig),
            'number_sectors':blocks,'region_sites':A,
            'complement_sites':B,'full_basis_size':len(basis),
            'note':'Exact for the selected NQS state and supplied capped Fock space, NOT ED of the true Hamiltonian.'}


# ---------------------------------------------------------------------------
# EXACT particle partition entanglement (small Fock spaces only)
# ---------------------------------------------------------------------------

def _capped_basis(sites, bosons, cap):
    """Enumerate fixed-number occupations with a small prescribed particle count."""
    out=[]
    def rec(site, remain, prefix):
        if site==sites:
            if remain==0:
                out.append(tuple(prefix))
            return
        for n in range(min(cap,remain)+1):
            prefix.append(n)
            rec(site+1,remain-n,prefix)
            prefix.pop()
    rec(0,bosons,[])
    return np.asarray(out,dtype=np.int16)


def particle_entanglement_spectrum(model, ansatz, params, *, n_A=1,
                                   coefficients=None, head=0,
                                   max_full_basis=500_000,
                                   max_matrix_entries=4_000_000,
                                   batch_size=1024):
    """EXACT particle RDM for a single normalized fixed-N pure bosonic state.

    In Fock basis |n>, the particle bipartition amplitude is
      C[a,b] = psi(a+b) * sqrt(prod_i binom(a_i+b_i,a_i)/binom(N,N_A)).
    The particle RDM is C C^dagger. Eigenvalues are normalized, and particle
    entanglement energies are xi=-log(lambda). NOT a spatial entanglement RDM.

    This requires enumerating the complete capped N-particle Hilbert space;
    computationally impossible at large N. For the paper's four-boson systems,
    n_A=1 or 2 can be feasible with a suitable accelerator.
    """
    cfg=model.cfg
    N=int(cfg.particles)
    if not (1<=n_A<N):
        raise ValueError('Need 1 <= n_A < N')
    # Complementary partitions have identical nonzero spectra.
    n_effective=min(int(n_A),N-int(n_A))
    n_B=N-n_effective
    basis=model.enumerate_basis(limit=int(max_full_basis))
    A=_capped_basis(cfg.sites,n_effective,cfg.nmax)
    B=_capped_basis(cfg.sites,n_B,cfg.nmax)
    nentries=int(len(A))*int(len(B))
    if nentries>max_matrix_entries:
        raise ValueError(f'Particle matrix has {nentries:,} entries > max_matrix_entries={max_matrix_entries:,}')
    if len(A)==0 or len(B)==0:
        raise ValueError('No valid particle partitions')
    c=_coefficients(ansatz,coefficients,head)
    logs=_log_numpy(ansatz,params,basis,c,batch_size=batch_size)
    # Proper normalization in orthonormal bosonic occupation-number basis.
    shift=np.max(logs.real)
    amps=np.exp(logs-shift)
    amps=amps/np.linalg.norm(amps)
    a_lookup={row.tobytes():i for i,row in enumerate(A)}
    b_lookup={row.tobytes():i for i,row in enumerate(B)}
    C=np.zeros((len(A),len(B)),dtype=np.complex128)
    normalizer=comb(N,n_effective)
    for n,psi in zip(basis,amps):
        occupied=np.flatnonzero(n)
        parts=np.zeros(len(occupied),dtype=np.int16)
        def assign(pos,remaining,weight):
            if pos==len(occupied):
                if remaining==0:
                    aa=np.zeros(cfg.sites,dtype=np.int16)
                    aa[occupied]=parts
                    bb=n.astype(np.int16)-aa
                    i=a_lookup[aa.tobytes()]
                    j=b_lookup[bb.tobytes()]
                    C[i,j]=psi*np.sqrt(weight/normalizer)
                return
            site=occupied[pos]
            for m in range(min(int(n[site]),remaining)+1):
                parts[pos]=m
                assign(pos+1,remaining-m,weight*comb(int(n[site]),m))
        assign(0,n_effective,1)
    # Singular values of C squared = eigenvalues of particle RDM.
    eig=np.linalg.svd(C,compute_uv=False)**2
    eig=np.sort(eig.real)[::-1]
    trace=float(np.sum(eig))
    eig=eig[eig>max(1e-14,1e-12*eig[0])]
    xi=-np.log(eig)
    return {'n_A_requested':int(n_A), 'n_A_effective':n_effective,
            'n_B_effective':n_B,'basis_size':len(basis),
            'particle_partition_dimensions':(len(A),len(B)),
            'eigenvalues':eig,'entanglement_energies':xi,
            'trace_before_roundoff_cut':trace,
            'particle_entropy_von_neumann':float(-np.sum(eig*np.log(eig))),
            'note':'Eigenvalue counts/gaps are diagnostics, not by themselves proof of Pfaffian order.'}


# ---------------------------------------------------------------------------
# Twist-grid topology: exact-basis or consistently sampled state vectors
# ---------------------------------------------------------------------------

def chern_number_from_twist_states(states, *, singular_tol=1e-12):
    """Fukui-Hatsugai-Suzuki lattice Chern number over a twist torus.

    states shape (Ntheta_x,Ntheta_y,hilbert_dim) for one normalized state, or
    (Ntheta_x,Ntheta_y,hilbert_dim,r) for a rank-r manifold. Basis ordering MUST
    be identical for every twist. Grid must sample the full periodic [0,2pi)^2
    (no duplicated endpoint). Uses unitary determinant links from polar parts
    of overlap matrices for non-Abelian r>1; raises for nearly singular links.

    Degenerate ground-state manifolds require r>=degeneracy: a single tracked
    eigenstate Chern number is not reliable through an unavoidable crossing.
    This function does NOT compute twist states or retrain the NQS.
    """
    V=np.asarray(states,dtype=np.complex128)
    if V.ndim==3:
        V=V[...,None]
    if V.ndim!=4 or min(V.shape[:2])<3 or V.shape[-2]<V.shape[-1]:
        raise ValueError('states must be (nx>=3,ny>=3,dim,rank<=dim)')
    nx,ny,d,r=V.shape
    Q=np.empty_like(V)
    for i in range(nx):
        for j in range(ny):
            Q[i,j],_ = np.linalg.qr(V[i,j])
    link_x=np.empty((nx,ny),complex)
    link_y=np.empty((nx,ny),complex)
    for i in range(nx):
        for j in range(ny):
            for direction,out in ((0,link_x),(1,link_y)):
                next_i=(i+1)%nx if direction==0 else i
                next_j=(j+1)%ny if direction==1 else j
                overlap=Q[i,j].conj().T@Q[next_i,next_j]
                u,s,vh=np.linalg.svd(overlap)
                if min(s)<singular_tol:
                    raise ValueError(f'Nearly singular twist overlap at {(i,j,direction)}: {min(s)}')
                out[i,j]=np.linalg.det(u@vh)
    phase=np.angle(link_x*np.roll(link_y,-1,axis=0)
                   / (np.roll(link_x,-1,axis=1)*link_y))
    chern=float(phase.sum()/(2*pi))
    return {'chern_number':chern,'rounded_integer':int(round(chern)),
            'chern_per_manifold_state':float(chern/r),
            'curvature_plaquettes':phase,'link_x':link_x,'link_y':link_y,
            'rank':r,'grid_shape':(nx,ny),
            'note':'Only valid for well-resolved isolated manifold on full twist torus; requires common Fock basis.'}


# ---------------------------------------------------------------------------
# One-call convenience: read-only observables of ONE selected pure state
# ---------------------------------------------------------------------------

def measure_observables(model, ansatz, params, key, *, coefficients=None, head=0,
                        chains=128, samples=64, sweeps=24, warmup=100,
                        compute_bond_currents=True, compute_structure_factor=True,
                        compute_longitudinal=True, compute_renyi=False,
                        renyi_cuts=None, compute_full_obdm=False,
                        current_edge_pairs=None, batch_size=512):
    """Measure the commonly needed Meissner/vortex/paired-state diagnostics.

    All expectation values use independent pure-state Metropolis sampling;
    NEVER mistake determinant-weighted NES bundles or the multi-head mixture
    distribution for |psi_state|^2. Expensive optional operations are opt-in.

    Returns (new_key, report), with NumPy arrays / complex numbers in report.
    `report` is appropriate for np.savez or a custom serializer, not JSON as-is.
    Particle entanglement spectrum and twist Chern are separate functions:
    both require extra full-basis or multi-twist state data.
    """
    key, draws, stats=sample_state(model,ansatz,params,key,coefficients=coefficients,
        head=head,chains=chains,samples=samples,sweeps=sweeps,warmup=warmup)
    report={'sampling':stats,'density':density_observables(model,draws)}
    if compute_structure_factor:
        report['density_structure_factor']=density_structure_factor(model,draws)
    if compute_bond_currents:
        report['currents']=bond_currents(model,ansatz,params,draws,
            coefficients=coefficients,head=head,batch_size=batch_size)
    if compute_longitudinal:
        report['one_body_longitudinal']=longitudinal_correlations(
            model,ansatz,params,draws,power=1,
            coefficients=coefficients,head=head,batch_size=batch_size)
        if model.cfg.nmax>=2:
            report['pair_longitudinal']=longitudinal_correlations(
                model,ansatz,params,draws,power=2,
                coefficients=coefficients,head=head,batch_size=batch_size)
    if compute_renyi:
        report['renyi2_cut_profile']=renyi2_cut_profile(
            model,ansatz,params,draws,cuts=renyi_cuts,
            coefficients=coefficients,head=head,batch_size=batch_size)
    if compute_full_obdm:
        report['one_body_density_matrix']=full_one_body_density_matrix(
            model,ansatz,params,draws,coefficients=coefficients,head=head,batch_size=batch_size)
    if current_edge_pairs is not None:
        report['current_current']=current_current_correlations(
            model,ansatz,params,draws,current_edge_pairs,
            coefficients=coefficients,head=head,batch_size=batch_size)
    report['geometry_warning']=('Current and Rényi results use the specified physical boundaries. '
                                 'Use boundary=open in fit_central_charge only when boundary_x=open. '
                                 'CFT fits require critical scaling and independent size checks.')
    return key,report
