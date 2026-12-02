"""Metropolis-Hastings with number-weighted occupied-site bond proposals.
A walker for NES is K Fock configurations; p ~ |det psi_j(n_i)|^2.
A walker for MC Ritz is one Fock configuration; q ~ sum_j |psi_j(n)|^2.
"""
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp


def initial_samples(key,chains,k,model):
    c=model.cfg
    s=c.sites
    occup=jnp.zeros((chains,k,s),dtype=jnp.int32)
    # Add bosons one by one while respecting nmax. Categorical on all sites.
    for i in range(c.particles):
        key,sub=jax.random.split(key)
        logits=jnp.where(occup<c.nmax,0.,-1.e10)
        pick=jax.random.categorical(sub,logits,axis=-1)
        occup=occup+jax.nn.one_hot(pick,s,dtype=jnp.int32)
    return key,occup


def nes_logdet(ansatz,theta,configs):
    """configs (batch,K,sites); stabilized complex log determinant."""
    log_matrix=ansatz.log_psi(theta,configs)  # (batch,K,K)
    shift=jnp.max(log_matrix.real,axis=-2,keepdims=True)  # per state/column
    a=jnp.exp(log_matrix-shift)
    phase,mag=jnp.linalg.slogdet(a)
    return mag + jnp.sum(shift,axis=(-2,-1)) + 1j*jnp.angle(phase)


def nes_logprob(ansatz,theta,configs):
    return 2*nes_logdet(ansatz,theta,configs).real


def mixture_logprob(ansatz,theta,n):
    return logsumexp(2*ansatz.log_psi(theta,n).real,axis=-1)


def metropolis_step(key,states,model,logprob,theta):
    """Pick an occupied source boson, then one of four outgoing edges.

    q(old->new)~n_src, q(new->old)~(n_dst+1). Hastings ratio
    keeps detailed balance and avoids ~1/N_sites acceptances at low filling.
    """
    chains,k,ns=states.shape
    key,krow,ksource,kdirection,ku=jax.random.split(key,5)
    rows=jax.random.randint(krow,(chains,),0,k)
    ix=jnp.arange(chains)
    counts=states[ix,rows,:]
    src=jax.random.categorical(ksource,jnp.where(counts>0,jnp.log(counts),-1.e10))
    direction=jax.random.randint(kdirection,(chains,),0,4)
    edges=model.outgoing[src,direction]
    dst=model.dst[edges]
    nsr=states[ix,rows,src];ndst=states[ix,rows,dst]
    good=(nsr>0)&(ndst<model.cfg.nmax)&(src!=dst)
    # Construct proposed configurations and leave invalid proposals unchanged.
    trial=states.at[ix,rows,src].add(jnp.where(good,-1,0))
    trial=trial.at[ix,rows,dst].add(good.astype(jnp.int32))
    old_prob=logprob(theta,states)
    new_prob=logprob(theta,trial)
    hastings=jnp.log(ndst+1.)-jnp.log(jnp.maximum(nsr,1))
    accept=good & (jnp.log(jax.random.uniform(ku,(chains,))) < new_prob-old_prob+hastings)
    return key,jnp.where(accept[:,None,None],trial,states),accept


def make_nes_sampler(model,ansatz,sweeps):
    def sample(key,states,theta,nsteps=None):
        def step(carry,_):
            key,states=carry
            key,new,accepted=metropolis_step(key,states,model,
                                lambda p,x:nes_logprob(ansatz,p,x),theta)
            return (key,new),jnp.mean(accepted.astype(jnp.float64))
        (key,states),rates=jax.lax.scan(step,(key,states),None,length=sweeps)
        return key,states,jnp.mean(rates)
    return jax.jit(sample)


def make_mixture_sampler(model,ansatz,sweeps):
    def sample(key,states,theta):
        def step(carry,_):
            key,states=carry
            key,new,accepted=metropolis_step(key,states,model,
                lambda p,x:mixture_logprob(ansatz,p,x[:,0,:]),theta)
            return (key,new),jnp.mean(accepted.astype(jnp.float64))
        (key,states),rates=jax.lax.scan(step,(key,states),None,length=sweeps)
        return key,states,jnp.mean(rates)
    return jax.jit(sample)


def make_nes_sample_collector(model, ansatz, *, n_samples=1,
                              sweeps=8, sweeps_per_replica=None):
    """Collect determinant-weighted NES bundles from persistent Markov chains.

    Returns key, last_walkers, bundles, mean_acceptance, where `bundles`
    has shape (n_samples * n_chains, K, sites). A sample is a JOINT K-row
    bundle, not a separate sample for each FFN head.

    If sweeps_per_replica is None, `sweeps` is the total number of proposals
    between saved bundles (legacy semantics). Otherwise each call makes
    K * sweeps_per_replica proposals, updating one randomly selected row
    per proposal on each chain (on average sweeps_per_replica per row).

    A Markov chain produces correlated saved bundles; n_samples * n_chains
    is NOT necessarily the number of independent draws.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    if sweeps_per_replica is not None and sweeps_per_replica < 1:
        raise ValueError("sweeps_per_replica must be positive")
    proposals = (int(sweeps) if sweeps_per_replica is None else
                 int(ansatz.cfg.k) * int(sweeps_per_replica))
    if proposals < 1:
        raise ValueError("proposals must be positive")
    transition = make_nes_sampler(model, ansatz, proposals)

    @jax.jit
    def collect(key, states, theta):
        def one_sample(carry, _):
            key, states = carry
            key, states, acceptance = transition(key, states, theta)
            return (key, states), (states, acceptance)

        (key, states), (bundles, rates) = jax.lax.scan(
            one_sample, (key, states), None, length=int(n_samples))
        bundles = bundles.reshape((-1, states.shape[1], states.shape[2]))
        return key, states, bundles, jnp.mean(rates)

    return collect


def repair_singular_walkers(key, states, model, ansatz, params, *, attempts=30):
    """Resample walkers with singular/invalid determinant weights.

    Executed at initialization only; persistent walkers are thereafter
    advanced by detailed-balance Metropolis steps.
    """
    import numpy as np
    logprob = jax.jit(lambda bundles: nes_logprob(ansatz, params, bundles))
    for _ in range(attempts):
        bad = ~np.isfinite(np.asarray(logprob(states)))
        if not bad.any():
            return key, states
        key, replacement = initial_samples(
            key, int(states.shape[0]), int(states.shape[1]), model)
        states = jnp.where(jnp.asarray(bad)[:, None, None], replacement, states)
    raise RuntimeError("Unable to initialize nonsingular determinant walkers")
