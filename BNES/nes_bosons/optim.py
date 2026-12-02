"""Original NES Adam and SR, with proper masked subspace SR for frozen heads."""
import jax
import jax.numpy as jnp
from nes_lattice.adam import init_adam, adam_step, clip_grads
from nes_lattice.sr import (sr_precondition_gradient, _tree_to_real_vector,
                           _real_vector_to_tree, _jax_grad_to_real_vector,
                           _cg_solve_fixed, SRInfo)
from nes_lattice.nes import batch_complex_logdet
from .sr_fast import sr_precondition_gradient_linearized


def mask_tree(tree, mask):
    return jax.tree_util.tree_map(lambda x, m: jnp.where(m, x, jnp.zeros_like(x)), tree, mask)


def preserve_frozen(new, original, mask):
    return jax.tree_util.tree_map(lambda a, b, m: jnp.where(m, a, b), new, original, mask)


def masked_sr(apply_fun, params, states, gradients, mask, *, diag_shift, cg_iters, cg_tol):
    """Project QGT onto active real parameter coordinates before CG solve.

    This matters: masking the SR update AFTER an unrestricted solve is not a
    genuine frozen-network SR step because active/inactive coordinates mix.
    """
    theta = _tree_to_real_vector(params)
    # Each complex parameter contributes TWO real coordinates; both must be masked.
    params_leaves = jax.tree_util.tree_leaves(params)
    masks = jax.tree_util.tree_leaves(mask)
    pieces = []
    for p, m in zip(params_leaves, masks):
        mm = m.reshape(-1).astype(jnp.float64)
        pieces.append(mm)
        if jnp.issubdtype(p.dtype, jnp.complexfloating):
            pieces.append(mm)
    mask_flat = jnp.concatenate(pieces)
    rhs = mask_flat * _jax_grad_to_real_vector(gradients)

    def logbatch(flat):
        return batch_complex_logdet(apply_fun, _real_vector_to_tree(flat, params), states)

    def mv(v):
        direction = mask_flat * v
        _, O_v = jax.jvp(logbatch, (theta,), (direction,))
        O_v = jax.lax.stop_gradient(O_v - jnp.mean(O_v))
        def contracted(x):
            logs = logbatch(x)
            return jnp.mean(jnp.real(jnp.conj(O_v) * (logs - jnp.mean(logs))))
        return mask_flat * jax.grad(contracted)(theta) + diag_shift * v

    sol, residual = _cg_solve_fixed(mv, rhs, maxiter=cg_iters, tol=cg_tol)
    grad_norm = jnp.linalg.norm(rhs)
    return _real_vector_to_tree(mask_flat*sol, params), SRInfo(
        residual_norm=residual,
        relative_residual_norm=residual/(grad_norm+1e-30),
        update_norm=jnp.linalg.norm(sol), grad_norm=grad_norm)


def train_step(model, ansatz, cfg, mask=None):
    """Build compiled step with NES's native complex Adam/SR optimizers."""
    from .nes import vmc_surrogate
    def step(params, optimizer_state, states, learning_rate=None):
        # `learning_rate` is an optional JAX scalar argument, not a static
        # value captured at compilation time. Old 3-argument calls still work.
        lr = cfg.lr if learning_rate is None else learning_rate
        (_, (trace, nvalid, spread)), grads = jax.value_and_grad(
            lambda p: vmc_surrogate(model, ansatz, p, states), has_aux=True)(params)
        grads = jax.tree_util.tree_map(lambda g: jnp.where(jnp.isfinite(g), g, 0), grads)
        if mask is not None:
            grads = mask_tree(grads, mask)
        grads, grad_norm = clip_grads(grads, max_norm=cfg.clip_grad_norm)
        if cfg.optimizer == 'adam':
            proposed, new_opt = adam_step(params, grads, optimizer_state, lr)
            if mask is not None:
                proposed = preserve_frozen(proposed, params, mask)
                new_opt = {'m': preserve_frozen(new_opt['m'], optimizer_state['m'], mask),
                           'v': preserve_frozen(new_opt['v'], optimizer_state['v'], mask),
                           't': new_opt['t']}
        else:
            if cfg.sr_backend == 'linearized' and mask is None:
                direction, info = sr_precondition_gradient_linearized(
                    ansatz.apply, params, states, grads,
                    diag_shift=cfg.sr_damping, cg_iters=cfg.sr_maxiter,
                    cg_tol=cfg.sr_tol)
            elif mask is None:
                direction, info = sr_precondition_gradient(
                    ansatz.apply, params, states, grads,
                    diag_shift=cfg.sr_damping, cg_iters=cfg.sr_maxiter, cg_tol=cfg.sr_tol)
            else:
                direction, info = masked_sr(
                    ansatz.apply, params, states, grads, mask,
                    diag_shift=cfg.sr_damping, cg_iters=cfg.sr_maxiter, cg_tol=cfg.sr_tol)
            proposed = jax.tree_util.tree_map(lambda p, dp: p - lr*dp, params, direction)
            new_opt = optimizer_state
        good = (jnp.isfinite(trace.real) & jnp.isfinite(trace.imag) & (nvalid > 1))
        grads_all_good = jnp.all(jnp.asarray([jnp.all(jnp.isfinite(x)) for x in jax.tree_util.tree_leaves(proposed)]))
        good = good & grads_all_good
        proposed = jax.tree_util.tree_map(lambda x, y: jnp.where(good, x, y), proposed, params)
        return proposed, new_opt, trace, spread, grad_norm, nvalid, good
    return jax.jit(step)


# ---------------------------------------------------------------------------
# SPRING: original nes_lattice implementation, with bosonic loss and state.
# ---------------------------------------------------------------------------
from .nes import vmc_surrogate
from nes_lattice.spring import (
    initial_spring_state as _original_initial_spring_state,
    spring_state_is_compatible as _original_spring_state_is_compatible,
    spring_precondition_gradient,
)
import numpy as np


def _spring_shift(cfg):
    return cfg.sr_damping if cfg.spring_diag_shift is None else cfg.spring_diag_shift


def initial_optimizer_state(params, cfg, network_kind):
    """Create optimizer state for new runs (including history-carrying SPRING)."""
    if cfg.optimizer == 'adam':
        return init_adam(params)
    if cfg.optimizer == 'spring':
        return _original_initial_spring_state(
            params, model=network_kind, trainable_heads=None,
            mu=cfg.spring_mu, solver=cfg.spring_solver,
            diag_shift=_spring_shift(cfg))
    return {}


def validate_spring_state(state, params, cfg, network_kind):
    if not _original_spring_state_is_compatible(
        state, params, model=network_kind, trainable_heads=None,
        mu=cfg.spring_mu, solver=cfg.spring_solver,
        diag_shift=_spring_shift(cfg)):
        raise ValueError('Incompatible SPRING state; cannot silently reset history. '
                         'Use a new experiment directory, or restore matching checkpoint.')


_original_train_step = train_step


def train_step(model, ansatz, cfg, mask=None):
    """Keep old Adam/SR code; SPRING uses NES's exact history-aware solver.

    For a per-head boolean mask, optimize a *real active-coordinate vector* and
    reconstruct the full frozen parameter tree inside the differentiable loss.
    The full history vector stores separate momentum for every parameter,
    so round-robin updates do not accidentally reuse another head's momentum.
    """
    if cfg.optimizer != 'spring':
        return _original_train_step(model, ansatz, cfg, mask)

    if mask is not None:
        pieces = []
        for m in jax.tree_util.tree_leaves(mask):
            mm = np.asarray(jax.device_get(m), dtype=bool).reshape(-1)
            pieces.append(mm)
            # Bosonic per-head masks are only defined for complex-valued
            # independent_ffn/RBM; every leaf has Re and Im coordinates.
            pieces.append(mm)
        indices = jnp.asarray(np.flatnonzero(np.concatenate(pieces)), dtype=jnp.int32)
        if indices.size == 0:
            raise ValueError('SPRING mask has no trainable parameters')

    sample_space = cfg.spring_solver == 'sample_space_cg'
    damping = _spring_shift(cfg)

    @jax.jit
    def compiled(params, previous_full_direction, states, lr):
        if mask is None:
            active = params
            previous_active = previous_full_direction
            def restore(a):
                return a
            def active_apply(a, configurations):
                return ansatz.apply(a, configurations)
        else:
            full_vector = _tree_to_real_vector(params)
            active = full_vector[indices]
            previous_active = previous_full_direction[indices]
            def restore(a):
                full = jax.lax.stop_gradient(full_vector).at[indices].set(a)
                return _real_vector_to_tree(full, params)
            def active_apply(a, configurations):
                return ansatz.apply(restore(a), configurations)

        def loss_fn(a):
            return vmc_surrogate(model, ansatz, restore(a), states,
                                 return_local_energies=sample_space)
        (_, aux), grad = jax.value_and_grad(loss_fn, has_aux=True)(active)
        if sample_space:
            trace, nvalid, spread, local_energies = aux
        else:
            trace, nvalid, spread = aux
            local_energies = None
        update, info = spring_precondition_gradient(
            active_apply, active, states, grad, previous_active,
            mu=cfg.spring_mu, diag_shift=damping,
            cg_iters=cfg.sr_maxiter, cg_tol=cfg.sr_tol,
            solver=cfg.spring_solver, local_energies=local_energies)
        update, _ = clip_grads(update, max_norm=cfg.clip_grad_norm)
        applied_active = _tree_to_real_vector(update)
        if mask is None:
            proposed = jax.tree_util.tree_map(lambda p, v: p - lr*v, params, update)
            applied_full = applied_active
        else:
            proposed = restore(active - lr*update)
            applied_full = previous_full_direction.at[indices].set(applied_active)
        finite = jnp.all(jnp.asarray([
            jnp.all(jnp.isfinite(v)) for v in jax.tree_util.tree_leaves(proposed)]))
        good = (jnp.isfinite(trace.real) & jnp.isfinite(trace.imag) &
                (nvalid > 1) & finite & jnp.all(jnp.isfinite(applied_full)))
        proposed = jax.tree_util.tree_map(
            lambda a, old: jnp.where(good, a, old), proposed, params)
        applied_full = jnp.where(good, applied_full, previous_full_direction)
        return proposed, applied_full, trace, spread, info.grad_norm, nvalid, good

    # Check metadata once; repeating the parameter-tree flatten on every
    # stochastic step would create avoidable accelerator/host overhead.
    checked_state = False
    def wrapper(params, optimizer_state, states, learning_rate=None):
        nonlocal checked_state
        if not checked_state:
            validate_spring_state(optimizer_state, params, cfg, ansatz.cfg.kind)
            checked_state = True
        lr = cfg.lr if learning_rate is None else learning_rate
        proposed, direction, trace, spread, gnorm, nvalid, good = compiled(
            params, optimizer_state['previous_direction'], states, jnp.asarray(lr))
        # Do not discard static metadata; it checks checkpoint compatibility.
        new_state = {**optimizer_state, 'previous_direction': direction}
        return proposed, new_state, trace, spread, gnorm, nvalid, good
    return wrapper
