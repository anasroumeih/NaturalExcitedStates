"""Compatibility wrapper: use original NES cached-linearization SR."""
from nes_lattice.sr_linearized import linearized_sr_precondition_gradient

def sr_precondition_gradient_linearized(apply_fun, params, bundles, grad_tree, *,
                                        diag_shift=1e-3, cg_iters=50, cg_tol=1e-6):
    return linearized_sr_precondition_gradient(
        apply_fun, params, bundles, grad_tree,
        diag_shift=diag_shift, cg_iters=cg_iters, cg_tol=cg_tol)
