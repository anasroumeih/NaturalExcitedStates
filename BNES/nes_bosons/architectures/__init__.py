"""Boson-specific pure-JAX NQS architectures. No modifications to nes_lattice."""
from .networks import initialize_architecture, apply_log_architecture

__all__ = ['initialize_architecture', 'apply_log_architecture']
