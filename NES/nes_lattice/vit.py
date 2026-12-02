"""Rende-style 2D factored-attention ViT for multi-state NES.

Based on Riccardo Rende, *Theory of Transformers and their application to
Neural Quantum States* (2025), Chapter 4, Sections 4.1.1-4.1.2; compare the
NetKet ViT-wave-function tutorial by Rende and Viteritti (Feb. 2025).

Intentional NES adaptations:
* k complex wave-function outputs rather than one.
* Toric-code edge qubits as two channels per cell.
* A bounded *real part of the final log amplitude* during exponentiation,
  because the NES code consumes amplitudes rather than log-amplitudes.
* The complex readout is parameterized using separate real-valued weight
  matrices for Re and Im (equivalent to a complex matrix).

Matches the central Rende/NetKet design:
* real-valued patch embedding and real-valued residual encoder;
* translationally invariant, relative-position, **factored** multi-head
  attention: no queries, keys, or spin-dependent attention weights;
* global mixing, no softmax;
* two-layer ReLU FFN with width 2*d (as in thesis Chapter 4);
* pre-LayerNorm and skip connections;
* SUM pooling over patches (not mean);
* RBM-like complex log-cosh readout.

NOTE: Unlike the original thesis (one wavefunction), k>1 is an extension.
The model enforces translations by whole patches, not by sub-patch shifts.

Enable 64 bit JAX precision before initialization. Example:
    import jax
    jax.config.update('jax_enable_x64', True)
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from flax import linen as nn


def _real_dtype(dtype: str):
    d = jnp.dtype(dtype)
    if d == jnp.dtype('complex128') or d == jnp.dtype('float64'):
        return jnp.dtype('float64')
    if d == jnp.dtype('complex64') or d == jnp.dtype('float32'):
        return jnp.dtype('float32')
    raise ValueError('dtype must be float32, float64, complex64, or complex128')


def _complex_dtype(dtype: str):
    return jnp.dtype('complex128') if _real_dtype(dtype) == jnp.dtype('float64') else jnp.dtype('complex64')


def _extract_patches_2d(x: jax.Array, *, shape: tuple[int,int], input_channels: int,
                        patch_size: int) -> jax.Array:
    """(..., Lx*Ly*C) -> (batch, (Lx/b)*(Ly/b), b*b*C).

    Toric-code channel order: 0 horizontal, 1 vertical, each anchored to cell (x,y).
    """
    lx, ly = map(int, shape)
    b = int(patch_size)
    if b < 1 or lx % b or ly % b:
        raise ValueError('patch_size must divide each lattice side')
    n = lx * ly * input_channels
    if x.shape[-1] != n:
        raise ValueError(f'Expected {n} spins, got {x.shape[-1]}')
    batch = x.shape[0]
    nx, ny = lx // b, ly // b
    x = x.reshape(batch, nx, b, ny, b, input_channels)
    x = x.transpose(0,1,3,2,4,5)
    return x.reshape(batch,nx*ny,b*b*input_channels)


def _stable_complex_logcosh(z: jax.Array) -> jax.Array:
    """Stable complex log(cosh z), with the same analytic local derivatives.

    Uses the e^(sign(Re z)*z) branch to avoid overflow at large |Re z|.
    The imaginary part may shift by 2*pi across the principal branch, which
    does not change exp(sum(logcosh)) or its local derivatives away from zeros.
    """
    s = jnp.where(jnp.real(z) >= 0, 1.0, -1.0)
    w = s * z
    return w - jnp.log(jnp.asarray(2.0, dtype=jnp.real(z).dtype)) + jnp.log1p(jnp.exp(-2*w))


class RelativeFactoredAttention(nn.Module):
    """A_i^h = sum_j alpha^h_{(r_i-r_j) mod grid} (V_h x_j).

    alpha is NOT a softmax: it is a learned spatial mixing kernel as in
    the Rende/NetKet factored-attention construction.
    """
    d_model: int
    n_heads: int
    patch_grid: tuple[int,int]
    real_dtype: jnp.dtype

    @nn.compact
    def __call__(self, x):
        nx, ny = self.patch_grid
        n = nx*ny
        if x.shape[-2] != n:
            raise ValueError(f'Expected {n} patch tokens, got {x.shape[-2]}')
        if self.d_model % self.n_heads != 0:
            raise ValueError('d_model must be divisible by n_heads')

        values = nn.Dense(
            self.d_model, param_dtype=self.real_dtype, dtype=self.real_dtype,
            kernel_init=nn.initializers.xavier_uniform(), name='values',
        )(x)
        values = values.reshape(x.shape[0], n, self.n_heads, self.d_model // self.n_heads)

        # Relative offsets across the periodic PATCH grid.
        coords = jnp.stack(jnp.meshgrid(
            jnp.arange(nx), jnp.arange(ny), indexing='ij'), axis=-1).reshape(n,2)
        dx = (coords[:,None,0] - coords[None,:,0]) % nx
        dy = (coords[:,None,1] - coords[None,:,1]) % ny

        alpha_rel = self.param(
            'alpha_relative', nn.initializers.xavier_uniform(),
            (self.n_heads, nx, ny), self.real_dtype,
        )
        alpha = alpha_rel[:, dx, dy]  # (heads, query_tokens, key_tokens)
        mixed = jnp.einsum('hij,bjhr->bihr', alpha, values)
        mixed = mixed.reshape(x.shape[0], n, self.d_model)
        return nn.Dense(
            self.d_model, param_dtype=self.real_dtype, dtype=self.real_dtype,
            kernel_init=nn.initializers.xavier_uniform(), name='mix_heads',
        )(mixed)


class RendeEncoderBlock(nn.Module):
    d_model: int
    n_heads: int
    patch_grid: tuple[int,int]
    mlp_ratio: int = 2
    real_dtype: jnp.dtype = jnp.float64

    @nn.compact
    def __call__(self, x):
        y = nn.LayerNorm(param_dtype=self.real_dtype, dtype=self.real_dtype,
                         name='ln_attn')(x)
        x = x + RelativeFactoredAttention(
            d_model=self.d_model, n_heads=self.n_heads,
            patch_grid=self.patch_grid, real_dtype=self.real_dtype,
            name='factored_attention',
        )(y)
        y = nn.LayerNorm(param_dtype=self.real_dtype, dtype=self.real_dtype,
                         name='ln_mlp')(x)
        y = nn.Dense(
            self.mlp_ratio*self.d_model, param_dtype=self.real_dtype,
            dtype=self.real_dtype, kernel_init=nn.initializers.xavier_uniform(),
            name='mlp_in',
        )(y)
        y = nn.relu(y)  # Chapter 4 thesis: ReLU, not GELU
        y = nn.Dense(
            self.d_model, param_dtype=self.real_dtype, dtype=self.real_dtype,
            kernel_init=nn.initializers.xavier_uniform(), name='mlp_out',
        )(y)
        return x + y


class RendeViT(nn.Module):
    """Multi-output Chapter-4-inspired Rende ViT, returning COMPLEX log amplitudes."""
    shape: tuple[int,int]
    k: int
    input_channels: int = 1
    patch_size: int = 2
    d_model: int = 64
    num_layers: int = 2
    num_heads: int = 4
    mlp_ratio: int = 2
    real_dtype: jnp.dtype = jnp.float64

    @nn.compact
    def __call__(self, spins):
        x = jnp.atleast_2d(spins).astype(self.real_dtype)
        patches = _extract_patches_2d(
            x, shape=self.shape, input_channels=self.input_channels,
            patch_size=self.patch_size,
        )
        grid = (self.shape[0] // self.patch_size, self.shape[1] // self.patch_size)
        x = nn.Dense(
            self.d_model, param_dtype=self.real_dtype, dtype=self.real_dtype,
            kernel_init=nn.initializers.xavier_uniform(), name='patch_embed',
        )(patches)

        for l in range(self.num_layers):
            x = RendeEncoderBlock(
                self.d_model, self.num_heads, grid,
                self.mlp_ratio, self.real_dtype, name=f'encoder_{l}',
            )(x)

        # Rende: sum, not mean. Sum preserves proper extensive scaling before LN.
        z = jnp.sum(x, axis=1)
        z = nn.LayerNorm(param_dtype=self.real_dtype, dtype=self.real_dtype,
                         name='final_norm')(z)

        # Chapter 4 readout: one complex logcosh layer with K=d hidden units.
        # NES extension: one distinct complex readout per k target states, sharing
        # the real-valued feature extractor. Pair of real Dense layers is
        # equivalent to complex-valued affine W z + b.
        real = nn.Dense(
            self.k*self.d_model, param_dtype=self.real_dtype, dtype=self.real_dtype,
            kernel_init=nn.initializers.xavier_uniform(), name='readout_real',
        )(z).reshape((-1,self.k,self.d_model))
        imag = nn.Dense(
            self.k*self.d_model, param_dtype=self.real_dtype, dtype=self.real_dtype,
            kernel_init=nn.initializers.xavier_uniform(), name='readout_imag',
        )(z).reshape((-1,self.k,self.d_model))
        # The affine complex readout follows thesis Eq. (4.2) directly;
        # unlike the NetKet tutorial's *implementation*, no extra LayerNorm
        # is applied after the affine map.
        complex_neurons = real + 1j * imag
        return jnp.sum(_stable_complex_logcosh(complex_neurons), axis=-1)  # (batch,k)


def make_vit_module(*, shape: tuple[int,...], k: int,
                    input_channels: int, patch_size: int,
                    d_model: int, num_layers: int, num_heads: int,
                    mlp_ratio: int, use_positional_embeddings: bool,
                    dtype: str) -> RendeViT:
    """Same arguments as the old make_vit_module. No absolute positional embeddings.

    use_positional_embeddings=False (recommended) is accepted for compatibility.
    Setting True is rejected to avoid silently breaking exact relative attention.
    """
    if len(shape) != 2:
        raise ValueError('Rende 2D ViT requires shape=(Lx,Ly)')
    if use_positional_embeddings:
        raise ValueError('Rende ViT uses relative factored attention, not absolute positional embeddings; set vit_use_positional_embeddings=False.')
    if min(k,input_channels,patch_size,d_model,num_layers,num_heads,mlp_ratio) < 1:
        raise ValueError('ViT hyperparameters must be positive')
    if d_model % num_heads:
        raise ValueError('vit_d_model must be divisible by vit_num_heads')
    if shape[0] % patch_size or shape[1] % patch_size:
        raise ValueError('patch_size must divide both lattice dimensions')
    return RendeViT(
        shape=tuple(map(int,shape)), k=int(k),
        input_channels=int(input_channels), patch_size=int(patch_size),
        d_model=int(d_model), num_layers=int(num_layers),
        num_heads=int(num_heads), mlp_ratio=int(mlp_ratio),
        real_dtype=_real_dtype(dtype),
    )


def init_vit(key: jax.Array, **kwargs):
    module = make_vit_module(**kwargs)
    lx, ly = kwargs['shape']
    n = int(lx)*int(ly)*int(kwargs['input_channels'])
    dummy = jnp.ones((1,n), dtype=_real_dtype(kwargs['dtype']))
    return module.init(key, dummy)


def apply_vit(params, spins: jax.Array, *, log_amplitude_clip: float, **kwargs):
    """Same interface as original vit.py: return complex amplitudes (...,k).

    Only the real part of the complex log amplitude is clipped. Its imaginary
    part is NOT clipped because doing so would corrupt the physical phase.
    """
    if log_amplitude_clip <= 0:
        raise ValueError('log_amplitude_clip must be positive')
    module = make_vit_module(**kwargs)
    x = jnp.asarray(spins, dtype=_real_dtype(kwargs['dtype']))
    original_shape = x.shape[:-1]
    flat = x.reshape((-1,x.shape[-1]))
    logpsi = module.apply(params, flat)
    clipped_real = jnp.clip(jnp.real(logpsi), -log_amplitude_clip, log_amplitude_clip)
    logpsi_clipped = clipped_real + 1j*jnp.imag(logpsi)
    psi = jnp.exp(logpsi_clipped).astype(_complex_dtype(kwargs['dtype']))
    return psi.reshape((*original_shape, psi.shape[-1]))
