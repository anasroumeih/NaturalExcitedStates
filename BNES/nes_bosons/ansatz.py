"""Complex bosonic multi-state Ansatz bridge for existing ``nes_lattice``.

IMPORTANT: ``nes_lattice.vit`` must be the NEW Rende-style complex ViT supplied
by the user, not the old positive-real ViT.  We call the Flax module directly
for complex log-amplitudes, avoiding numerical log(exp(z)) and branch problems.
"""
from dataclasses import dataclass
import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln
from nes_lattice import models as original_models
from .config import NetworkConfig


def log_2cosh(z):
    s = jnp.where(jnp.real(z) >= 0., 1., -1.)
    w = s * z
    return w + jnp.log1p(jnp.exp(-2. * w))


@dataclass(frozen=True)
class Ansatz:
    cfg: NetworkConfig
    sites: int

    def _vit_kwargs(self):
        c = self.cfg
        if c.vit_shape is None or c.vit_shape[0] * c.vit_shape[1] != self.sites:
            raise ValueError('For ViT set network.vit_shape=(system.lx,system.ly)')
        return dict(
            shape=c.vit_shape, k=c.k, input_channels=1,
            patch_size=c.vit_patch_size, d_model=c.vit_d_model,
            num_layers=c.vit_num_layers, num_heads=c.vit_num_heads,
            mlp_ratio=c.vit_mlp_ratio,
            use_positional_embeddings=c.vit_use_positional_embeddings,
            dtype=c.vit_dtype,
        )

    def initialize(self, key):
        c = self.cfg
        dtype = jnp.complex128
        if c.kind == 'shared_ffn':
            return original_models.init_ffn(key,self.sites,c.k,c.hidden,0.45,dtype)
        if c.kind == 'independent_ffn':
            return original_models.init_independent_ffn(key,self.sites,c.k,c.hidden,0.45,dtype)
        if c.kind == 'rbm':
            return original_models.init_rbm(key,self.sites,c.k,c.rbm_hidden,0.08,dtype)
        if c.kind in ('rende_boson_vit', 'qkv_transformer',
                      'magnetic_graph_transformer', 'backflow_jastrow'):
            from .architectures import initialize_architecture
            return initialize_architecture(key, c)
        if c.kind == 'vit':
            from nes_lattice.vit import init_vit
            return init_vit(key, **self._vit_kwargs())
        raise ValueError(c.kind)

    def log_psi(self, params, n):
        n = jnp.asarray(n)
        if n.shape[-1] != self.sites:
            raise ValueError('Unexpected number of bosonic sites')
        if self.cfg.kind == 'shared_ffn':
            out = original_models.apply_ffn(params,n,activation='split_tanh')
        elif self.cfg.kind == 'independent_ffn':
            out = original_models.apply_independent_ffn(params,n,activation='split_tanh')
        elif self.cfg.kind == 'rbm':
            x = n.astype(jnp.complex128)
            visible = jnp.einsum('...n,kn->...k',x,params['a'])
            theta = jnp.einsum('...n,knh->...kh',x,params['W'])+params['b']
            out = (params['pref']+visible+jnp.sum(log_2cosh(theta),axis=-1)
                   -jnp.log(2.)*params['b'].shape[-1])
        elif self.cfg.kind in ('rende_boson_vit', 'qkv_transformer',
                               'magnetic_graph_transformer', 'backflow_jastrow'):
            from .architectures import apply_log_architecture
            out = apply_log_architecture(params, n, self.cfg)
        elif self.cfg.kind == 'vit':
            from nes_lattice.vit import make_vit_module
            module = make_vit_module(**self._vit_kwargs())
            flat = n.reshape((-1,self.sites))
            # Flax outputs RAW complex log psi, not amplitudes.
            raw = module.apply(params,flat)
            out = raw.reshape(n.shape[:-1]+(self.cfg.k,))
            bound = self.cfg.vit_log_amplitude_clip
            if bound is not None:
                out = jnp.clip(jnp.real(out),-bound,bound)+1j*jnp.imag(out)
        else:
            raise ValueError(self.cfg.kind)
        if self.cfg.boson_baseline:
            out = out-0.5*jnp.sum(gammaln(n+1.),axis=-1)[...,None]
        return out

    def apply(self, params, n):
        return jnp.exp(self.log_psi(params,n))

    def parameter_mask(self, params, indices):
        if indices is None:
            return jax.tree_util.tree_map(lambda x:jnp.ones(x.shape,dtype=bool),params)
        if self.cfg.kind in ('shared_ffn','vit','rende_boson_vit',
                              'qkv_transformer','magnetic_graph_transformer',
                              'backflow_jastrow'):
            raise ValueError('Shared-trunk models cannot freeze individual heads')
        indices={int(i) for i in indices}
        if not indices or min(indices)<0 or max(indices)>=self.cfg.k:
            raise ValueError('Invalid trainable head indices')
        if self.cfg.kind=='independent_ffn':
            return {'heads':tuple(jax.tree_util.tree_map(
                lambda x:jnp.full(x.shape,i in indices,dtype=bool),head)
                for i,head in enumerate(params['heads']))}
        return jax.tree_util.tree_map(lambda x:jnp.broadcast_to(
            jnp.isin(jnp.arange(self.cfg.k),jnp.asarray(sorted(indices))).reshape(
                (self.cfg.k,)+(1,)*(x.ndim-1)),x.shape),params)


def make_ansatz(cfg: NetworkConfig, sites: int):
    ansatz=Ansatz(cfg,sites)
    if cfg.kind=='vit':
        ansatz._vit_kwargs()
    if cfg.kind in ('rende_boson_vit','qkv_transformer',
                    'magnetic_graph_transformer','backflow_jastrow'):
        if cfg.vit_shape[0]*cfg.vit_shape[1] != sites:
            raise ValueError('Network shape must match model sites')
    return ansatz
