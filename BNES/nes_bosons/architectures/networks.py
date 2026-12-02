"""Boson-specific architectures for open Hofstadter ladders.

All weights are *real trainable coordinates*, but log-amplitudes are complex.
Supported variants: eight switches on a Rende-style relative factored-attention
ViT, full QKV, bond-feature graph transformer and neural backflow-Jastrow-like
ansatz. Intended as ablation models, not exact reproductions of publications.

Input: occupation-number Fock configurations (..., lx*ly) with x-major ordering,
site index = x*ly+y, local cap 2. Output: (..., K) complex log amplitudes.
The independent bosonic factorial baseline is applied by nes_bosons.ansatz.
"""
from __future__ import annotations

import math
import numpy as np
import jax
import jax.numpy as jnp

ARCH_KINDS = ('rende_boson_vit', 'qkv_transformer',
              'magnetic_graph_transformer', 'backflow_jastrow')


def _real_dtype(cfg):
    return jnp.float64 if cfg.vit_dtype in ('complex128', 'float64') else jnp.float32


def _init_linear(nextkey, ni, no, dtype, gain=1.0):
    scale = gain / math.sqrt(max(1., ni))
    return {'w': jax.random.normal(nextkey(), (ni, no), dtype) * scale,
            'b': jnp.zeros((no,), dtype=dtype)}


def _linear(x, p):
    return jnp.matmul(x, p['w']) + p['b']


def _ln(x, p):
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean((x - mean)**2, axis=-1, keepdims=True)
    return (x - mean) * jax.lax.rsqrt(var + 1e-6) * p['gain'] + p['bias']


def _init_ln(d, dtype):
    return {'gain': jnp.ones((d,), dtype), 'bias': jnp.zeros((d,), dtype)}


def _coord_tables(cfg):
    lx, ly = cfg.vit_shape
    xx, yy = np.meshgrid(np.arange(lx), np.arange(ly), indexing='ij')
    xi, yi = xx.reshape(-1), yy.reshape(-1)
    phi = 2. * np.pi * cfg.arch_alpha * xi
    # Explicit positions and the Landau-gauge rung hopping phase.
    positional = np.stack([xi/max(1, lx-1), yi/max(1, ly-1),
                           np.cos(phi), np.sin(phi),
                           np.cos(2*np.pi*xi/lx), np.sin(2*np.pi*xi/lx)], axis=-1)
    return xi, yi, jnp.asarray(positional, dtype=_real_dtype(cfg))


def _signed_offsets(cfg):
    xi, yi, _ = _coord_tables(cfg)
    dx = xi[:, None] - xi[None, :]
    dy = yi[:, None] - yi[None, :]
    return jnp.asarray(dx + cfg.vit_shape[0] - 1, jnp.int32), jnp.asarray(dy + cfg.vit_shape[1] - 1, jnp.int32)


def _periodic_offsets(cfg):
    xi, yi, _ = _coord_tables(cfg)
    return (jnp.asarray((xi[:, None]-xi[None, :]) % cfg.vit_shape[0], jnp.int32),
            jnp.asarray((yi[:, None]-yi[None, :]) % cfg.vit_shape[1], jnp.int32))


def _magnetic_edges(cfg):
    """i -> j matches H directed hop, with A_y = 2*pi*alpha*x.

    Feature directions of the directed *hopping* have opposite signed phases
    on conjugate reverse edges, and no physical wraparound edges.
    """
    lx, ly = cfg.vit_shape
    n = lx*ly
    edge = np.zeros((n,n,4), dtype=np.float64)
    active = np.zeros((n,n), dtype=bool)
    for x in range(lx):
        for y in range(ly):
            i = x*ly+y
            for dx,dy in [(1,0),(0,1)]:
                xp,yp=x+dx,y+dy
                if xp>=lx or yp>=ly:
                    continue
                j=xp*ly+yp
                a=2*np.pi*cfg.arch_alpha*x if dy else 0.
                active[i,j]=active[j,i]=True
                edge[i,j,:]=[np.cos(a),np.sin(a),float(dx),float(dy)]
                edge[j,i,:]=[np.cos(a),-np.sin(a),float(dx),float(dy)]
    # Self connections stabilize isolated-node attention and residuals.
    np.fill_diagonal(active,True)
    return (jnp.asarray(edge,dtype=_real_dtype(cfg)),jnp.asarray(active))


def _init_embed(nextkey,cfg):
    d=cfg.vit_d_model; dtype=_real_dtype(cfg)
    if cfg.kind == 'rende_boson_vit' and not cfg.arch_B_pos_flux:
        return {'scalar':_init_linear(nextkey,1,d,dtype)}
    return {'occupation':jax.random.normal(nextkey(),(3,d),dtype) * (1./math.sqrt(d)),
            'position':_init_linear(nextkey,6,d,dtype)}


def _embed(n,p,cfg):
    if 'scalar' in p:
        return _linear(n[...,None],p['scalar'])
    _,_,pos=_coord_tables(cfg)
    return p['occupation'][jnp.clip(n.astype(jnp.int32),0,2)] + _linear(pos,p['position'])[None,:,:]


def _init_block(nextkey, cfg, typ):
    d,h,r=cfg.vit_d_model,cfg.vit_num_heads,cfg.vit_mlp_ratio
    dtype=_real_dtype(cfg)
    b={'ln1':_init_ln(d,dtype),'ln2':_init_ln(d,dtype),
       'mlp1':_init_linear(nextkey,d,d*r,dtype),
       'mlp2':_init_linear(nextkey,d*r,d,dtype)}
    if typ=='rende':
        sx,sy=(2*cfg.vit_shape[0]-1,2*cfg.vit_shape[1]-1) if cfg.arch_A_open_offsets else cfg.vit_shape
        b.update(values=_init_linear(nextkey,d,d,dtype),
                 alpha=jax.random.normal(nextkey(),(h,sx,sy),dtype)* (1./math.sqrt(sx*sy)),
                 mix=_init_linear(nextkey,d,d,dtype))
    else:
        b.update(q=_init_linear(nextkey,d,d,dtype),
                 k=_init_linear(nextkey,d,d,dtype),
                 v=_init_linear(nextkey,d,d,dtype),
                 out=_init_linear(nextkey,d,d,dtype))
        if typ=='qkv':
            b['relbias']=jnp.zeros((h,2*cfg.vit_shape[0]-1,2*cfg.vit_shape[1]-1),dtype)
            b['magbias']=jax.random.normal(nextkey(),(4,h),dtype)*0.01
        elif typ=='graph':
            b.update(edgebias=jax.random.normal(nextkey(),(4,h),dtype)*0.01,
                     gq=_init_linear(nextkey,d,d,dtype),
                     gk=_init_linear(nextkey,d,d,dtype),
                     gv=_init_linear(nextkey,d,d,dtype),
                     gout=_init_linear(nextkey,d,d,dtype))
    return b


def _init_readout(nextkey,cfg):
    d,k=cfg.vit_d_model,cfg.k; dtype=_real_dtype(cfg)
    p={'norm':_init_ln(d,dtype),
       'real':_init_linear(nextkey,d,k*d,dtype),
       'imag':_init_linear(nextkey,d,k*d,dtype)}
    if cfg.arch_C_complex_onebody:
        n=cfg.vit_shape[0]*cfg.vit_shape[1]
        p['onebody_r']=jax.random.normal(nextkey(),(n,k),dtype)*0.002
        p['onebody_i']=jax.random.normal(nextkey(),(n,k),dtype)*0.002
    return p


def _logcosh(z):
    sign=jnp.where(jnp.real(z)>=0.,1.,-1.)
    w=sign*z
    return w - math.log(2.) + jnp.log1p(jnp.exp(-2*w))


def _readout(x,n,p,cfg):
    z=_ln(jnp.sum(x,axis=1),p['norm'])
    d=cfg.vit_d_model
    v=_linear(z,p['real']).reshape((-1,cfg.k,d))+1j*_linear(z,p['imag']).reshape((-1,cfg.k,d))
    out=jnp.sum(_logcosh(v),axis=-1)
    if 'onebody_r' in p:
        out=out + n@p['onebody_r'] + 1j*(n@p['onebody_i'])
    return out


def _factored(x,p,cfg):
    b,n,d=x.shape
    h=cfg.vit_num_heads
    values=_linear(x,p['values']).reshape((b,n,h,d//h))
    dx,dy=_signed_offsets(cfg) if cfg.arch_A_open_offsets else _periodic_offsets(cfg)
    weights=p['alpha'][:,dx,dy]
    mixed=jnp.einsum('hij,bjhr->bihr',weights,values).reshape((b,n,d))
    return _linear(mixed,p['mix'])


def _qkv_attention(x,p,cfg,*,graph=False):
    b,n,d=x.shape;h=cfg.vit_num_heads; dh=d//h
    def heads(z): return z.reshape((b,n,h,dh))
    q,k,v=heads(_linear(x,p['q'])),heads(_linear(x,p['k'])),heads(_linear(x,p['v']))
    logits=jnp.einsum('bihd,bjhd->bhij',q,k)/math.sqrt(dh)
    edge,mask=_magnetic_edges(cfg)
    if graph:
        logits=logits+jnp.einsum('ijf,fh->hij',edge,p['edgebias'])[None,:,:,:]
        logits=jnp.where(mask[None,None,:,:],logits,-1e10)
    else:
        dx,dy=_signed_offsets(cfg)
        logits=logits+p['relbias'][:,dx,dy][None,:,:,:]
        logits=logits+jnp.einsum('ijf,fh->hij',edge,p['magbias'])[None,:,:,:]
    attention=jax.nn.softmax(logits,axis=-1)
    result=jnp.einsum('bhij,bjhd->bihd',attention,v).reshape((b,n,d))
    result=_linear(result,p['out'])
    if graph:
        q2,k2,v2=heads(_linear(x,p['gq'])),heads(_linear(x,p['gk'])),heads(_linear(x,p['gv']))
        logits2=jnp.einsum('bihd,bjhd->bhij',q2,k2)/math.sqrt(dh)
        glob=jnp.einsum('bhij,bjhd->bihd',jax.nn.softmax(logits2,axis=-1),v2).reshape((b,n,d))
        result=result+_linear(glob,p['gout'])
    return result


def _apply_blocks(x,params,cfg):
    typ={'rende_boson_vit':'rende','qkv_transformer':'qkv',
         'magnetic_graph_transformer':'graph'}[cfg.kind]
    for b in params['blocks']:
        y=_ln(x,b['ln1'])
        if typ=='rende': mix=_factored(y,b,cfg)
        else: mix=_qkv_attention(y,b,cfg,graph=(typ=='graph'))
        x=x+mix
        z=_ln(x,b['ln2'])
        x=x+_linear(jax.nn.relu(_linear(z,b['mlp1'])),b['mlp2'])
    return x


def _init_backflow(nextkey,cfg):
    dtype=_real_dtype(cfg); n=cfg.vit_shape[0]*cfg.vit_shape[1]
    d=cfg.vit_d_model;k=cfg.k
    return {'embed':_init_embed(nextkey,cfg),
            'message':_init_linear(nextkey,2*d,d,dtype),
            'hidden':_init_linear(nextkey,d,d,dtype),
            'flow_r':_init_linear(nextkey,d,k,dtype,gain=.05),
            'flow_i':_init_linear(nextkey,d,k,dtype,gain=.05),
            'onsite_r':jax.random.normal(nextkey(),(n,k),dtype)*0.005,
            'onsite_i':jax.random.normal(nextkey(),(n,k),dtype)*0.005,
            'jastrow_r':jax.random.normal(nextkey(),(n,n,k),dtype)*0.005,
            'jastrow_i':jax.random.normal(nextkey(),(n,n,k),dtype)*0.005}


def _apply_backflow(n,p,cfg):
    z=_embed(n,p['embed'],cfg)
    _,adj=_magnetic_edges(cfg)
    # Remove diagonal: graph messages are physical nearest-neighbor interactions.
    adj=adj.astype(_real_dtype(cfg)) - jnp.eye(adj.shape[0],dtype=_real_dtype(cfg))
    adj=adj/jnp.maximum(jnp.sum(adj,axis=-1,keepdims=True),1.)
    neighbors=jnp.einsum('ij,bjd->bid',adj,z)
    h=jax.nn.tanh(_linear(jnp.concatenate([z,neighbors],axis=-1),p['message']))
    h=jax.nn.tanh(_linear(h,p['hidden']))
    # Occupation-dependent change to complex onsite orbitals: bosonic backflow.
    fr=_linear(h,p['flow_r']); fi=_linear(h,p['flow_i'])
    onsite=n@(p['onsite_r']+1j*p['onsite_i'])
    flow=jnp.einsum('bi,bik->bk',n,fr+1j*fi)
    # Symmetric complex 2-body Jastrow factor centered at instantaneous density.
    jr=(p['jastrow_r']+p['jastrow_r'].transpose(1,0,2))/2
    ji=(p['jastrow_i']+p['jastrow_i'].transpose(1,0,2))/2
    delta=n-jnp.mean(n,axis=-1,keepdims=True)
    pair=0.5*jnp.einsum('bi,ijk,bj->bk',delta,jr+1j*ji,delta)
    return onsite+flow+pair


def initialize_architecture(key,cfg):
    if cfg.kind not in ARCH_KINDS:
        raise ValueError('Unsupported architecture: '+str(cfg.kind))
    keys=iter(jax.random.split(key, 4+12*cfg.vit_num_layers))
    nxt=lambda:next(keys)
    if cfg.kind=='backflow_jastrow':
        return _init_backflow(nxt,cfg)
    typ={'rende_boson_vit':'rende','qkv_transformer':'qkv',
         'magnetic_graph_transformer':'graph'}[cfg.kind]
    return {'embedding':_init_embed(nxt,cfg),
            'blocks':tuple(_init_block(nxt,cfg,typ) for _ in range(cfg.vit_num_layers)),
            'readout':_init_readout(nxt,cfg)}


def apply_log_architecture(params, n, cfg):
    n=jnp.asarray(n,dtype=_real_dtype(cfg))
    if n.shape[-1]!=cfg.vit_shape[0]*cfg.vit_shape[1]:
        raise ValueError('Wrong site count for boson architecture')
    shape=n.shape[:-1]
    x=n.reshape((-1,n.shape[-1]))
    if cfg.kind=='backflow_jastrow':
        out=_apply_backflow(x,params,cfg)
    else:
        out=_readout(_apply_blocks(_embed(x,params['embedding'],cfg),params,cfg),
                     x,params['readout'],cfg)
    bound=cfg.vit_log_amplitude_clip
    if bound is not None:
        # Same clipping convention as the existing Flax ViT adapter.
        out=jnp.clip(jnp.real(out),-bound,bound)+1j*jnp.imag(out)
    return out.reshape(shape+(cfg.k,))
