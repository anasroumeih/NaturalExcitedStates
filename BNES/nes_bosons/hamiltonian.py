"""Single general fixed-N Hofstadter--Bose--Hubbard implementation.

Open/open, periodic/open, open/periodic and periodic/periodic boundaries.
Landau gauge: y-links carry exp(+2*pi*i*alpha*x).  The periodic x seam
has a compensating y-dependent phase to preserve uniform plaquette flux.

H[new,old] for the directed edge source->dest is
    hop[e] * sqrt(n_source*(n_dest+1)).

All four directed directions are retained at each site for compatibility with
the existing bosonic NES sampler/evaluation. Missing boundary directions are
represented by zero-hopping self-loops, flagged by active_edges=False.
"""
from dataclasses import dataclass
import math
import numpy as np
import jax.numpy as jnp
from .config import SystemConfig


@dataclass
class BoseHubbard:
    cfg: SystemConfig

    def __post_init__(self):
        c=self.cfg
        def idx(x,y):
            return x*c.ly+y

        # +x and +y in order, exactly as the old model's first 2*sites edges.
        forward=[]
        forward_active=[]
        for x in range(c.lx):
            for y in range(c.ly):
                site=idx(x,y)
                if x+1 < c.lx or c.boundary_x=='periodic':
                    phase_x=(c.twist_x-2*np.pi*c.alpha*c.lx*y
                             if x==c.lx-1 else 0.)
                    forward.append((site,idx((x+1)%c.lx,y),-c.t_x*np.exp(1j*phase_x)))
                    forward_active.append(True)
                else:
                    forward.append((site,site,0j))
                    forward_active.append(False)

                if y+1 < c.ly or c.boundary_y=='periodic':
                    phase_y=2*np.pi*c.alpha*x+(c.twist_y if y==c.ly-1 else 0.)
                    forward.append((site,idx(x,(y+1)%c.ly),-c.t_y*np.exp(1j*phase_y)))
                    forward_active.append(True)
                else:
                    forward.append((site,site,0j))
                    forward_active.append(False)

        # Conjugate reverse hops. Missing -x/-y directions get their own dummy
        # edge at the opposite side of each open boundary, giving 4 slots/site.
        reverse=[]
        for edge_id,(source,dest,amplitude) in enumerate(forward):
            if forward_active[edge_id]:
                reverse.append((dest,source,np.conj(amplitude)))
            elif edge_id%2==0:  # missing +x: add missing -x at x=0
                y=(edge_id//2)%c.ly
                dummy=idx(0,y)
                reverse.append((dummy,dummy,0j))
            else:  # missing +y: add missing -y at y=0
                x=(edge_id//2)//c.ly
                dummy=idx(x,0)
                reverse.append((dummy,dummy,0j))
        edges=forward+reverse
        active=np.asarray(forward_active+forward_active,dtype=bool)
        self.src=jnp.asarray([edge[0] for edge in edges],dtype=jnp.int32)
        self.dst=jnp.asarray([edge[1] for edge in edges],dtype=jnp.int32)
        self.hop=jnp.asarray([edge[2] for edge in edges],dtype=jnp.complex128)
        self.active_edges=jnp.asarray(active,dtype=bool)
        eye=np.eye(c.sites,dtype=np.int32)
        self.delta=jnp.asarray(np.array([eye[dst]-eye[src] for src,dst,_ in edges]))
        self.n_edges=len(edges)
        self.n_physical_edges=int(active.sum())
        self.forward_x_edges=jnp.arange(0,2*c.sites,2,dtype=jnp.int32)
        self.forward_y_edges=jnp.arange(1,2*c.sites,2,dtype=jnp.int32)
        outgoing=[[] for _ in range(c.sites)]
        for edge_id,(src,_,_) in enumerate(edges):
            outgoing[src].append(edge_id)
        if any(len(v)!=4 for v in outgoing):
            raise AssertionError('Expected exactly four outgoing edge slots per site')
        self.outgoing=jnp.asarray(outgoing,dtype=jnp.int32)

    def diagonal(self,n):
        n=jnp.asarray(n)
        return 0.5*self.cfg.u*jnp.sum(n*(n-1),axis=-1)

    def neighbors(self,n):
        """Return (candidate states, H[old,candidate], valid) for each edge.

        Invalid neighbors remain unchanged, preventing out-of-sector neural
        evaluations. This is compatible with the NES/local-energy conventions.
        """
        n=jnp.asarray(n)
        source=jnp.take(n,self.src,axis=-1)
        dest=jnp.take(n,self.dst,axis=-1)
        valid=(source>0)&(dest<self.cfg.nmax)&self.active_edges
        nnew=jnp.where(valid[...,None],n[...,None,:]+self.delta,n[...,None,:])
        back=jnp.conj(self.hop)*jnp.sqrt(
            source.astype(jnp.float64)*(dest.astype(jnp.float64)+1.))
        back=jnp.where(valid,back,jnp.zeros_like(back))
        return nnew,back,valid

    def enumerate_basis(self,limit=30000):
        n,s,cap=self.cfg.particles,self.cfg.sites,self.cfg.nmax
        output=[]
        def rec(site,remaining,part):
            if len(output)>limit:
                raise ValueError(f'Fock basis has more than {limit} states; use MC Ritz')
            if site==s:
                if remaining==0:
                    output.append(tuple(part))
                return
            for occ in range(min(cap,remaining)+1):
                part.append(occ)
                rec(site+1,remaining-occ,part)
                part.pop()
        rec(0,n,[])
        if not output:
            raise ValueError('Empty fixed-N basis')
        return np.asarray(output,dtype=np.int32)

    def sparse_matrix(self,basis):
        from scipy.sparse import coo_matrix
        basis=np.asarray(basis,dtype=np.int32)
        index={tuple(row):i for i,row in enumerate(basis)}
        src=np.asarray(self.src)[np.asarray(self.active_edges)]
        dst=np.asarray(self.dst)[np.asarray(self.active_edges)]
        amp=np.asarray(self.hop)[np.asarray(self.active_edges)]
        rows=[];cols=[];data=[]
        for col,old in enumerate(basis):
            d=0.5*self.cfg.u*np.dot(old,old-1)
            rows.append(col);cols.append(col);data.append(complex(d))
            for i,j,h in zip(src,dst,amp):
                if old[i]==0 or old[j]>=self.cfg.nmax:
                    continue
                new=old.copy();new[i]-=1;new[j]+=1
                rows.append(index[tuple(new)]);cols.append(col)
                data.append(h*math.sqrt(old[i]*(old[j]+1)))
        matrix=coo_matrix((data,(rows,cols)),shape=(len(basis),)*2,dtype=np.complex128).tocsr()
        matrix.eliminate_zeros()
        return matrix

    def exact_levels(self,k=4,limit=30000):
        from scipy.sparse.linalg import eigsh
        basis=self.enumerate_basis(limit)
        H=self.sparse_matrix(basis)
        if k>=len(basis)-1:
            vals=np.linalg.eigvalsh(H.toarray())[:k]
        else:
            vals=np.sort(eigsh(H,k=k,which='SA',return_eigenvectors=False,tol=1e-10))
        return np.asarray(vals),basis
