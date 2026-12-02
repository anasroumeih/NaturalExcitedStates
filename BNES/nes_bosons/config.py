"""Configuration for the bosonic NES Hofstadter--Bose--Hubbard project.

The physical boundary conditions are explicit.  The wavefunction/optimizer
interfaces remain compatible with the existing bosonic training runner.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SystemConfig:
    lx: int
    ly: int
    boundary_x: str   # 'open' or 'periodic'
    boundary_y: str   # 'open' or 'periodic'
    alpha: float = 1.0 / 6.0
    t_x: float = 1.0
    t_y: float = 1.0
    u: float = 4.0
    nu: float = 1.0
    n_bosons: int | None = None
    nmax: int = 2   # hard-core THREE-body: occupancies 0,1,2
    twist_x: float = 0.0
    twist_y: float = 0.0

    def __post_init__(self):
        if type(self.lx) is not int or type(self.ly) is not int or min(self.lx, self.ly) < 2:
            raise ValueError('lx and ly must be integers >=2')
        if self.boundary_x not in ('open', 'periodic') or self.boundary_y not in ('open', 'periodic'):
            raise ValueError("boundary_x and boundary_y must each be 'open' or 'periodic'")
        if type(self.nmax) is not int or self.nmax < 1:
            raise ValueError('nmax must be a positive integer')
        values = (self.alpha, self.t_x, self.t_y, self.u, self.nu,
                  self.twist_x, self.twist_y)
        if not all(math.isfinite(float(x)) for x in values):
            raise ValueError('Nonfinite flux, hopping, interaction, filling or twist')
        if self.alpha < 0 or self.t_x < 0 or self.t_y < 0 or self.nu <= 0:
            raise ValueError('Require alpha >=0, t_x,t_y >=0 and nu >0')
        if self.boundary_x == 'open' and self.twist_x != 0.0:
            raise ValueError('twist_x is only meaningful with periodic x boundary')
        if self.boundary_y == 'open' and self.twist_y != 0.0:
            raise ValueError('twist_y is only meaningful with periodic y boundary')
        if self.boundary_x == self.boundary_y == 'periodic':
            if not math.isclose(self.flux_quanta, round(self.flux_quanta),
                                rel_tol=0, abs_tol=1.e-9):
                raise ValueError('Uniform magnetic flux on a torus requires integer alpha*lx*ly')
        if self.n_bosons is None:
            n = self.nu * self.flux_quanta
            if not math.isclose(n, round(n), rel_tol=0, abs_tol=1.e-9):
                raise ValueError('nu * flux_quanta must be integer; select n_bosons explicitly otherwise')
        else:
            if isinstance(self.n_bosons, bool) or not isinstance(self.n_bosons, int):
                raise ValueError('n_bosons must be an integer')
            n = self.n_bosons
        if n < 1 or n > self.nmax * self.sites:
            raise ValueError('Particle number incompatible with local occupation cutoff')

    @property
    def sites(self) -> int:
        return self.lx * self.ly

    @property
    def n_plaquettes(self) -> int:
        nx = self.lx if self.boundary_x == 'periodic' else self.lx - 1
        ny = self.ly if self.boundary_y == 'periodic' else self.ly - 1
        return nx * ny

    @property
    def flux_quanta(self) -> float:
        return self.alpha * self.n_plaquettes

    @property
    def particles(self) -> int:
        return int(round(self.nu * self.flux_quanta)) if self.n_bosons is None else self.n_bosons

    @property
    def actual_filling(self) -> float:
        return self.particles / self.flux_quanta if self.flux_quanta != 0 else float('nan')


@dataclass(frozen=True)
class NetworkConfig:
    kind: str = 'independent_ffn'  # shared_ffn, independent_ffn, rbm, vit
    k: int = 4
    hidden: tuple[int, ...] = (64, 64)
    rbm_hidden: int = 64
    boson_baseline: bool = True
    # Required for ViT because existing runner only passes site count to make_ansatz.
    vit_shape: tuple[int, int] | None = None
    vit_patch_size: int = 1
    vit_d_model: int = 64
    vit_num_layers: int = 2
    vit_num_heads: int = 4
    vit_mlp_ratio: int = 2
    vit_dtype: str = 'complex128'
    vit_use_positional_embeddings: bool = False
    vit_log_amplitude_clip: float | None = 20.0
    # Pure-JAX boson architecture ablations (not used by the existing 'vit' kind).
    arch_A_open_offsets: bool = False
    arch_B_pos_flux: bool = False
    arch_C_complex_onebody: bool = False
    arch_alpha: float = 1.0 / 6.0  # Must equal SystemConfig.alpha in the launcher.

    def __post_init__(self):
        if self.kind not in ('shared_ffn', 'independent_ffn', 'rbm', 'vit',
                           'rende_boson_vit', 'qkv_transformer',
                           'magnetic_graph_transformer', 'backflow_jastrow'):
            raise ValueError('Unknown network kind')
        if self.k < 1:
            raise ValueError('k must be >=1')
        object.__setattr__(self, 'hidden', tuple(self.hidden))
        if self.kind in ('vit', 'rende_boson_vit', 'qkv_transformer',
                         'magnetic_graph_transformer', 'backflow_jastrow'):
            if self.vit_shape is None or len(self.vit_shape) != 2:
                raise ValueError('vit requires vit_shape=(lx,ly)')
            shape = tuple(map(int, self.vit_shape))
            object.__setattr__(self, 'vit_shape', shape)
            if min(*shape, self.vit_patch_size, self.vit_d_model,
                   self.vit_num_layers, self.vit_num_heads, self.vit_mlp_ratio) < 1:
                raise ValueError('All ViT hyperparameters must be positive')
            if any(size % self.vit_patch_size for size in shape):
                raise ValueError('ViT patch size must divide both system dimensions')
            if self.vit_d_model % self.vit_num_heads:
                raise ValueError('ViT d_model must be divisible by num_heads')
            if self.kind != 'vit' and self.vit_patch_size != 1:
                raise ValueError('Boson architecture experiments require patch_size=1')
            if self.kind != 'vit' and not math.isfinite(self.arch_alpha):
                raise ValueError('Invalid arch_alpha')
            if self.kind != 'rende_boson_vit' and any((self.arch_A_open_offsets,
                                                        self.arch_B_pos_flux,
                                                        self.arch_C_complex_onebody)):
                raise ValueError('A/B/C switches are only for rende_boson_vit')
            if self.vit_use_positional_embeddings:
                raise ValueError('Supplied Rende ViT has no absolute positional embeddings')
            if self.vit_dtype not in ('complex128', 'complex64', 'float32', 'float64'):
                raise ValueError('Unsupported ViT dtype')
            if self.vit_log_amplitude_clip is not None and self.vit_log_amplitude_clip <= 0:
                raise ValueError('vit_log_amplitude_clip must be positive or None')


# Existing optimizer/training config untouched.
@dataclass(frozen=True)
class TrainConfig:
    optimizer: str = 'adam'  # adam, sr, spring
    lr: float = 0.003
    iterations: int = 1000
    chains: int = 64
    sweeps: int = 12
    warmup: int = 200
    seed: int = 42
    sr_damping: float = 0.01
    sr_backend: str = 'original'
    spring_mu: float = 0.9
    spring_diag_shift: float | None = None  # None -> sr_damping
    spring_solver: str = 'parameter_cg'  # or sample_space_cg
    rank1_sampling: bool = False
    rank1_recompute_every: int = 128
    rank1_fallback: bool = True
    rank1_condition_threshold: float = 1e8
    rank1_ratio_floor: float = 1e-12
    rank1_report_fallback: bool = True
    sr_maxiter: int = 40
    sr_tol: float = 1e-3
    log_every: int = 20
    eval_every: int = 100
    n_samples: int = 1
    sweeps_per_replica: int | None = None
    clip_grad_norm: float = 10.0
    lr_schedule: str = 'constant'
    lr_final: float | None = None
    lr_decay_start: int = 0
    lr_decay_end: int | None = None
    lr_step_size: int = 1000
    lr_gamma: float = 0.5
    checkpoint_every: int = 100

    def __post_init__(self):
        if self.optimizer not in ('adam','sr','spring'):
            raise ValueError('optimizer must be adam, sr or spring')
        if not 0 <= self.spring_mu < 1:
            raise ValueError('spring_mu must satisfy 0 <= mu < 1')
        if self.spring_diag_shift is not None and self.spring_diag_shift <= 0:
            raise ValueError('spring_diag_shift must be positive')
        if self.spring_solver not in ('parameter_cg','sample_space_cg'):
            raise ValueError('Unsupported spring_solver')
        if self.sr_damping <= 0 or self.sr_maxiter < 1 or self.sr_tol <= 0:
            raise ValueError('Invalid SR/SPRING solver controls')
        if self.rank1_recompute_every < 0 or self.rank1_condition_threshold <= 1 or self.rank1_ratio_floor < 0:
            raise ValueError('Invalid rank1 sampler controls')
        if self.sr_backend not in ('original','linearized'):
            raise ValueError('sr_backend must be original or linearized')
        if self.chains < 2 or self.iterations < 1 or self.sweeps < 1 or self.n_samples < 1:
            raise ValueError('Invalid training chains/iterations/sweeps/samples')
        if self.sweeps_per_replica is not None and self.sweeps_per_replica < 1:
            raise ValueError('sweeps_per_replica must be >=1 or None')
        if self.clip_grad_norm <= 0 or min(self.log_every,self.eval_every,self.checkpoint_every) < 1:
            raise ValueError('Invalid clip/log/eval/checkpoint controls')
        if self.lr <= 0 or self.lr_schedule not in ('constant','cosine','step'):
            raise ValueError('Invalid learning rate schedule')
        if self.lr_decay_start < 0:
            raise ValueError('lr_decay_start must be nonnegative')
        if self.lr_schedule in ('cosine','step'):
            if self.lr_final is not None and not (0 < self.lr_final <= self.lr):
                raise ValueError('lr_final must be positive and <=lr')
            if self.lr_decay_end is not None and self.lr_decay_end <= self.lr_decay_start:
                raise ValueError('lr_decay_end must exceed lr_decay_start')
        if self.lr_schedule == 'cosine' and (self.lr_final is None or self.lr_decay_end is None):
            raise ValueError('Cosine schedule requires lr_final and lr_decay_end')
        if self.lr_schedule == 'step' and (self.lr_step_size < 1 or not 0 < self.lr_gamma < 1):
            raise ValueError('Invalid step schedule')


@dataclass(frozen=True)
class EvaluationConfig:
    method: str = 'mc'
    chains: int = 256
    samples: int = 32
    warmup: int = 50
    sweeps: int = 8
    replicates: int = 3
    zoom_last_steps: int = 2500
    mc_backend: str = 'original'
    mc_bond_chunk_size: int = 16

    def __post_init__(self):
        if self.method != 'mc' or self.mc_backend not in ('original','occupied'):
            raise ValueError('Invalid evaluation method/backend')
        if self.mc_bond_chunk_size < 1 or min(self.chains,self.samples,self.warmup,self.sweeps,self.replicates) < 1:
            raise ValueError('Invalid evaluation configuration')
        if self.replicates < 2 or self.zoom_last_steps < 1:
            raise ValueError('At least 2 replicates and zoom_last_steps >=1 required')
