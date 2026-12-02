from __future__ import annotations
from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path
from typing import Literal
import jax
import jax.numpy as jnp
import numpy as np
from .adam import adam_step, clip_grads, init_adam
from .evaluation import evaluate_span
from .hamiltonians import make_hamiltonian_spec
from .lattice import normalize_shape, num_sites
from .models import (
    ModelSpec,
    apply_model,
    independent_ffn_num_heads,
    rbm_num_heads,
    select_rbm_heads,
    replace_rbm_heads,
    init_model,
    replace_independent_ffn_heads,
    select_independent_ffn_heads,
)
from .nes import vmc_surrogate_loss
from .references import get_reference_energies
from .sampler import initialize_valid_bundles, make_bundle_sampler
from .sr import sr_precondition_gradient, _tree_to_real_vector
from .sr_linearized import linearized_sr_precondition_gradient
from .spring import (
    initial_spring_state,
    spring_state_is_compatible,
    spring_precondition_gradient,
)
from .variance import energy_matrix_from_bundles
SamplerChoice = Literal["auto", "generic", "toric"]
GenericMoveChoice = Literal["auto", "single_flip", "pair_flip"]

@dataclass

class TrainConfig:
    shape: tuple[int, ...] = (4, 4)
    hamiltonian: Literal[
        "tfim",
        "heisenberg",
        "toric_code",
        "toric",
    ] = "tfim"
    k: int = 2
    J: float = 1.0
    g: float = 1.0
    Je: float | None = None
    Jm: float | None = None
    pbc: bool = True
    magnetization: int | None = None
    # Ansatz. Keep this as str so local experimental models do not require
    # editing TrainConfig whenever they are added to models.py.
    model: str = "ffn"
    hidden: tuple[int, ...] = (64, 64)
    ffn_activation: Literal["tanh", "split_tanh"] = "tanh"
    rbm_hidden: int = 32
    channels: tuple[int, ...] = (16, 16)
    kernel_size: int = 3
    cnn_ffn_pool_shape: tuple[int, int] = (2, 2)
    vit_patch_size: int = 2
    vit_d_model: int = 64
    vit_num_layers: int = 2
    vit_num_heads: int = 4
    vit_mlp_ratio: int = 2
    vit_use_positional_embeddings: bool = True
    vit_log_amplitude_clip: float = 20.0
    # PsiFormer-inspired signed wavefunctions for the Heisenberg model.
    psiformer_d_model: int = 64
    psiformer_num_layers: int = 2
    psiformer_num_heads: int = 4
    psiformer_mlp_ratio: int = 2
    psiformer_use_positional_embeddings: bool = True
    psiformer_use_relative_attention_bias: bool = True
    psiformer_use_spatial_readout: bool = True
    psiformer_marshall_sign: bool = False
    psiformer_output_mode: Literal["signed_log", "linear"] = "signed_log"
    psiformer_log_amplitude_clip: float = 15.0
    init_scale: float = 0.05
    # Optional toric-RBM-biasinit fields. They are only passed to ModelSpec if
    # the local models.py contains matching dataclass fields.
    toric_visible_bias_scale: float = 0.12
    toric_hidden_bias_scale: float = 0.10
    toric_weight_scale: float = 0.03
    dtype: str = "float32"
    # Stochastic exact-NES determinant sampling; no determinant jitter.
    steps: int = 1000
    lr: float = 2e-3
    n_chains: int = 64
    n_samples: int = 8
    sweep_steps: int | None = None
    burn_in: int | None = None
    grad_clip: float | None = 10.0
    # Sampler implementation.
    #
    # auto:
    #   toric code -> toric-specific sampler
    #   TFIM -> generic single-spin sampler
    #   fixed-magnetization Heisenberg -> generic pair-flip sampler
    #
    # generic:
    #   model-independent single-spin or pair-flip sampler. For the toric code
    #   this gives random full-Hilbert-space initialization and no star/loop
    #   proposals, reproducing the old generic sampler behavior.
    #
    # toric:
    #   toric-specific flux-free initialization and star/loop/single-edge
    #   proposal mixture.
    sampler: SamplerChoice = "auto"
    generic_move_type: GenericMoveChoice = "auto"
    # Det-weighted bundle sampler only; Ritz q(sigma) sampler is unchanged.
    rank1_sampling: bool = False
    rank1_recompute_every: int = 128  # 0 disables scheduled rebuilds
    rank1_fallback: bool = True
    rank1_condition_threshold: float = 1.0e8  # ||A||_F * ||A^{-1}||_F
    rank1_ratio_floor: float = 1.0e-12
    rank1_report_fallback: bool = True
    # Original local-energy path retained and selectable.
    vectorized_local_energy: bool = True
    local_energy_chunk_size: int = 128  # max connected configs per bundle/FFN call
    eval_vectorized_local_energy: bool = True
    eval_local_energy_chunk_size: int = 2048  # for Ritz Hpsi

    # Optimizer.
    optimizer: Literal["adam", "sr", "spring"] = "adam"
    sr_backend: Literal["matrix_free", "linearized"] = "matrix_free"
    sr_diag_shift: float = 1e-3
    sr_cg_iters: int = 50
    sr_cg_tol: float = 1e-6
    spring_mu: float = 0.9
    spring_diag_shift: float | None = None  # None inherits sr_diag_shift
    spring_solver: Literal["parameter_cg", "sample_space_cg"] = "parameter_cg"
    # Optional head-restricted Adam/SR for independent_ffn, progressive_ffn, or rbm.
    # None trains all heads jointly. A tuple such as (2, 3) freezes every
    # other head. Adam moments or the SR metric are constructed ONLY for the
    # selected heads, while the NES determinant still contains all k heads.
    trainable_heads: tuple[int, ...] | None = None
    # Learning-rate routine.
    lr_schedule: Literal[
        "constant",
        "cosine",
        "linear",
        "inverse_sqrt",
        "step_decay",
    ] = "constant"
    lr_final_factor: float = 0.1
    lr_decay_factor: float = 0.5
    lr_decay_every: int = 1000
    lr_warmup_steps: int = 0
    # Parameters used only by sampler='toric'.
    toric_loop_prob: float = 0.10
    toric_single_flip_prob: float = 0.0
    toric_cover_sectors: bool = True
    # Evaluation/logging.
    print_every: int = 100
    eval_exact_if_sites_leq: int = 16
    eval_samples: int = 32
    eval_chains: int = 128
    # Optional externally verified low-energy eigenvalues; bypasses repeated ED/Lanczos.
    reference_override: tuple[float, ...] | None = None
    reference: Literal[
        "auto",
        "netket",
        "ed",
        "own_ed",
        "toric",
        "analytic",
        "none",
    ] = "auto"
    own_ed_max_sites: int = 14
    netket_max_states: int = 2_000_000
    jitter: float = 1e-6
    energy_eval_method: Literal[
        "nes_matrix",
        "ritz",
        "both",
        "none",
    ] = "nes_matrix"
    # NES S12 variance logging. This is computed from the local-energy matrix,
    # not from the Ritz energies.
    log_variance: bool = True
    variance_every: int | None = None
    seed: int = 0
    progressive_rank: int = 8
    progressive_lateral_scale: float = 0.1

    def __post_init__(self):
        self.shape = normalize_shape(self.shape)
        self.hidden = tuple(self.hidden)
        self.channels = tuple(self.channels)
        self.cnn_ffn_pool_shape = tuple(self.cnn_ffn_pool_shape)
        if self.trainable_heads is not None:
            self.trainable_heads = tuple(int(i) for i in self.trainable_heads)
        toric = str(self.hamiltonian).lower() in (
            "toric",
            "tc",
            "toric_code",
        )
        n_move_sites = (
            2 * num_sites(self.shape)
            if toric
            else num_sites(self.shape)
        )
        if self.sweep_steps is None:
            self.sweep_steps = max(1, n_move_sites)
        if self.burn_in is None:
            self.burn_in = 10 * max(1, n_move_sites)
        if self.reference_override is not None:
            self.reference_override = tuple(float(v) for v in self.reference_override)
            if len(self.reference_override) != self.k or not np.all(
                np.isfinite(self.reference_override)
            ):
                raise ValueError("reference_override must have k finite energies")
        if self.variance_every is None:
            self.variance_every = self.print_every
        if self.model == "psiformer":
            from .psiformer import _check as _check_psiformer
            if self.hamiltonian != "heisenberg":
                raise ValueError("model='psiformer' currently supports heisenberg only.")
            if self.psiformer_marshall_sign and self.J <= 0:
                raise ValueError("Marshall sign prior requires antiferromagnetic J > 0.")
            _check_psiformer(
                self.shape, k=self.k, d_model=self.psiformer_d_model,
                num_layers=self.psiformer_num_layers,
                num_heads=self.psiformer_num_heads,
                mlp_ratio=self.psiformer_mlp_ratio, pbc=self.pbc,
                marshall_sign=self.psiformer_marshall_sign,
                dtype=self.dtype, output_mode=self.psiformer_output_mode,
                log_amplitude_clip=self.psiformer_log_amplitude_clip,
            )
        if self.model == "vit" and len(self.shape) != 2:
            raise ValueError(
                "model='vit' requires a 2D shape, for example shape=(4, 4)."
            )
        if self.model == "cnn_pool_ffn" and len(self.shape) != 2:
            raise ValueError(
                "model='cnn_pool_ffn' requires a 2D shape."
            )
        if (
            len(self.cnn_ffn_pool_shape) != 2
            or min(self.cnn_ffn_pool_shape) < 1
        ):
            raise ValueError(
                "cnn_ffn_pool_shape must contain two positive integers."
            )
        if self.ffn_activation not in ("tanh", "split_tanh"):
            raise ValueError(
                "ffn_activation must be either 'tanh' or 'split_tanh'."
            )
        if self.model == "progressive_ffn" and (
            self.progressive_rank < 1 or self.progressive_lateral_scale < 0
        ):
            raise ValueError("Invalid progressive adapter settings")
        if self.optimizer not in ("adam", "sr", "spring"):
            raise ValueError("optimizer must be 'adam', 'sr', or 'spring'.")
        if self.sr_backend not in ("matrix_free", "linearized"):
            raise ValueError("sr_backend must be 'matrix_free' or 'linearized'.")
        if not 0.0 <= self.spring_mu < 1.0:
            raise ValueError("spring_mu must satisfy 0 <= mu < 1.")
        if self.spring_diag_shift is not None and self.spring_diag_shift <= 0:
            raise ValueError("spring_diag_shift must be positive when set.")
        if self.spring_solver not in ("parameter_cg", "sample_space_cg"):
            raise ValueError("Unknown SPRING solver.")
        if self.trainable_heads is not None:
            if self.model not in ("independent_ffn", "progressive_ffn", "rbm", "frozen_shared_plus_new_ffn"):
                raise ValueError(
                    "trainable_heads requires independent_ffn, progressive_ffn, or rbm."
                )
            if self.model == "frozen_shared_plus_new_ffn" and self.trainable_heads != (self.k - 1,):
                raise ValueError("Hybrid model trains only the new (last) head in separate stage")
            # Both Adam and SR support head-restricted optimization.
            if not self.trainable_heads:
                raise ValueError("trainable_heads must contain at least one head.")
            if len(set(self.trainable_heads)) != len(self.trainable_heads):
                raise ValueError("trainable_heads must not contain duplicates.")
            if min(self.trainable_heads) < 0 or max(self.trainable_heads) >= self.k:
                raise ValueError(
                    f"trainable_heads={self.trainable_heads} is invalid for k={self.k}."
                )
        if self.sampler not in ("auto", "generic", "toric"):
            raise ValueError(
                "sampler must be one of: 'auto', 'generic', 'toric'."
            )
        if self.generic_move_type not in (
            "auto",
            "single_flip",
            "pair_flip",
        ):
            raise ValueError(
                "generic_move_type must be one of: 'auto', "
                "'single_flip', 'pair_flip'."
            )
        if self.sampler == "toric" and not toric:
            raise ValueError(
                "sampler='toric' is only valid for the toric-code Hamiltonian."
            )
        if toric and self.generic_move_type == "pair_flip":
            raise ValueError(
                "The toric code should use generic_move_type='single_flip' "
                "when sampler='generic'."
            )
        if not (0.0 <= self.toric_loop_prob <= 1.0):
            raise ValueError("toric_loop_prob must lie in [0, 1].")
        if not (0.0 <= self.toric_single_flip_prob <= 1.0):
            raise ValueError("toric_single_flip_prob must lie in [0, 1].")
        if self.toric_loop_prob + self.toric_single_flip_prob > 1.0:
            raise ValueError(
                "toric_loop_prob + toric_single_flip_prob must be <= 1; "
                "the remaining probability is used for star moves."
            )
        if self.lr_decay_every <= 0:
            raise ValueError("lr_decay_every must be positive.")
        if self.rank1_recompute_every < 0:
            raise ValueError("rank1_recompute_every must be >= 0")
        if self.rank1_condition_threshold <= 1.0 or self.rank1_ratio_floor < 0:
            raise ValueError("invalid rank1 fallback thresholds")
        if self.local_energy_chunk_size < 0 or self.eval_local_energy_chunk_size < 0:
            raise ValueError("local-energy chunk sizes must be >= 0")
        if self.sr_diag_shift <= 0.0:
            raise ValueError("sr_diag_shift must be positive.")
        if self.energy_eval_method not in (
            "nes_matrix",
            "ritz",
            "both",
            "none",
        ):
            raise ValueError(
                "energy_eval_method must be one of: "
                "nes_matrix, ritz, both, none."
            )

def resolve_sampler_config(cfg: TrainConfig, hspec) -> tuple[str, str]:
    """Resolve sampler implementation independently of the Hamiltonian."""
    if cfg.sampler == "auto":
        sampler_kind = "toric" if hspec.name == "toric_code" else "generic"
    else:
        sampler_kind = cfg.sampler
    if sampler_kind == "toric":
        if hspec.name != "toric_code":
            raise ValueError(
                "The toric sampler can only be used with the toric-code "
                "Hamiltonian."
            )
        return "toric", "single_flip"
    if cfg.generic_move_type == "auto":
        generic_move_type = (
            "pair_flip"
            if hspec.magnetization is not None
            else "single_flip"
        )
    else:
        generic_move_type = cfg.generic_move_type
    if hspec.name == "toric_code" and generic_move_type != "single_flip":
        raise ValueError(
            "The generic toric-code sampler must use single_flip moves."
        )
    return "generic", generic_move_type

def make_apply_fun(mspec: ModelSpec):
    return lambda params, spins: apply_model(params, spins, mspec)

def _model_spec_from_config(cfg: TrainConfig, hspec) -> ModelSpec:
    kwargs = dict(
        model=cfg.model,
        shape=cfg.shape,
        k=cfg.k,
        hidden=cfg.hidden,
        ffn_activation=cfg.ffn_activation,
        progressive_rank=cfg.progressive_rank,
        progressive_lateral_scale=cfg.progressive_lateral_scale,
        rbm_hidden=cfg.rbm_hidden,
        channels=cfg.channels,
        kernel_size=cfg.kernel_size,
        cnn_ffn_pool_shape=cfg.cnn_ffn_pool_shape,
        vit_patch_size=cfg.vit_patch_size,
        vit_d_model=cfg.vit_d_model,
        vit_num_layers=cfg.vit_num_layers,
        vit_num_heads=cfg.vit_num_heads,
        vit_mlp_ratio=cfg.vit_mlp_ratio,
        vit_use_positional_embeddings=cfg.vit_use_positional_embeddings,
        vit_log_amplitude_clip=cfg.vit_log_amplitude_clip,
        psiformer_d_model=cfg.psiformer_d_model,
        psiformer_num_layers=cfg.psiformer_num_layers,
        psiformer_num_heads=cfg.psiformer_num_heads,
        psiformer_mlp_ratio=cfg.psiformer_mlp_ratio,
        psiformer_use_positional_embeddings=cfg.psiformer_use_positional_embeddings,
        psiformer_use_relative_attention_bias=cfg.psiformer_use_relative_attention_bias,
        psiformer_use_spatial_readout=cfg.psiformer_use_spatial_readout,
        psiformer_marshall_sign=cfg.psiformer_marshall_sign,
        psiformer_pbc=cfg.pbc,
        psiformer_output_mode=cfg.psiformer_output_mode,
        psiformer_log_amplitude_clip=cfg.psiformer_log_amplitude_clip,
        scale=cfg.init_scale,
        n_sites=hspec.N,
        input_channels=hspec.model_input_channels,
        dtype=cfg.dtype,
        toric_visible_bias_scale=cfg.toric_visible_bias_scale,
        toric_hidden_bias_scale=cfg.toric_hidden_bias_scale,
        toric_weight_scale=cfg.toric_weight_scale,
    )
    allowed = {field.name for field in fields(ModelSpec)}
    return ModelSpec(**{name: value for name, value in kwargs.items() if name in allowed})

def learning_rate_at_step(cfg: TrainConfig, step: int) -> float:
    """Learning-rate routine used by both Adam and SR."""
    if cfg.steps <= 0:
        progress = 1.0
    else:
        progress = min(max(float(step) / float(cfg.steps), 0.0), 1.0)
    if cfg.lr_schedule == "constant":
        lr = cfg.lr
    elif cfg.lr_schedule == "cosine":
        lr_final = cfg.lr * cfg.lr_final_factor
        lr = lr_final + 0.5 * (cfg.lr - lr_final) * (
            1.0 + np.cos(np.pi * progress)
        )
    elif cfg.lr_schedule == "linear":
        lr_final = cfg.lr * cfg.lr_final_factor
        lr = cfg.lr + progress * (lr_final - cfg.lr)
    elif cfg.lr_schedule == "inverse_sqrt":
        lr = cfg.lr / np.sqrt(
            1.0 + step / float(cfg.lr_decay_every)
        )
    elif cfg.lr_schedule == "step_decay":
        lr = cfg.lr * (
            cfg.lr_decay_factor ** (step // cfg.lr_decay_every)
        )
    else:
        raise ValueError(f"unknown lr_schedule {cfg.lr_schedule}")
    if cfg.lr_warmup_steps and step < cfg.lr_warmup_steps:
        lr *= float(step + 1) / float(cfg.lr_warmup_steps)
    return float(lr)

def _format_float(value, precision: int = 6) -> str:
    """Format a scalar diagnostic while preserving nan/inf visibly."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isnan(value):
        return "nan"
    if np.isposinf(value):
        return "inf"
    if np.isneginf(value):
        return "-inf"
    return f"{value:.{precision}g}"

def _format_float_list(values, precision: int = 8) -> str:
    """Format a numerical sequence on one line."""
    if values is None:
        return "None"
    return "[" + ", ".join(
        _format_float(value, precision) for value in values
    ) + "]"

def print_training_record(rec: dict) -> None:
    """Print the main training diagnostics."""
    parts = [
        f"step={int(rec['step']):5d}",
        f"optimizer={rec['optimizer']}",
    ]
    if rec.get("trainable_heads") is not None:
        parts.append(f"heads={rec['trainable_heads']}")
    parts.extend([
        f"sampler={rec.get('sampler_kind')}",
        f"lr={_format_float(rec.get('lr'))}",
        f"energies={_format_float_list(rec.get('energies'))}",
        f"loss_sum={_format_float(rec.get('loss_sum'), 10)}",
        f"train_energy={_format_float(rec.get('train_energy_estimator'), 10)}",
        f"grad_norm={_format_float(rec.get('grad_norm'))}",
    ])
    if rec.get("optimizer") in ("sr", "spring"):
        parts.extend(
            [
                f"sr_update_norm={_format_float(rec.get('sr_update_norm'))}",
                f"sr_residual_norm={_format_float(rec.get('sr_residual_norm'))}",
            ]
        )
    if "state_energy_variances" in rec:
        parts.extend(
            [
                "variances="
                f"{_format_float_list(rec['state_energy_variances'])}",
                "variance_sum="
                f"{_format_float(rec.get('state_energy_variance_sum'), 10)}",
            ]
        )
    if "state_energy_std_errors" in rec:
        parts.append(
            "variance_std_errors="
            f"{_format_float_list(rec['state_energy_std_errors'])}"
        )
    parts.extend(
        [
            "eval_accept="
            f"{_format_float(rec.get('energy_matrix_sampler_accept_rate'))}",
            f"sampler_accept={_format_float(rec.get('sampler_accept_rate'))}",
            f"invalid={_format_float(rec.get('invalid_bundle_fraction'))}",
            f"cond={_format_float(rec.get('condition_number_S'))}",
        ]
    )
    if rec.get("rank1_sampling"):
        n_fb = rec.get("rank1_fallback_moves", 0.0)
        if n_fb:
            parts.append(f"rank1_fallbacks={_format_float(n_fb)}")
        n_rebuild = rec.get("rank1_periodic_rebuilds", 0.0)
        if n_rebuild:
            parts.append(f"rank1_rebuilds={_format_float(n_rebuild)}")
    if rec.get("trace_error") is not None:
        parts.append(
            f"trace_error={_format_float(rec['trace_error'], 10)}"
        )
    print(" | ".join(parts))

def _num_heads_for_trainable_model(params, model: str) -> int:
    if model == "frozen_shared_plus_new_ffn":
        return int(params["frozen_shared"]["layers"][-1]["b"].shape[0]) + 1
    return rbm_num_heads(params) if model == "rbm" else independent_ffn_num_heads(params)


def _select_trainable_model_heads(params, model: str, indices):
    if model == "frozen_shared_plus_new_ffn":
        return params["new_head"]
    if model == "rbm":
        return select_rbm_heads(params, indices)
    return select_independent_ffn_heads(params, indices)


def _replace_trainable_model_heads(params, active, model: str, indices):
    if model == "frozen_shared_plus_new_ffn":
        return {"frozen_shared": params["frozen_shared"], "new_head": active}
    if model == "rbm":
        return replace_rbm_heads(params, active, indices)
    return replace_independent_ffn_heads(params, active, indices)


def train(
    cfg: TrainConfig,
    initial_params=None,
    start_step: int = 0,
    end_step: int | None = None,
    return_state: bool = False,
    initial_state: dict | None = None,
):
    cfg.__post_init__()
    hspec = make_hamiltonian_spec(
        name=cfg.hamiltonian,
        shape=cfg.shape,
        J=cfg.J,
        g=cfg.g,
        pbc=cfg.pbc,
        magnetization=cfg.magnetization,
        Je=cfg.Je,
        Jm=cfg.Jm,
    )
    sampler_kind, generic_move_type = resolve_sampler_config(cfg, hspec)
    sampler_move_type = (
        "toric" if sampler_kind == "toric" else generic_move_type
    )
    bonds = jnp.asarray(hspec.bonds_np)
    mspec = _model_spec_from_config(cfg, hspec)
    apply_fun = make_apply_fun(mspec)
    if initial_state is not None and initial_params is not None:
        raise ValueError(
            "Pass either initial_state or initial_params, not both."
        )
    restored_state = initial_state is not None
    if initial_state is None:
        # Preserve the historical fresh-run PRNG layout exactly.
        key = jax.random.PRNGKey(cfg.seed)
        key, key_params, key_init, key_eval_init = jax.random.split(key, 4)
        params = (
            init_model(key_params, mspec)
            if initial_params is None
            else initial_params
        )
        if cfg.optimizer == "adam":
            # Restrict Adam's moment arrays to trainable heads as well.
            adam_params = (
                params if cfg.trainable_heads is None
                else _select_trainable_model_heads(params, cfg.model, cfg.trainable_heads)
            )
            opt = init_adam(adam_params)
        else:
            opt = None
        bundles, _ = initialize_valid_bundles(
            apply_fun=apply_fun,
            params=params,
            key=key_init,
            n_chains=cfg.n_chains,
            k=cfg.k,
            shape=cfg.shape,
            move_type=sampler_move_type,
            n_sites=hspec.N,
            toric_cover_sectors=cfg.toric_cover_sectors,
            sampler_kind=sampler_kind,
        )
        eval_bundles, _ = initialize_valid_bundles(
            apply_fun=apply_fun,
            params=params,
            key=key_eval_init,
            n_chains=cfg.eval_chains,
            k=cfg.k,
            shape=cfg.shape,
            move_type=sampler_move_type,
            n_sites=hspec.N,
            toric_cover_sectors=cfg.toric_cover_sectors,
            sampler_kind=sampler_kind,
        )
        sampler_warmed_up = False
        eval_sampler_warmed_up = False
        step_already_evaluated = False
        restored_last_metrics = {}
    else:
        state_step = int(initial_state.get("step", start_step))
        if state_step != int(start_step):
            raise ValueError(
                f"initial_state step={state_step} does not match "
                f"start_step={start_step}."
            )
        if "params" not in initial_state:
            raise ValueError("initial_state must contain 'params'.")
        params = initial_state["params"]
        opt = initial_state.get("opt")
        if cfg.optimizer == "adam" and opt is None:
            # Legacy checkpoint or a transition from SR into Adam.
            # Adam's optimizer state must match the selected parameter tree.
            adam_params = (
                params if cfg.trainable_heads is None
                else _select_trainable_model_heads(params, cfg.model, cfg.trainable_heads)
            )
            opt = init_adam(adam_params)
        if cfg.optimizer == "adam" and opt is not None:
            # Optimizer moments belong to the selected parameter coordinates.
            # Even same-shaped heads must not inherit another head's moments.
            previous_selection = initial_state.get("optimizer_trainable_heads", "unknown")
            previous_model = initial_state.get("optimizer_model", cfg.model)
            target_selection = (None if cfg.trainable_heads is None
                                else tuple(cfg.trainable_heads))
            if (previous_model != cfg.model
                    or (previous_selection == "unknown" and target_selection is not None)
                    or (previous_selection != "unknown" and
                        (None if previous_selection is None else tuple(previous_selection))
                        != target_selection)):
                active = (params if target_selection is None else
                          _select_trainable_model_heads(params, cfg.model, target_selection))
                opt = init_adam(active)
        key = initial_state.get("key")
        if key is None:
            # Legacy fallback only. New checkpoints always save the key.
            key = jax.random.fold_in(
                jax.random.PRNGKey(cfg.seed),
                int(start_step),
            )
        else:
            key = jnp.asarray(key)
        bundles = initial_state.get("bundles")
        if bundles is None:
            key, key_init = jax.random.split(key)
            bundles, _ = initialize_valid_bundles(
                apply_fun=apply_fun,
                params=params,
                key=key_init,
                n_chains=cfg.n_chains,
                k=cfg.k,
                shape=cfg.shape,
                move_type=sampler_move_type,
                n_sites=hspec.N,
                toric_cover_sectors=cfg.toric_cover_sectors,
                sampler_kind=sampler_kind,
            )
            sampler_warmed_up = False
        else:
            bundles = jnp.asarray(bundles)
            sampler_warmed_up = bool(
                initial_state.get("sampler_warmed_up", True)
            )
        eval_bundles = initial_state.get("eval_bundles")
        if eval_bundles is None:
            key, key_eval_init = jax.random.split(key)
            eval_bundles, _ = initialize_valid_bundles(
                apply_fun=apply_fun,
                params=params,
                key=key_eval_init,
                n_chains=cfg.eval_chains,
                k=cfg.k,
                shape=cfg.shape,
                move_type=sampler_move_type,
                n_sites=hspec.N,
                toric_cover_sectors=cfg.toric_cover_sectors,
                sampler_kind=sampler_kind,
            )
            eval_sampler_warmed_up = False
        else:
            eval_bundles = jnp.asarray(eval_bundles)
            eval_sampler_warmed_up = bool(
                initial_state.get("eval_sampler_warmed_up", True)
            )
        step_already_evaluated = bool(
            initial_state.get("step_already_evaluated", False)
        )
        restored_last_metrics = dict(
            initial_state.get("last_metrics", {})
        )
    if cfg.trainable_heads is not None:
        n_param_heads = _num_heads_for_trainable_model(params, cfg.model)
        if n_param_heads != cfg.k:
            raise ValueError(
                f"selected multihead parameter tree contains {n_param_heads} heads, "
                f"but cfg.k={cfg.k}."
            )

    if cfg.optimizer == "spring":
        # Keep the history vector in `opt`: existing checkpoint.py will save it
        # exactly as it saves Adam moments. Reset when coordinates change.
        active_params = (params if cfg.trainable_heads is None else
            _select_trainable_model_heads(params, cfg.model, cfg.trainable_heads))
        spring_shift = (cfg.sr_diag_shift if cfg.spring_diag_shift is None
                        else cfg.spring_diag_shift)
        if not spring_state_is_compatible(
            opt, active_params, model=cfg.model,
            trainable_heads=cfg.trainable_heads,
            mu=cfg.spring_mu, solver=cfg.spring_solver,
            diag_shift=spring_shift,
        ):
            opt = initial_spring_state(
                active_params, model=cfg.model,
                trainable_heads=cfg.trainable_heads,
                mu=cfg.spring_mu, solver=cfg.spring_solver,
                diag_shift=spring_shift,
            )

    sample_fn = make_bundle_sampler(
        apply_fun=apply_fun,
        shape=cfg.shape,
        k=cfg.k,
        move_type=sampler_move_type,
        n_chains=cfg.n_chains,
        n_samples=cfg.n_samples,
        sweep_steps=cfg.sweep_steps,
        burn_in=cfg.burn_in,
        n_sites=hspec.N,
        toric_loop_prob=cfg.toric_loop_prob,
        toric_single_flip_prob=cfg.toric_single_flip_prob,
        sampler_kind=sampler_kind,
        rank1_sampling=cfg.rank1_sampling,
        rank1_recompute_every=cfg.rank1_recompute_every,
        rank1_fallback=cfg.rank1_fallback,
        rank1_condition_threshold=cfg.rank1_condition_threshold,
        rank1_ratio_floor=cfg.rank1_ratio_floor,
        rank1_report_fallback=cfg.rank1_report_fallback,
    )
    eval_sample_fn = make_bundle_sampler(
        apply_fun=apply_fun,
        shape=cfg.shape,
        k=cfg.k,
        move_type=sampler_move_type,
        n_chains=cfg.eval_chains,
        n_samples=cfg.eval_samples,
        sweep_steps=cfg.sweep_steps,
        burn_in=cfg.burn_in,
        n_sites=hspec.N,
        toric_loop_prob=cfg.toric_loop_prob,
        toric_single_flip_prob=cfg.toric_single_flip_prob,
        sampler_kind=sampler_kind,
        rank1_sampling=cfg.rank1_sampling,
        rank1_recompute_every=cfg.rank1_recompute_every,
        rank1_fallback=cfg.rank1_fallback,
        rank1_condition_threshold=cfg.rank1_condition_threshold,
        rank1_ratio_floor=cfg.rank1_ratio_floor,
        rank1_report_fallback=cfg.rank1_report_fallback,
    )
    first_train_sampler_call = True
    first_eval_sampler_call = True
    if cfg.trainable_heads is None:
        # Preserve the old joint-Adam update exactly for existing experiments.
        @jax.jit
        def train_step_adam(params, opt, samples, lr_t):
            def loss_fn(p):
                return vmc_surrogate_loss(
                    apply_fun, p, samples, hspec, bonds,
                    vectorized=cfg.vectorized_local_energy,
                    chunk_size=cfg.local_energy_chunk_size,
                )
            (loss, energy), grads = jax.value_and_grad(
                loss_fn, has_aux=True,
            )(params)
            grads, grad_norm = clip_grads(grads, cfg.grad_clip)
            params, opt = adam_step(params, grads, opt, lr_t)
            return params, opt, loss, energy, grad_norm
    else:
        adam_head_indices = tuple(cfg.trainable_heads)
        @jax.jit
        def train_step_adam(params, opt, samples, lr_t):
            # Differentiate and optimize only the chosen head(s). The frozen
            # heads still participate in every full K-state NES determinant.
            active_params = _select_trainable_model_heads(
                params, cfg.model, adam_head_indices,
            )
            frozen_base = jax.tree_util.tree_map(
                jax.lax.stop_gradient, params,
            )
            def loss_fn(active):
                full_params = _replace_trainable_model_heads(
                    frozen_base, active, cfg.model, adam_head_indices,
                )
                return vmc_surrogate_loss(
                    apply_fun, full_params, samples, hspec, bonds,
                    vectorized=cfg.vectorized_local_energy,
                    chunk_size=cfg.local_energy_chunk_size,
                )
            (loss, energy), grads = jax.value_and_grad(
                loss_fn, has_aux=True,
            )(active_params)
            grads, grad_norm = clip_grads(grads, cfg.grad_clip)
            new_active, opt = adam_step(active_params, grads, opt, lr_t)
            new_params = _replace_trainable_model_heads(
                params, new_active, cfg.model, adam_head_indices,
            )
            return new_params, opt, loss, energy, grad_norm
    sr_precond = (
        sr_precondition_gradient if cfg.sr_backend == "matrix_free"
        else linearized_sr_precondition_gradient
    )
    if cfg.trainable_heads is None:
        # Historical joint-SR path. Keep this unchanged so runs without
        # staged head selection preserve their previous trajectory.
        @jax.jit
        def train_step_sr(params, samples, lr_t):
            def loss_fn(p):
                return vmc_surrogate_loss(
                    apply_fun,
                    p,
                    samples,
                    hspec,
                    bonds,
                    vectorized=cfg.vectorized_local_energy,
                    chunk_size=cfg.local_energy_chunk_size,
                )
            (loss, energy), grads = jax.value_and_grad(
                loss_fn,
                has_aux=True,
            )(params)
            update, sr_info = sr_precond(
                apply_fun,
                params,
                samples,
                grads,
                diag_shift=cfg.sr_diag_shift,
                cg_iters=cfg.sr_cg_iters,
                cg_tol=cfg.sr_cg_tol,
            )
            update, _ = clip_grads(update, cfg.grad_clip)
            params = jax.tree_util.tree_map(
                lambda p, u: p - lr_t * u,
                params,
                update,
            )
            return (
                params,
                loss,
                energy,
                sr_info.grad_norm,
                sr_info.update_norm,
                sr_info.residual_norm,
            )
    else:
        active_head_indices = tuple(cfg.trainable_heads)
        @jax.jit
        def train_step_sr(params, samples, lr_t):
            # Only active_params are differentiable and only they enter the
            # SR/QGT coordinate vector. Frozen heads remain present in every
            # full k-head NES determinant evaluation.
            active_params = _select_trainable_model_heads(
                params, cfg.model, active_head_indices,
            )
            frozen_base = jax.tree_util.tree_map(
                jax.lax.stop_gradient,
                params,
            )
            def full_params_from_active(active):
                return _replace_trainable_model_heads(
                    frozen_base, active, cfg.model, active_head_indices,
                )
            def active_apply_fun(active, spins):
                return apply_fun(
                    full_params_from_active(active),
                    spins,
                )
            def loss_fn(active):
                return vmc_surrogate_loss(
                    apply_fun,
                    full_params_from_active(active),
                    samples,
                    hspec,
                    bonds,
                    vectorized=cfg.vectorized_local_energy,
                    chunk_size=cfg.local_energy_chunk_size,
                )
            (loss, energy), grads = jax.value_and_grad(
                loss_fn,
                has_aux=True,
            )(active_params)
            update, sr_info = sr_precond(
                active_apply_fun,
                active_params,
                samples,
                grads,
                diag_shift=cfg.sr_diag_shift,
                cg_iters=cfg.sr_cg_iters,
                cg_tol=cfg.sr_cg_tol,
            )
            update, _ = clip_grads(update, cfg.grad_clip)
            new_active_params = jax.tree_util.tree_map(
                lambda p, u: p - lr_t * u,
                active_params,
                update,
            )
            params = _replace_trainable_model_heads(
                params, new_active_params, cfg.model, active_head_indices,
            )
            return (
                params,
                loss,
                energy,
                sr_info.grad_norm,
                sr_info.update_norm,
                sr_info.residual_norm,
            )
    if cfg.optimizer == "spring":
        # Works with ALL models and with head-restricted training, including
        # frozen_shared_plus_new_ffn. Only the chosen parameters enter the QGT;
        # other heads still contribute to every physical determinant.
        sample_solver = cfg.spring_solver == "sample_space_cg"
        spring_shift = (cfg.sr_diag_shift if cfg.spring_diag_shift is None
                        else cfg.spring_diag_shift)
        @jax.jit
        def train_step_spring(params, previous_direction, samples, lr_t):
            if cfg.trainable_heads is None:
                active = params
                def restore(a):
                    return a
            else:
                active = _select_trainable_model_heads(
                    params, cfg.model, cfg.trainable_heads,
                )
                frozen = jax.tree_util.tree_map(jax.lax.stop_gradient, params)
                def restore(a):
                    return _replace_trainable_model_heads(
                        frozen, a, cfg.model, cfg.trainable_heads,
                    )

            def active_apply(a, spins):
                return apply_fun(restore(a), spins)

            def loss_fn(a):
                return vmc_surrogate_loss(
                    apply_fun, restore(a), samples, hspec, bonds,
                    vectorized=cfg.vectorized_local_energy,
                    chunk_size=cfg.local_energy_chunk_size,
                    return_local_energies=sample_solver,
                )

            (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(active)
            if sample_solver:
                energy, sampled_local_energies = aux
            else:
                energy, sampled_local_energies = aux, None
            update, info = spring_precondition_gradient(
                active_apply, active, samples, grads, previous_direction,
                mu=cfg.spring_mu,
                diag_shift=spring_shift,
                cg_iters=cfg.sr_cg_iters, cg_tol=cfg.sr_cg_tol,
                solver=cfg.spring_solver, local_energies=sampled_local_energies,
            )
            update, _ = clip_grads(update, cfg.grad_clip)
            applied_direction = _tree_to_real_vector(update)
            new_active = jax.tree_util.tree_map(
                lambda a, v: a - lr_t*v, active, update,
            )
            return (restore(new_active), applied_direction, loss, energy,
                    info.grad_norm, info.update_norm, info.residual_norm)

    if cfg.reference_override is not None:
        reference = np.asarray(cfg.reference_override, dtype=np.float64)
        reference_source = "externally_verified_reference_override"
    else:
        reference, reference_source = get_reference_energies(
            hspec,
            cfg.k,
            prefer=cfg.reference,
            own_ed_max_sites=cfg.own_ed_max_sites,
            netket_max_states=cfg.netket_max_states,
        )
    if reference is not None:
        reference = np.asarray(reference, dtype=np.float64)
    history = []

    def _restored_metric(name, default=np.nan):
        value = restored_last_metrics.get(name, default)
        try:
            return float(value)
        except (TypeError, ValueError):
            return default
    last_train_energy = _restored_metric("train_energy")
    last_accept = _restored_metric("accept_rate")
    last_grad_norm = _restored_metric("grad_norm")
    last_invalid_fraction = _restored_metric("invalid_fraction")
    last_star_accept = _restored_metric("star_accept_rate")
    last_loop_accept = _restored_metric("loop_accept_rate")
    last_single_accept = _restored_metric("single_flip_accept_rate")
    last_pair_accept = _restored_metric("pair_flip_accept_rate")
    last_star_fraction = _restored_metric("star_move_fraction")
    last_loop_fraction = _restored_metric("loop_move_fraction")
    last_single_fraction = _restored_metric("single_flip_move_fraction")
    last_pair_fraction = _restored_metric("pair_flip_move_fraction")
    last_lr = _restored_metric("lr")
    last_sr_update_norm = _restored_metric("sr_update_norm")
    last_sr_residual_norm = _restored_metric("sr_residual_norm")
    last_rank1_fallback_moves = _restored_metric("rank1_fallback_moves", 0.0)
    last_rank1_periodic_rebuilds = _restored_metric("rank1_periodic_rebuilds", 0.0)
    last_rank1_condition_alerts = _restored_metric("rank1_condition_alerts", 0.0)
    last_rank1_nonfinite_ratio_alerts = _restored_metric("rank1_nonfinite_ratio_alerts", 0.0)
    last_rank1_small_ratio_alerts = _restored_metric("rank1_small_ratio_alerts", 0.0)
    last_rank1_inverse_alerts = _restored_metric("rank1_inverse_alerts", 0.0)

    final_step = cfg.steps if end_step is None else int(end_step)
    final_step = min(final_step, int(cfg.steps))
    if start_step < 0 or final_step < start_step:
        raise ValueError(
            f"Invalid training interval start_step={start_step}, "
            f"final_step={final_step}."
        )
    for step in range(int(start_step), final_step + 1):
        # `end_step` may only be a checkpoint boundary. Do not force an
        # evaluation just because a segment ends, otherwise checkpointing
        # changes the random stream and therefore the stochastic trajectory.
        do_print = (step % cfg.print_every == 0) or (step == int(cfg.steps))
        do_variance = bool(cfg.log_variance) and (
            (step % int(cfg.variance_every) == 0)
            or (step == int(cfg.steps))
        )
        # A resumed boundary may already have been evaluated by the previous
        # segment. Do not evaluate it twice.
        if (
            restored_state
            and step == int(start_step)
            and step_already_evaluated
        ):
            do_print = False
            do_variance = False
        if do_print:
            energies = None
            cond_S = np.nan
            eval_stats = {}
            ritz_energies = None
            ritz_cond_S = np.nan
            ritz_eval_stats = None
            matrix_stats = None
            matrix_sampler_stats = None
            need_matrix_eval = (
                cfg.energy_eval_method in ("nes_matrix", "both")
                or do_variance
            )
            if need_matrix_eval:
                key, key_eval = jax.random.split(key)
                eval_kwargs = {}
                if first_eval_sampler_call and eval_sampler_warmed_up:
                    eval_kwargs["warmup_steps"] = 0
                (
                    eval_samples_bundles,
                    eval_bundles,
                    matrix_sampler_stats,
                ) = eval_sample_fn(
                    params,
                    key_eval,
                    eval_bundles,
                    **eval_kwargs,
                )
                first_eval_sampler_call = False
                eval_sampler_warmed_up = True
                matrix_stats = energy_matrix_from_bundles(
                    apply_fun,
                    params,
                    eval_samples_bundles,
                    hspec,
                    bonds,
                    compute_variance=do_variance,
                    vectorized=cfg.vectorized_local_energy,
                    chunk_size=cfg.local_energy_chunk_size,
                )
                matrix_energies = np.asarray(
                    matrix_stats["energy_matrix_eigvals"],
                    dtype=np.float64,
                )
            if cfg.energy_eval_method in ("ritz", "both"):
                key, key_ritz = jax.random.split(key)
                (
                    ritz_energies,
                    ritz_cond_S,
                    ritz_eval_stats,
                ) = evaluate_span(
                    apply_fun,
                    params,
                    hspec,
                    bonds,
                    key_ritz,
                    exact_if_sites_leq=cfg.eval_exact_if_sites_leq,
                    eval_samples=cfg.eval_samples,
                    eval_chains=cfg.eval_chains,
                    jitter=cfg.jitter,
                    sweep_steps=cfg.sweep_steps,
                    burn_in=cfg.burn_in,
                    toric_loop_prob=cfg.toric_loop_prob,
                    toric_single_flip_prob=cfg.toric_single_flip_prob,
                    sampler_kind=sampler_kind,
                    generic_move_type=generic_move_type,
                    vectorized=cfg.eval_vectorized_local_energy,
                    chunk_size=cfg.eval_local_energy_chunk_size,
                )
                ritz_energies = np.asarray(
                    ritz_energies,
                    dtype=np.float64,
                )
            if cfg.energy_eval_method == "nes_matrix":
                energies = matrix_energies
                cond_S = float(
                    matrix_stats.get(
                        "energy_matrix_eigvec_cond",
                        np.nan,
                    )
                )
                eval_stats = {
                    "method": "sampled_nes_energy_matrix",
                    "accept_rate": float(
                        matrix_sampler_stats["accept_rate"]
                    ),
                    "n_energy_matrix_samples": int(
                        matrix_stats["n_energy_matrix_samples"]
                    ),
                    "eigvals_imag": matrix_stats.get(
                        "energy_matrix_eigvals_imag"
                    ),
                    "sampler_kind": sampler_kind,
                    "generic_move_type": generic_move_type,
                }
            elif cfg.energy_eval_method == "both":
                energies = matrix_energies
                cond_S = float(
                    matrix_stats.get(
                        "energy_matrix_eigvec_cond",
                        np.nan,
                    )
                )
                eval_stats = {
                    "method": "sampled_nes_energy_matrix",
                    "accept_rate": float(
                        matrix_sampler_stats["accept_rate"]
                    ),
                    "n_energy_matrix_samples": int(
                        matrix_stats["n_energy_matrix_samples"]
                    ),
                    "eigvals_imag": matrix_stats.get(
                        "energy_matrix_eigvals_imag"
                    ),
                    "ritz_energies": [
                        float(value) for value in ritz_energies
                    ],
                    "ritz_condition_number_S": float(ritz_cond_S),
                    "ritz_eval": ritz_eval_stats,
                    "sampler_kind": sampler_kind,
                    "generic_move_type": generic_move_type,
                }
            elif cfg.energy_eval_method == "ritz":
                energies = ritz_energies
                cond_S = float(ritz_cond_S)
                eval_stats = ritz_eval_stats
            elif cfg.energy_eval_method == "none":
                energies = np.asarray(
                    [last_train_energy],
                    dtype=np.float64,
                )
                cond_S = np.nan
                eval_stats = {
                    "method": "none",
                    "sampler_kind": sampler_kind,
                    "generic_move_type": generic_move_type,
                }
            else:
                raise ValueError(
                    f"unknown energy_eval_method {cfg.energy_eval_method}"
                )
            loss_sum = float(np.sum(energies))
            if reference is not None:
                exact = [float(value) for value in reference]
                abs_errors = [
                    float(abs(value - target))
                    for value, target in zip(energies, reference)
                ]
                trace_error = float(
                    abs(
                        np.sum(energies[: len(reference)])
                        - np.sum(reference)
                    )
                )
            else:
                exact = abs_errors = trace_error = None
            rec = {
                "step": int(step),
                "optimizer": cfg.optimizer,
                "sr_backend": ("linearized" if cfg.optimizer == "spring"
                               else cfg.sr_backend),
                "spring_mu": cfg.spring_mu if cfg.optimizer == "spring" else None,
                "spring_solver": cfg.spring_solver if cfg.optimizer == "spring" else None,
                "progressive_rank": cfg.progressive_rank if cfg.model == "progressive_ffn" else None,
                "progressive_lateral_scale": cfg.progressive_lateral_scale if cfg.model == "progressive_ffn" else None,
                "trainable_heads": (
                    None
                    if cfg.trainable_heads is None
                    else [int(i) for i in cfg.trainable_heads]
                ),
                "sampler": cfg.sampler,
                "sampler_kind": sampler_kind,
                "generic_move_type": generic_move_type,
                "lr": float(last_lr),
                "energy_eval_method": cfg.energy_eval_method,
                "loss_sum": loss_sum,
                "train_energy_estimator": float(last_train_energy),
                "energies": [float(value) for value in energies],
                "reference": exact,
                "reference_source": reference_source,
                "abs_errors": abs_errors,
                "trace_error": trace_error,
                "condition_number_S": float(cond_S),
                "sampler_accept_rate": float(last_accept),
                "sampler_star_accept_rate": float(last_star_accept),
                "sampler_loop_accept_rate": float(last_loop_accept),
                "sampler_single_flip_accept_rate": float(
                    last_single_accept
                ),
                "sampler_pair_flip_accept_rate": float(last_pair_accept),
                "sampler_star_move_fraction": float(last_star_fraction),
                "sampler_loop_move_fraction": float(last_loop_fraction),
                "sampler_single_flip_move_fraction": float(
                    last_single_fraction
                ),
                "sampler_pair_flip_move_fraction": float(last_pair_fraction),
                "invalid_bundle_fraction": float(last_invalid_fraction),
                "rank1_sampling": bool(cfg.rank1_sampling),
                "vectorized_local_energy": bool(cfg.vectorized_local_energy),
                "rank1_fallback_moves": float(last_rank1_fallback_moves),
                "rank1_periodic_rebuilds": float(last_rank1_periodic_rebuilds),
                "rank1_condition_alerts": float(last_rank1_condition_alerts),
                "rank1_nonfinite_ratio_alerts": float(last_rank1_nonfinite_ratio_alerts),
                "rank1_small_ratio_alerts": float(last_rank1_small_ratio_alerts),
                "rank1_inverse_alerts": float(last_rank1_inverse_alerts),

                "grad_norm": float(last_grad_norm),
                "sr_update_norm": float(last_sr_update_norm),
                "sr_residual_norm": float(last_sr_residual_norm),
                "eval": eval_stats,
            }
            if matrix_stats is not None:
                rec.update(
                    {
                        "energy_matrix_eigvals": matrix_stats[
                            "energy_matrix_eigvals"
                        ],
                        "energy_matrix_mean": matrix_stats[
                            "energy_matrix_mean"
                        ],
                        "energy_matrix_eigvals_imag": matrix_stats.get(
                            "energy_matrix_eigvals_imag"
                        ),
                        "n_energy_matrix_samples": matrix_stats[
                            "n_energy_matrix_samples"
                        ],
                        "energy_matrix_sampler_accept_rate": float(
                            matrix_sampler_stats["accept_rate"]
                        ),
                    }
                )
                if do_variance:
                    state_variances = [
                        float(value)
                        for value in matrix_stats[
                            "state_energy_variances"
                        ]
                    ]
                    state_std_errors = [
                        float(value)
                        for value in matrix_stats[
                            "state_energy_std_errors"
                        ]
                    ]
                    rec.update(
                        {
                            "state_energy_variances": state_variances,
                            "state_energy_variance_sum": float(
                                np.sum(state_variances)
                            ),
                            "state_energy_std_errors": state_std_errors,
                            "n_variance_samples": int(
                                matrix_stats["n_variance_samples"]
                            ),
                            "variance_eval": matrix_stats,
                        }
                    )
            history.append(rec)
            print_training_record(rec)
        if step < final_step:
            lr_t = learning_rate_at_step(cfg, step)
            key, key_sample = jax.random.split(key)
            sample_kwargs = {}
            if first_train_sampler_call and sampler_warmed_up:
                # Restored persistent chains are already past their one-time
                # warm-up. Do not burn them again at checkpoint boundaries.
                sample_kwargs["warmup_steps"] = 0
            samples, bundles, stats = sample_fn(
                params,
                key_sample,
                bundles,
                **sample_kwargs,
            )
            first_train_sampler_call = False
            sampler_warmed_up = True
            if cfg.optimizer == "adam":
                params, opt, loss, energy, grad_norm = train_step_adam(
                    params,
                    opt,
                    samples,
                    lr_t,
                )
                last_sr_update_norm = np.nan
                last_sr_residual_norm = np.nan
            elif cfg.optimizer == "sr":
                (
                    params,
                    loss,
                    energy,
                    grad_norm,
                    sr_update_norm,
                    sr_residual_norm,
                ) = train_step_sr(params, samples, lr_t)
                last_sr_update_norm = float(sr_update_norm)
                last_sr_residual_norm = float(sr_residual_norm)
            elif cfg.optimizer == "spring":
                (
                    params, applied_direction, loss, energy,
                    grad_norm, sr_update_norm, sr_residual_norm,
                ) = train_step_spring(
                    params, opt["previous_direction"], samples, lr_t,
                )
                opt = {**opt, "previous_direction": applied_direction}
                last_sr_update_norm = float(sr_update_norm)
                last_sr_residual_norm = float(sr_residual_norm)
            else:
                raise ValueError(f"Unknown optimizer: {cfg.optimizer}")
            last_lr = float(lr_t)
            last_train_energy = float(energy)
            last_accept = float(stats["accept_rate"])
            last_star_accept = float(
                stats.get("star_accept_rate", np.nan)
            )
            last_loop_accept = float(
                stats.get("loop_accept_rate", np.nan)
            )
            last_single_accept = float(
                stats.get("single_flip_accept_rate", np.nan)
            )
            last_pair_accept = float(
                stats.get("pair_flip_accept_rate", np.nan)
            )
            last_star_fraction = float(
                stats.get("star_move_fraction", np.nan)
            )
            last_loop_fraction = float(
                stats.get("loop_move_fraction", np.nan)
            )
            last_single_fraction = float(
                stats.get("single_flip_move_fraction", np.nan)
            )
            last_pair_fraction = float(
                stats.get("pair_flip_move_fraction", np.nan)
            )
            last_invalid_fraction = float(
                stats["invalid_final_fraction"]
            )
            last_rank1_fallback_moves = float(stats.get("rank1_fallback_moves", 0.0))
            last_rank1_periodic_rebuilds = float(stats.get("rank1_periodic_rebuilds", 0.0))
            last_rank1_condition_alerts = float(stats.get("rank1_condition_alerts", 0.0))
            last_rank1_nonfinite_ratio_alerts = float(stats.get("rank1_nonfinite_ratio_alerts", 0.0))
            last_rank1_small_ratio_alerts = float(stats.get("rank1_small_ratio_alerts", 0.0))
            last_rank1_inverse_alerts = float(stats.get("rank1_inverse_alerts", 0.0))

            last_grad_norm = float(grad_norm)
    state = {
        "params": params,
        "opt": opt,
        "optimizer_model": cfg.model,
        "optimizer_trainable_heads": (None if cfg.trainable_heads is None
                                      else tuple(cfg.trainable_heads)),
        "step": int(final_step),
        "key": key,
        "bundles": bundles,
        "eval_bundles": eval_bundles,
        "sampler_warmed_up": bool(sampler_warmed_up),
        "eval_sampler_warmed_up": bool(eval_sampler_warmed_up),
        "step_already_evaluated": bool(
            (final_step % cfg.print_every == 0)
            or (final_step == int(cfg.steps))
        ),
        "last_metrics": {
            "train_energy": float(last_train_energy),
            "accept_rate": float(last_accept),
            "grad_norm": float(last_grad_norm),
            "invalid_fraction": float(last_invalid_fraction),
            "rank1_fallback_moves": float(last_rank1_fallback_moves),
            "rank1_periodic_rebuilds": float(last_rank1_periodic_rebuilds),
            "rank1_condition_alerts": float(last_rank1_condition_alerts),
            "rank1_nonfinite_ratio_alerts": float(last_rank1_nonfinite_ratio_alerts),
            "rank1_small_ratio_alerts": float(last_rank1_small_ratio_alerts),
            "rank1_inverse_alerts": float(last_rank1_inverse_alerts),

            "star_accept_rate": float(last_star_accept),
            "loop_accept_rate": float(last_loop_accept),
            "single_flip_accept_rate": float(last_single_accept),
            "pair_flip_accept_rate": float(last_pair_accept),
            "star_move_fraction": float(last_star_fraction),
            "loop_move_fraction": float(last_loop_fraction),
            "single_flip_move_fraction": float(last_single_fraction),
            "pair_flip_move_fraction": float(last_pair_fraction),
            "lr": float(last_lr),
            "sr_update_norm": float(last_sr_update_norm),
            "sr_residual_norm": float(last_sr_residual_norm),
        },
    }
    if return_state:
        return params, history, state
    return params, history

def save_history(
    history,
    path: str | Path,
    cfg: TrainConfig,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "config": asdict(cfg),
                "history": history,
            },
            indent=2,
        )
    )
    return path

def load_history(path: str | Path):
    return json.loads(Path(path).read_text())
