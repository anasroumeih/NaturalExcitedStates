from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .train import load_history


def _load(path: str | Path) -> dict:
    """Load a saved training-history JSON file."""
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def _compact_config(config: dict) -> dict:
    """
    Return only the configuration parameters relevant to the selected
    Hamiltonian, architecture, optimizer, and learning-rate schedule.
    """
    compact = {}
    def add(*names: str) -> None:
        for name in names:
            if name in config:
                compact[name] = config[name]
    # ------------------------------------------------------------
    # Physical system
    # ------------------------------------------------------------
    add(
        "shape",
        "hamiltonian",
        "k",
        "pbc",
    )
    hamiltonian = str(config.get("hamiltonian", "")).lower()
    if hamiltonian == "tfim":
        add(
            "J",
            "g",
        )
    elif hamiltonian == "heisenberg":
        add(
            "J",
            "magnetization",
        )
    elif hamiltonian in ("toric", "tc", "toric_code"):
        add(
            "Je",
            "Jm",
        )
    # ------------------------------------------------------------
    # Selected architecture
    # ------------------------------------------------------------
    add(
        "model",
        "init_scale",
        "dtype",
    )
    model = str(config.get("model", "")).lower()
    if model == "ffn":
        add("hidden")
    elif model == "rbm":
        add("rbm_hidden")
    elif model in ("toric_rbm", "toric_rbm_biasinit"):
        add(
            "rbm_hidden",
            "toric_visible_bias_scale",
            "toric_hidden_bias_scale",
            "toric_weight_scale",
        )
    elif model == "cnn":
        add(
            "channels",
            "kernel_size",
        )
    elif model == "vit":
        add(
            "vit_patch_size",
            "vit_d_model",
            "vit_num_layers",
            "vit_num_heads",
            "vit_mlp_ratio",
            "vit_use_positional_embeddings",
            "vit_log_amplitude_clip",
        )
    # ------------------------------------------------------------
    # Training and sampling
    # ------------------------------------------------------------
    add(
        "steps",
        "n_chains",
        "n_samples",
        "sweep_steps",
        "burn_in",
        "grad_clip",
        "rank1_sampling", "rank1_recompute_every", "rank1_fallback",
        "rank1_condition_threshold", "rank1_ratio_floor", "rank1_report_fallback",
        "vectorized_local_energy", "local_energy_chunk_size",
        "eval_vectorized_local_energy", "eval_local_energy_chunk_size",
    )
    # ------------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------------
    add(
        "optimizer",
        "lr",
    )
    optimizer = str(config.get("optimizer", "")).lower()
    if optimizer == "sr":
        add(
            "sr_diag_shift",
            "sr_cg_iters",
            "sr_cg_tol",
        )
    # ------------------------------------------------------------
    # Learning-rate schedule
    # ------------------------------------------------------------
    add(
        "lr_schedule",
        "lr_warmup_steps",
    )
    schedule = str(config.get("lr_schedule", "")).lower()
    if schedule in ("cosine", "linear"):
        add("lr_final_factor")
    elif schedule == "inverse_sqrt":
        add("lr_decay_every")
    elif schedule == "step_decay":
        add(
            "lr_decay_factor",
            "lr_decay_every",
        )
    # ------------------------------------------------------------
    # Toric-code sampler
    # ------------------------------------------------------------
    if hamiltonian in ("toric", "tc", "toric_code"):
        add(
            "toric_loop_prob",
            "toric_single_flip_prob",
            "toric_cover_sectors",
        )
    # ------------------------------------------------------------
    # Evaluation and logging
    # ------------------------------------------------------------
    add(
        "print_every",
        "energy_eval_method",
        "eval_chains",
        "eval_samples",
        "reference",
        "log_variance",
        "variance_every",
        "seed",
    )
    return compact


def plot_history(
    path: str | Path,
    *,
    zoom_path: str | Path | None = None,
    auto_zoom: bool = True,
    zoom_ratio_threshold: float = 4.0,
    zoom_padding_fraction: float = 0.20,
    zoom_min_padding: float = 0.4,
    late_fraction: float = 0.25,
    xlim: tuple[float, float] | None = None,
):
    """Plot NES energies and optionally save an automatic zoomed view.
    The normal full-range plot is always returned exactly as before. If
    ``zoom_path`` is supplied and the full y-range is much larger than the
    late-training/reference-energy range, a second zoomed plot is generated
    and saved automatically.
    The interesting zoom window uses the reference energies together with the
    central 90% of energies from the final ``late_fraction`` of training. This
    makes the zoom robust to isolated spikes while still showing the levels
    that matter near convergence.
    """
    data = _load(path)
    history = data["history"]
    if not history:
        raise ValueError(f"No history records found in {path}")
    steps = np.asarray(
        [record["step"] for record in history],
        dtype=int,
    )
    max_k = max(
        len(record["energies"])
        for record in history
    )
    energies = np.full(
        (len(history), max_k),
        np.nan,
        dtype=float,
    )
    for row, record in enumerate(history):
        values = record["energies"]
        energies[row, : len(values)] = values
    reference = history[-1].get("reference")
    if reference is not None:
        reference = np.asarray(reference, dtype=float)
        reference = reference[np.isfinite(reference)]
    def draw_energy_plot(title_suffix: str = ""):
        fig_local, ax_local = plt.subplots(figsize=(7, 4.5))
        for state_index in range(max_k):
            ax_local.plot(
                steps,
                energies[:, state_index],
                marker="o",
                label=f"NES E{state_index}",
            )
        if reference is not None:
            for state_index, energy in enumerate(reference):
                ax_local.axhline(
                    energy,
                    linestyle="--",
                    linewidth=1,
                    label=f"ref E{state_index}",
                )
        ax_local.set_xlabel("optimization step")
        ax_local.set_ylabel("energy")
        ax_local.set_title(f"{Path(path).name}{title_suffix}")
        ax_local.grid(True, alpha=0.3)
        ax_local.legend()
        if xlim is not None:
            ax_local.set_xlim(*xlim)
        fig_local.tight_layout()
        return fig_local, ax_local
    # Always make the ordinary plot with the complete y-range.
    fig, ax = draw_energy_plot()
    make_zoom = False
    zoom_limits = None
    if auto_zoom and zoom_path is not None:
        finite_all = energies[np.isfinite(energies)]
        if reference is not None and reference.size:
            finite_for_full_span = np.concatenate([finite_all, reference])
        else:
            finite_for_full_span = finite_all
        if finite_for_full_span.size >= 2:
            full_min = float(np.min(finite_for_full_span))
            full_max = float(np.max(finite_for_full_span))
            full_span = full_max - full_min
            late_fraction = min(max(float(late_fraction), 0.0), 1.0)
            late_count = max(1, int(np.ceil(late_fraction * len(history))))
            late_values = energies[-late_count:]
            late_values = late_values[np.isfinite(late_values)]
            interesting_values = []
            # Ignore isolated late-training spikes when estimating the window.
            if late_values.size >= 5:
                q_low, q_high = np.quantile(late_values, [0.05, 0.95])
                interesting_values.extend([float(q_low), float(q_high)])
            elif late_values.size:
                interesting_values.extend(
                    [float(np.min(late_values)), float(np.max(late_values))]
                )
            # Always keep all known reference levels inside the zoom.
            if reference is not None and reference.size:
                interesting_values.extend(
                    [float(np.min(reference)), float(np.max(reference))]
                )
            if interesting_values:
                interesting_min = min(interesting_values)
                interesting_max = max(interesting_values)
                interesting_span = interesting_max - interesting_min
                # Handles exactly degenerate references such as toric code.
                scale_for_padding = max(
                    interesting_span,
                    2.0 * float(zoom_min_padding),
                )
                padding = max(
                    float(zoom_min_padding),
                    float(zoom_padding_fraction) * scale_for_padding,
                )
                zoom_min = interesting_min - padding
                zoom_max = interesting_max + padding
                zoom_span = zoom_max - zoom_min
                if (
                    np.isfinite(full_span)
                    and np.isfinite(zoom_span)
                    and zoom_span > 0.0
                    and full_span / zoom_span >= float(zoom_ratio_threshold)
                ):
                    make_zoom = True
                    zoom_limits = (zoom_min, zoom_max)
    if make_zoom:
        fig_zoom, ax_zoom = draw_energy_plot(" — zoomed")
        ax_zoom.set_ylim(*zoom_limits)
        fig_zoom.tight_layout()
        zoom_path = Path(zoom_path)
        zoom_path.parent.mkdir(parents=True, exist_ok=True)
        fig_zoom.savefig(zoom_path, dpi=200, bbox_inches="tight")
        plt.close(fig_zoom)
    elif zoom_path is not None:
        # Do not leave a stale zoom image from an earlier version of the run.
        zoom_path = Path(zoom_path)
        if zoom_path.exists():
            zoom_path.unlink()
    return fig, ax


def plot_diagnostics(path: str | Path):
    """Plot conditioning, acceptance, and reference-error diagnostics."""
    data = _load(path)
    history = data["history"]
    steps = np.asarray(
        [record["step"] for record in history],
        dtype=int,
    )
    condition_numbers = np.asarray(
        [
            record.get("condition_number_S", np.nan)
            for record in history
        ],
        dtype=float,
    )
    acceptance_rates = np.asarray(
        [
            record.get("sampler_accept_rate", np.nan)
            for record in history
        ],
        dtype=float,
    )
    evaluation_acceptance_rates = np.asarray(
        [
            record.get(
                "energy_matrix_sampler_accept_rate",
                np.nan,
            )
            for record in history
        ],
        dtype=float,
    )
    trace_errors = np.asarray(
        [
            (
                record.get("trace_error", np.nan)
                if record.get("trace_error") is not None
                else np.nan
            )
            for record in history
        ],
        dtype=float,
    )
    # ------------------------------------------------------------
    # Conditioning
    # ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    finite_condition = np.isfinite(condition_numbers)
    if np.any(finite_condition):
        ax.plot(
            steps[finite_condition],
            condition_numbers[finite_condition],
            marker="o",
            label="condition number",
        )
        positive_condition = (
            condition_numbers[finite_condition] > 0
        )
        if np.all(positive_condition):
            ax.set_yscale("log")
    ax.set_xlabel("optimization step")
    ax.set_ylabel("condition number")
    ax.set_title("Energy-matrix conditioning")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    # ------------------------------------------------------------
    # Sampling and reference diagnostics
    # ------------------------------------------------------------
    fig2, ax2 = plt.subplots(figsize=(7, 4.5))
    if np.any(np.isfinite(acceptance_rates)):
        ax2.plot(
            steps,
            acceptance_rates,
            marker="o",
            label="training sampler acceptance",
        )
    if np.any(np.isfinite(evaluation_acceptance_rates)):
        ax2.plot(
            steps,
            evaluation_acceptance_rates,
            marker="o",
            label="evaluation sampler acceptance",
        )
    if np.any(np.isfinite(trace_errors)):
        ax2.plot(
            steps,
            trace_errors,
            marker="o",
            label="trace error",
        )
    ax2.set_xlabel("optimization step")
    ax2.set_title("Sampling and reference diagnostics")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    fig2.tight_layout()
    return (fig, ax), (fig2, ax2)


def print_final(path: str | Path) -> None:
    """Print a compact summary of the final logged training record."""
    data = _load(path)
    final = data["history"][-1]
    variances = final.get("state_energy_variances")
    variance_sum = final.get("state_energy_variance_sum")
    # Compatibility with files saved before variance_sum was added.
    if variance_sum is None and variances is not None:
        variance_sum = float(np.sum(variances))
    print("File:")
    print(f"  {path}")
    print("\nConfig:")
    compact_config = _compact_config(data["config"])
    for key, value in compact_config.items():
        print(f"  {key:<32} {value}")
    print("\nFinal results:")
    print(
        f"  {'Final NES energies:':<32} "
        f"{final.get('energies')}"
    )
    print(
        f"  {'Reference:':<32} "
        f"{final.get('reference')}"
    )
    print(
        f"  {'Reference source:':<32} "
        f"{final.get('reference_source')}"
    )
    print(
        f"  {'Abs errors:':<32} "
        f"{final.get('abs_errors')}"
    )
    print(
        f"  {'Trace error:':<32} "
        f"{final.get('trace_error')}"
    )
    print("\nVariance:")
    print(
        f"  {'State energy variances:':<32} "
        f"{variances}"
    )
    print(
        f"  {'Variance sum:':<32} "
        f"{variance_sum}"
    )
    print(
        f"  {'Variance std. errors:':<32} "
        f"{final.get('state_energy_std_errors')}"
    )
    print(
        f"  {'Variance samples:':<32} "
        f"{final.get('n_variance_samples')}"
    )
    print("\nDiagnostics:")
    print(
        f"  {'Condition number:':<32} "
        f"{final.get('condition_number_S')}"
    )
    print(
        f"  {'Training acceptance:':<32} "
        f"{final.get('sampler_accept_rate')}"
    )
    print(
        f"  {'Evaluation acceptance:':<32} "
        f"{final.get('energy_matrix_sampler_accept_rate')}"
    )
    print(
        f"  {'Invalid bundles:':<32} "
        f"{final.get('invalid_bundle_fraction')}"
    )
    print(
        f"  {'Gradient norm:':<32} "
        f"{final.get('grad_norm')}"
    )
    if final.get("optimizer") == "sr":
        print(
            f"  {'SR update norm:':<32} "
            f"{final.get('sr_update_norm')}"
        )
        print(
            f"  {'SR residual norm:':<32} "
            f"{final.get('sr_residual_norm')}"
        )


def plot_variance(
    save_path: str | Path,
    *,
    log_scale: bool = False,
):
    """Plot the state-energy variances recorded during training."""
    history = load_history(save_path)["history"]
    variance_records = [
        record
        for record in history
        if "state_energy_variances" in record
    ]
    if not variance_records:
        raise ValueError(
            "No state_energy_variances were found in the saved history. "
            "Run training with log_variance=True."
        )
    steps = np.asarray(
        [record["step"] for record in variance_records],
        dtype=int,
    )
    variance_values = np.asarray(
        [
            record["state_energy_variances"]
            for record in variance_records
        ],
        dtype=float,
    )
    if variance_values.ndim != 2:
        raise ValueError(
            "Expected state_energy_variances to have shape "
            "(number_of_logs, k)."
        )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for state_index in range(variance_values.shape[1]):
        ax.plot(
            steps,
            variance_values[:, state_index],
            marker="o",
            label=f"state {state_index}",
        )
    if log_scale:
        positive_values = variance_values[
            np.isfinite(variance_values)
            & (variance_values > 0)
        ]
        if positive_values.size > 0:
            ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("energy variance")
    ax.set_title("Energy variance during training")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig, ax
