"""Reusable training diagnostics for bosonic NES experiments."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .schedules import learning_rate_at

COLORS = ("tab:blue", "tab:orange", "tab:green", "tab:red",
          "tab:purple", "tab:brown", "tab:pink", "tab:gray")


def _val(row, field):
    try:
        return float(row[field])
    except (KeyError, ValueError, TypeError):
        return float('nan')


def draw_training_plots(rows, *, output_dir, system, network, training, evaluation, history_rows=None):
    """Draw complete energies, zoom, S conditioning, SR schedule, gap SEM."""
    if not rows:
        return
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    steps = np.asarray([int(r['step']) for r in rows])
    k = network.k
    title = f'{system.lx}x{system.ly}, N={system.particles}, K={k} — MC Ritz NES'

    def draw_energies(subset, filename, *, zoomed):
        x = np.asarray([int(r['step']) for r in subset])
        fig, ax = plt.subplots(figsize=(10, 6))
        values = []
        for i in range(k):
            y = np.asarray([_val(r, f'E{i}_ritz') for r in subset])
            ax.plot(x, y, '-o', linewidth=1.6, markersize=3.5,
                    color=COLORS[i % len(COLORS)], label=f'MC Ritz E{i}')
            values.extend(y[np.isfinite(y)])
        if zoomed and values:
            lo, hi = min(values), max(values)
            extra = max(.01, (hi-lo)*.09)
            ax.set_ylim(lo-extra, hi+extra)
            last = int(x[-1])
            ax.set_xlim(max(0, last-evaluation.zoom_last_steps),
                        max(1, last+1))
        ax.set(xlabel='training step', ylabel='Ritz energy / t',
               title=title + (' (zoom)' if zoomed else ''))
        ax.grid(alpha=.3)
        ax.legend(ncol=2, fontsize=8)
        fig.tight_layout()
        fig.savefig(outdir / filename, dpi=180)
        plt.close(fig)

    draw_energies(rows, 'training_curves.png', zoomed=False)
    last = int(steps[-1])
    subset = [r for r in rows if int(r['step']) >= max(0, last-evaluation.zoom_last_steps)]
    draw_energies(subset or rows[-1:], 'training_curves_zoom.png', zoomed=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(steps, [_val(r, 'condition_S') for r in rows], '-o', markersize=3)
    ax.set(xlabel='training step', ylabel='condition number of overlap S',
           title=f'{system.lx}x{system.ly}: Ritz overlap conditioning')
    ax.set_yscale('log')
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(outdir / 'overlap_condition.png', dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    grid = np.linspace(0, training.iterations, min(501, training.iterations+1))
    ax.plot(grid, [learning_rate_at(round(x), training) for x in grid])
    if training.lr_schedule == 'cosine':
        ax.axvline(training.lr_decay_start, ls='--', color='gray')
        ax.axvline(training.lr_decay_end, ls=':', color='gray')
    ax.set(xlabel='training step', ylabel='learning rate',
           title=f'{training.lr_schedule.capitalize()} {training.optimizer.upper()} schedule')
    ax.set_yscale('log')
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(outdir / 'sr_learning_rate.png', dpi=180)
    plt.close(fig)

    if k >= 4:
        fig, ax = plt.subplots(figsize=(9, 5))
        for field, errfield, label, color in (
            ('triplet_spread', 'triplet_spread_sem', 'E2 - E0 (triplet spread)', 'tab:blue'),
            ('gap_to_fourth', 'gap_to_fourth_sem', 'E3 - E2 (fourth-state gap)', 'tab:orange'),
        ):
            y = np.asarray([_val(r, field) for r in rows])
            errors = np.asarray([_val(r, errfield) for r in rows])
            ax.errorbar(steps, y, yerr=errors, fmt='o-', capsize=2,
                        markersize=3, color=color, label=label)
        ax.axhline(0, color='gray', lw=.8)
        ax.set(xlabel='training step', ylabel='MC energy difference / t',
               title='Low-energy gaps (between-replicate SEM)')
        ax.grid(alpha=.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(outdir / 'gap_convergence.png', dpi=180)
        plt.close(fig)

    # Compare sampled NES trace with the sum of the four Ritz energies. They
    # are different MC estimators and may differ at finite sampling.
    if history_rows:
        hx = np.array([int(r['step']) for r in history_rows])
        hy = np.array([_val(r, 'sampled_trace_real') for r in history_rows])
        rx = np.array([int(r['step']) for r in rows])
        sums = np.array([sum(_val(r, f'E{i}_ritz') for i in range(k)) for r in rows])
        fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        axes[0].plot(hx, hy, '-', lw=1.3, label='Sampled NES trace (real part)')
        axes[0].plot(rx, sums, 'o-', ms=3, lw=1.3, label='Sum of MC Ritz levels')
        axes[0].set(ylabel='Total energy / t',
                    title='Optimization trace vs MC Ritz sum (different estimators)')
        axes[0].legend(fontsize=9)
        axes[0].grid(alpha=0.3)
        if k >= 4:
            for field, errfield, label in (
                ('triplet_spread', 'triplet_spread_sem', 'E2−E0'),
                ('gap_to_fourth', 'gap_to_fourth_sem', 'E3−E2'),
            ):
                axes[1].errorbar(rx, [_val(r,field) for r in rows],
                                 yerr=[_val(r,errfield) for r in rows],
                                 fmt='o-', capsize=2, ms=3, label=label)
            axes[1].legend(fontsize=9)
        axes[1].set(xlabel='training step', ylabel='Gap / t')
        axes[1].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(outdir / 'monitor_trace_ritz.png', dpi=180)
        plt.close(fig)
