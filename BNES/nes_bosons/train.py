"""Shared bosonic NES training runner: sampling, optimization and diagnostics.

Experiment scripts construct configs and call run_training(...). Core physics
is imported from the unchanged Hamiltonian/ansatz and NES implementations.
"""
from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict
from math import comb
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .ansatz import make_ansatz
from .cli import read_checkpoint, write_checkpoint
from .config import EvaluationConfig, TrainConfig
from .evaluation import replicated_mc_ritz
from .hamiltonian import BoseHubbard
from .optim import train_step, initial_optimizer_state, validate_spring_state
from .plots import draw_training_plots
from .sampler import (initial_samples, make_nes_sampler,
                      make_nes_sample_collector, repair_singular_walkers)
from .rank1_bosons import make_rank1_nes_sample_collector
from .schedules import learning_rate_at


def _read_csv(path):
    if not path.exists():
        return []
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def _atomic_csv(path, rows):
    if not rows:
        return
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def _atomic_json(path, payload):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(payload, indent=2, allow_nan=True), encoding='utf-8')
    temp.replace(path)


def _sync(tree):
    for leaf in jax.tree_util.tree_leaves(tree):
        if hasattr(leaf, 'block_until_ready'):
            leaf.block_until_ready()


def _float(value, fallback=float('nan')):
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def _hms(seconds):
    h, rest = divmod(int(max(0, seconds)), 3600)
    m, s = divmod(rest, 60)
    return f'{h:02}:{m:02}:{s:02}'


def _verify_checkpoint_config(stored, current, name):
    previous = asdict(stored)
    expected = asdict(current)
    if name == 'training':
        # Safe presentation changes do not alter the mathematical SR update.
        for field in ('iterations', 'log_every', 'eval_every', 'checkpoint_every'):
            previous.pop(field, None)
            expected.pop(field, None)
    if previous != expected:
        different = {k: [previous.get(k), v] for k, v in expected.items()
                     if previous.get(k) != v}
        raise ValueError(f'Refusing incompatible {name} checkpoint: {different}. '
                         'Choose a fresh results directory. In particular, changing '
                         'n_samples/sweeps_per_replica or the ansatz is a different experiment.')


def _normalize_lr_phase(lr_phase):
    """Explicit constant-LR phase, recorded separately from historical config.

    Only affects steps >= start_step. The original schedule/config remains
    attached to earlier checkpoints and history, preventing false provenance.
    """
    if lr_phase is None:
        return None
    if not isinstance(lr_phase, dict) or set(lr_phase) != {'start_step', 'lr'}:
        raise ValueError("lr_phase must be {'start_step': int, 'lr': float}")
    step = lr_phase['start_step']
    rate = lr_phase['lr']
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError('lr_phase start_step must be a positive integer')
    if isinstance(rate, bool) or not isinstance(rate, (int, float)):
        raise ValueError('lr_phase lr must be a positive finite number')
    if not math.isfinite(float(rate)) or float(rate) <= 0:
        raise ValueError('lr_phase lr must be a positive finite number')
    return {'start_step': int(step), 'lr': float(rate)}


def _actual_learning_rate(step, training, lr_phase=None):
    if lr_phase is not None and step >= lr_phase['start_step']:
        return lr_phase['lr']
    return learning_rate_at(step, training)


def _manifest(system, network, training, evaluation):
    """Require reproducible sampling, ansatz and evaluation definitions."""
    training_info = asdict(training)
    # Retain the exact hyperparameters; diagnostic/length changes may be allowed
    # only by a deliberate new directory or replacing the manifest.
    return {
        'system': asdict(system),
        'network': asdict(network),
        'training': training_info,
        'evaluation': asdict(evaluation),
        'training_sampling': 'determinant_weighted_joint_NES_bundles',
        'training_samples_per_step': training.chains * training.n_samples,
        'proposals_between_training_samples': (
            training.sweeps if training.sweeps_per_replica is None
            else training.sweeps_per_replica * network.k),
        'proposals_per_chain_per_training_step': training.n_samples * (
            training.sweeps if training.sweeps_per_replica is None
            else training.sweeps_per_replica * network.k),
        'sampling_correlation_note': 'Saved samples from one chain are correlated',
        'gradient_clipping_global_norm': training.clip_grad_norm,
        'mc_sem_note': 'SEM measures between-replicate MC variation, not ansatz bias',
    }


def run_training(*, system, network, training, output_dir,
                 evaluation=None, resume=True, require_gpu=True,
                 lr_phase=None):
    """Train and checkpoint bosonic NES with shared source-code utilities.

    This runner currently evaluates large systems using independent-replicate
    Monte Carlo Ritz estimates (no full-basis ED or exact Ritz).
    """
    evaluation = evaluation or EvaluationConfig()
    lr_phase = _normalize_lr_phase(lr_phase)
    output_dir = Path(output_dir)
    if network.k < 4:
        print('WARNING: K<4 cannot measure E3-E2.', flush=True)
    print('JAX devices:', jax.devices(), flush=True)
    if require_gpu and not any(dev.platform == 'gpu' for dev in jax.devices()):
        raise RuntimeError('No JAX GPU detected. Request GPU and check your JAX CUDA plugin.')
    model = BoseHubbard(system)
    ansatz = make_ansatz(network, system.sites)
    print(f'SYSTEM {system.lx}x{system.ly}, N={system.particles}, '
          f'alpha={system.alpha:g}, nu={system.actual_filling:g}, '
          f'twists=({system.twist_x},{system.twist_y}), '
          f'full Fock dimension={comb(system.sites+system.particles-1,system.particles):,}', flush=True)
    print(f'NETWORK {asdict(network)}', flush=True)
    print(f'TRAINING {asdict(training)}', flush=True)
    print('Training uses determinant-weighted joint bundles; evaluation is MC Ritz.', flush=True)
    print('No exact ED is attempted by this runner.', flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    history_file = output_dir / 'history.csv'
    ritz_file = output_dir / 'convergence.csv'
    checkpoint_file = output_dir / 'latest.pkl'
    timing_file = output_dir / 'timing.json'
    manifest_file = output_dir / 'experiment_manifest.json'
    phase_file = output_dir / 'learning_rate_phase.json'
    desired_manifest = _manifest(system, network, training, evaluation)

    if checkpoint_file.exists() and not resume:
        raise FileExistsError('Existing checkpoint; choose new directory or resume=True')
    if not checkpoint_file.exists() and (history_file.exists() or ritz_file.exists()):
        raise FileExistsError('Existing results without a checkpoint. Choose new directory.')

    if checkpoint_file.exists():
        _, old_system, old_network, old_training, params, optimizer_state, key, states, start_step = (
            read_checkpoint(output_dir))
        _verify_checkpoint_config(old_system, system, 'system')
        _verify_checkpoint_config(old_network, network, 'network')
        _verify_checkpoint_config(old_training, training, 'training')
        if start_step > training.iterations:
            raise ValueError('Stored iteration exceeds desired training.iterations')
        history = [r for r in _read_csv(history_file) if int(r['step']) <= start_step]
        ritz_rows = [r for r in _read_csv(ritz_file) if int(r['step']) <= start_step]
        prior_elapsed = (_float(json.loads(timing_file.read_text()).get('elapsed_seconds'), 0.)
                         if timing_file.exists() else 0.)
        if training.optimizer == 'spring':
            validate_spring_state(optimizer_state, params, training, network.kind)
        print(f'RESUME step {start_step}/{training.iterations}', flush=True)
    else:
        init_key = jax.random.split(jax.random.PRNGKey(training.seed), 2)[1]
        params = ansatz.initialize(init_key)
        key, states = initial_samples(jax.random.PRNGKey(training.seed + 123),
                                      training.chains, network.k, model)
        key, states = repair_singular_walkers(key, states, model, ansatz, params)
        optimizer_state = initial_optimizer_state(params, training, network.kind)
        start_step, prior_elapsed = 0, 0.
        history, ritz_rows = [], []
        print('NEW TRAINING RUN', flush=True)

    if manifest_file.exists():
        saved_manifest = json.loads(manifest_file.read_text(encoding='utf-8'))
        # Extension/reporting interval changes are allowed while resuming;
        # algorithmic and evaluation settings are not.
        saved_trim = json.loads(json.dumps(saved_manifest))
        proposed_trim = json.loads(json.dumps(desired_manifest))
        # Backward-compatible defaults for the *optional* acceleration backends.
        # A new backend may not be silently enabled when resuming a legacy run.
        saved_trim['training'].setdefault('sr_backend', 'original')
        for field in ('spring_mu', 'spring_diag_shift', 'spring_solver',
                      'rank1_sampling', 'rank1_recompute_every', 'rank1_fallback',
                      'rank1_condition_threshold', 'rank1_ratio_floor',
                      'rank1_report_fallback'):
            saved_trim['training'].setdefault(field, asdict(TrainConfig())[field])
        # Existing legacy-network manifests predate the architecture ablation.
        if saved_trim['network'].get('kind') in ('shared_ffn', 'independent_ffn', 'rbm', 'vit'):
            for field in ('arch_A_open_offsets', 'arch_B_pos_flux',
                          'arch_C_complex_onebody', 'arch_alpha'):
                saved_trim['network'].setdefault(field, getattr(type(network), field))
        saved_trim['evaluation'].setdefault('mc_backend', 'original')
        saved_trim['evaluation'].setdefault('mc_bond_chunk_size', 16)
        for d in (saved_trim, proposed_trim):
            for field in ('iterations','log_every','eval_every','checkpoint_every'):
                d['training'].pop(field, None)
        if saved_trim != proposed_trim:
            raise ValueError('Experiment manifest differs; choose a new results directory.')
    else:
        if start_step > 0:
            raise ValueError('Cannot resume checkpoint without the experiment_manifest.json '
                             'required by the refactored runner. Keep the old script or '
                             'start a fresh directory.')
        _atomic_json(manifest_file, desired_manifest)

    # An LR-phase override is explicit, persistent and safe across resumes.
    # Never silently fall back to the old cosine schedule if the phase runner
    # is accidentally launched without lr_phase after a partial checkpoint.
    if phase_file.exists():
        recorded_phase = json.loads(phase_file.read_text(encoding='utf-8'))
        if lr_phase is None or recorded_phase != lr_phase:
            raise ValueError('This run has an LR phase override. Resume with the exact '
                             'recorded lr_phase, not the original schedule.')
    elif lr_phase is not None:
        if start_step <= 0 or lr_phase['start_step'] != start_step + 1:
            raise ValueError('A new LR phase must start immediately after a '
                             'previously completed checkpoint; expected '
                             f'start_step={start_step + 1}.')
        if lr_phase['start_step'] > training.iterations:
            raise ValueError('LR phase starts after desired training.iterations')
        _atomic_json(phase_file, lr_phase)
    if lr_phase is not None:
        print(f'EXPLICIT LR PHASE: starting step {lr_phase["start_step"]}, '
              f'constant LR={lr_phase["lr"]:.8g}. '
              'Original configuration/schedule retained for steps before the phase.',
              flush=True)

    saved = _read_csv(history_file)
    if start_step and len(saved) != len(history):
        _atomic_csv(history_file, history)
    saved = _read_csv(ritz_file)
    if start_step and len(saved) != len(ritz_rows):
        _atomic_csv(ritz_file, ritz_rows)

    # In the original code, `sweeps` was the TOTAL proposals per bundle.
    # In the new experiment, sweeps_per_replica is explicitly specified:
    # K*sweeps_per_replica proposals BETWEEN saved bundles.
    proposals = (training.sweeps if training.sweeps_per_replica is None
                 else training.sweeps_per_replica * network.k)
    if training.rank1_sampling:
        rank1_options = dict(
            recompute_every=training.rank1_recompute_every,
            fallback=training.rank1_fallback,
            condition_threshold=training.rank1_condition_threshold,
            ratio_floor=training.rank1_ratio_floor)
        sampler = make_rank1_nes_sample_collector(
            model, ansatz, n_samples=training.n_samples,
            sweeps=training.sweeps,
            sweeps_per_replica=training.sweeps_per_replica,
            report_fallback=training.rank1_report_fallback,
            **rank1_options)
        warmup_sampler = make_rank1_nes_sample_collector(
            model, ansatz, n_samples=1, sweeps=proposals,
            report_fallback=False, **rank1_options)
    else:
        sampler = make_nes_sample_collector(
            model, ansatz, n_samples=training.n_samples,
            sweeps=training.sweeps,
            sweeps_per_replica=training.sweeps_per_replica)
        warmup_sampler = make_nes_sampler(model, ansatz, proposals)
    updater = train_step(model, ansatz, training)

    segment_start = time.perf_counter()
    if start_step == 0:
        for _ in range(training.warmup):
            if training.rank1_sampling:
                key, states, _, _, _ = warmup_sampler(key, states, params)
            else:
                key, states, _ = warmup_sampler(key, states, params)
        _sync(states)

    def elapsed():
        return prior_elapsed + time.perf_counter() - segment_start

    def evaluate(step, acceptance=float('nan')):
        _sync(params)
        r = replicated_mc_ritz(model, ansatz, params,
                               eval_config=evaluation, seed=training.seed, step=step)
        levels = np.asarray(r['levels'], dtype=float)
        row = {'step': step, 'elapsed_seconds': float(elapsed()),
               'eval_method': 'mc', 'sr_lr': _actual_learning_rate(step, training, lr_phase),
               **{f'E{i}_ritz': float(levels[i]) for i in range(network.k)},
               'condition_S': float(r['condition_S']),
               'S_rank': int(r['overlap_diagnostics']['S_rank']),
               'acceptance': float(acceptance),
               'eval_acceptance': float(r['acceptance']),
               'eval_n_samples': int(r['n_samples']),
               **{f'E{i}_sem': float(r['levels_sem'][i]) for i in range(network.k)}}
        if network.k >= 4:
            row.update(triplet_spread=r['triplet_spread'],
                       triplet_spread_sem=r['triplet_spread_sem'],
                       gap_to_fourth=r['gap_to_fourth'],
                       gap_to_fourth_sem=r['gap_to_fourth_sem'])
        print(f'[MC Ritz] step={step} energies={np.array2string(levels,precision=6)} '
              f'rank={row["S_rank"]} cond(S)={row["condition_S"]:.4g} '
              f'LR={row["sr_lr"]:.6g} elapsed={_hms(elapsed())}', flush=True)
        return row

    if start_step == 0:
        ritz_rows.append(evaluate(0))
        _atomic_csv(ritz_file, ritz_rows)
        draw_training_plots(ritz_rows, output_dir=output_dir, system=system,
                            network=network, training=training, evaluation=evaluation,
                            history_rows=history)
    elif not ritz_rows or int(ritz_rows[-1]['step']) < start_step:
        ritz_rows.append(evaluate(start_step))
        _atomic_csv(ritz_file, ritz_rows)

    for step in range(start_step + 1, training.iterations + 1):
        sample_result = sampler(key, states, params)
        if training.rank1_sampling:
            key, states, bundles, acceptance, sampler_stats = sample_result
        else:
            key, states, bundles, acceptance = sample_result
            sampler_stats = {}
        lr = _actual_learning_rate(step, training, lr_phase)
        params, optimizer_state, trace, spread, grad_norm, nvalid, updated = (
            updater(params, optimizer_state, bundles, jnp.asarray(lr)))
        log_now = step % training.log_every == 0 or step == training.iterations
        eval_now = step % training.eval_every == 0 or step == training.iterations
        checkpoint_now = (step % training.checkpoint_every == 0 or
                          step == training.iterations)
        if log_now:
            _sync(params)
            row = {'step': step, 'elapsed_seconds': float(elapsed()),
                   'sampled_trace_real': _float(jnp.real(trace)),
                   'sampled_trace_imag': _float(jnp.imag(trace)),
                   'sampled_trace_std': _float(spread),
                   'acceptance': _float(acceptance),
                   'grad_norm': _float(grad_norm),
                   'valid_walkers': int(nvalid),
                   'update_applied': bool(updated),
                   'sr_lr': lr,
                   'joint_samples_per_step': training.chains * training.n_samples}
            if training.rank1_sampling:
                row.update({name: _float(value) for name, value in sampler_stats.items()})
            history.append(row)
            _atomic_csv(history_file, history)
            print(f'[train] step={step} trace={row["sampled_trace_real"]:.6f} '
                  f'LR={lr:.6g} accept={row["acceptance"]:.3f} '
                  f'valid={row["valid_walkers"]} updated={updated} '
                  f'elapsed={_hms(elapsed())}', flush=True)
        if eval_now:
            ritz_rows.append(evaluate(step, _float(acceptance)))
            _atomic_csv(ritz_file, ritz_rows)
            draw_training_plots(ritz_rows, output_dir=output_dir, system=system,
                                network=network, training=training, evaluation=evaluation,
                                history_rows=history)
        if checkpoint_now:
            _sync(params)
            write_checkpoint(output_dir, params, optimizer_state, step,
                             key, states, system, network, training)
            _atomic_json(timing_file, {'checkpoint_step': step,
                                      'elapsed_seconds': float(elapsed()),
                                      'elapsed_hms': _hms(elapsed()),
                                      'optimizer': training.optimizer,
                                      'learning_rate': lr,
                                      'joint_samples_per_step': training.chains * training.n_samples})
            print(f'CHECKPOINT {checkpoint_file} (step {step})', flush=True)

    final = ritz_rows[-1]
    summary = {'system': asdict(system), 'network': asdict(network),
               'training': asdict(training), 'evaluation': asdict(evaluation),
               'eval_method': 'mc', 'ed_available': False, 'ed_levels': None,
               'last_step': training.iterations, 'last_ritz': final,
               'learning_rate_phase': lr_phase,
               'total_elapsed_seconds': float(elapsed()),
               'total_elapsed_hms': _hms(elapsed()),
               'mean_seconds_per_step': float(elapsed()) / max(training.iterations, 1)}
    _atomic_json(output_dir / 'summary.json', summary)
    print(f'FINISHED results: {output_dir}', flush=True)
    return summary
