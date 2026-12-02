"""Safe, non-destructive setup for extending an existing NES checkpoint."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import shutil

from .cli import read_checkpoint


def prepare_continuation_copy(original_dir, continuation_dir, *,
                              expected_original_step=10000, final_step=15000):
    """Copy an existing completed run once; on rerun, reuse target checkpoint.

    The original results directory is never modified. Its saved optimizer
    config, RNG state, walkers and MC Ritz history remain intact in the copy.
    """
    src = Path(original_dir).resolve()
    dst = Path(continuation_dir).resolve()
    if src == dst:
        raise ValueError('Continuation directory must differ from the original!')
    for filename in ('latest.pkl', 'config.json', 'experiment_manifest.json',
                     'summary.json', 'history.csv', 'convergence.csv'):
        if not (src / filename).is_file():
            raise FileNotFoundError(f'Completed original run missing {filename}: {src}')
    _, original_system, original_network, original_training, _, _, _, _, orig_step = read_checkpoint(src)
    if orig_step != expected_original_step:
        raise ValueError(f'Expected original checkpoint at step {expected_original_step}, got {orig_step}')
    original_summary = json.loads((src / 'summary.json').read_text(encoding='utf-8'))
    if int(original_summary.get('last_step', -1)) != orig_step:
        raise ValueError('Original summary and checkpoint disagree; refusing to clone')
    if original_training.iterations != expected_original_step:
        raise ValueError('Original training iteration target was not the expected step')
    if final_step <= orig_step:
        raise ValueError('final_step must be greater than original step')
    provenance = {'original_dir': str(src), 'original_step': int(orig_step),
                  'target_step': int(final_step), 'original_training_config': asdict(original_training),
                  'copy_preserves_rng_optimizer_and_walkers': True}
    marker = dst / 'continuation_origin.json'
    if not dst.exists():
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns('*.tmp', '*.tmp.pkl'))
        # Do not label the copied 10,000-step summary as the final 15,000-step result.
        old_summary_path = dst / 'summary.json'
        old_summary_path.rename(dst / f'summary_step{orig_step}.json')
        marker.write_text(json.dumps(provenance, indent=2), encoding='utf-8')
        print(f'Cloned completed step-{orig_step} run to {dst}', flush=True)
    else:
        if not marker.is_file():
            raise FileExistsError(f'Target exists but lacks continuation provenance marker: {dst}')
        known = json.loads(marker.read_text(encoding='utf-8'))
        if known != provenance:
            raise ValueError('Target continuation provenance does not match this original run')
        print(f'Reusing existing continuation directory: {dst}', flush=True)
    _, sc, nc, tc, _, _, _, _, step = read_checkpoint(dst)
    if step < orig_step or step > final_step:
        raise ValueError(f'Unexpected continuation checkpoint step: {step}')
    if asdict(sc) != asdict(original_system) or asdict(nc) != asdict(original_network):
        raise ValueError('Continuation checkpoint physics or ansatz differs from original')
    return src, dst, step, tc
