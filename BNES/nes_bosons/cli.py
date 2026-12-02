"""Train/evaluate/diagonalize a Bose-Hubbard lattice with original NES methods."""
import argparse
from dataclasses import asdict, replace
import csv
import json
from pathlib import Path
import pickle
import time
import jax
import jax.numpy as jnp
import numpy as np
from .optim import initial_optimizer_state, validate_spring_state
from .config import SystemConfig, NetworkConfig, TrainConfig
from .hamiltonian import BoseHubbard
from .ansatz import make_ansatz
from .sampler import make_nes_sampler, make_nes_sample_collector, initial_samples, repair_singular_walkers
from .rank1_bosons import make_rank1_nes_sample_collector
from .schedules import learning_rate_at
from .optim import train_step
from .evaluation import nes_estimate, exact_ritz, mc_ritz


def configs_from_json(path):
    obj = json.loads(Path(path).read_text()) if path else {}
    net = dict(obj.get('network', {}))
    if 'hidden' in net: net['hidden'] = tuple(net['hidden'])
    return (SystemConfig(**obj.get('system', {})),
            NetworkConfig(**net), TrainConfig(**obj.get('training', {})))


def write_checkpoint(run, params, opt, iteration, key, states, system, network, training):
    run.mkdir(parents=True, exist_ok=True)
    content = {'params':jax.device_get(params), 'opt':jax.device_get(opt),
               'iteration': int(iteration), 'rng':np.asarray(key),
               'states':np.asarray(states)}
    target = run/'latest.pkl'
    tmp = run/'latest.tmp.pkl'
    with tmp.open('wb') as f: pickle.dump(content, f)
    tmp.replace(target)
    (run/'config.json').write_text(json.dumps({
        'system':asdict(system),'network':asdict(network),'training':asdict(training)}, indent=2))


def read_checkpoint(path):
    """Only load checkpoints you created/trust; pickle is executable data."""
    run = Path(path)
    if run.is_file(): run = run.parent
    system, network, training = configs_from_json(run/'config.json')
    with (run/'latest.pkl').open('rb') as f: stored = pickle.load(f)
    params = jax.tree_util.tree_map(jnp.asarray, stored['params'])
    # Preserve SPRING's static metadata strings/tuples; only arrays go to JAX.
    opt = jax.tree_util.tree_map(
        lambda value: jnp.asarray(value) if isinstance(value, (np.ndarray, np.generic)) else value,
        stored['opt'])
    return run, system, network, training, params, opt, jnp.asarray(stored['rng']), jnp.asarray(stored['states']), int(stored['iteration'])


def spectrum(values):
    a = np.asarray(values)
    out = {'levels_real':a.real.tolist(), 'levels_imag':a.imag.tolist(),
           'excitation_energies':(a.real-a.real[0]).tolist()}
    if len(a) > 3 and np.isfinite(a.real[:4]).all():
        splitting = float(a.real[2]-a.real[0])
        gap = float(a.real[3]-a.real[2])
        out.update(three_state_splitting=splitting, gap_E3_minus_E2=gap,
                   gap_to_splitting_ratio=gap/max(abs(splitting), 1e-14))
    return out


def evaluate(run, model, ansatz, params, key, args):
    methods = ['nes','ritz-exact','ritz-mc'] if args.method == 'all' else [args.method]
    results = {}
    for method in methods:
        print(f'Evaluating {method}...', flush=True)
        if method == 'nes':
            r = nes_estimate(model, ansatz, params, key, args.eval_chains,
                             args.eval_sweeps, args.eval_warmup, args.eval_samples)
            np.savez_compressed(run/'nes_matrices.npz', mean_energy=r['matrix'],
                                per_entry_std=r['per_entry_std'])
            result = {**spectrum(r['levels']),
                      'trace_real':float(r['trace'].real),
                      'trace_imag':float(r['trace'].imag),
                      'mean_matrix_hermiticity_residual':r['matrix_hermiticity_residual'],
                      'acceptance':r['acceptance'],'n_valid':r['n_valid']}
        elif method == 'ritz-exact':
            try:
                r = exact_ritz(model, ansatz, params, args.max_basis)
            except ValueError as exc:
                if 'more than' in str(exc) and args.method == 'all':
                    print(f'Skipping exact Ritz: {exc}', flush=True)
                    continue
                raise
            np.savez_compressed(run/'ritz_exact_matrices.npz', S=r['S'], H=r['H_sub'])
            result = {**spectrum(r['levels']), 'basis_dimension':r['basis_dimension'],
                      'condition_S':float(r['condition_S']),
                      'overlap':r['overlap_diagnostics']}
        elif method == 'ritz-mc':
            r = mc_ritz(model, ansatz, params, key, args.eval_chains,
                        args.eval_sweeps, args.eval_warmup, args.eval_samples)
            np.savez_compressed(run/'ritz_mc_matrices.npz', S=r['S'], H=r['H_sub'])
            result = {**spectrum(r['levels']), 'condition_S':float(r['condition_S']),
                      'overlap':r['overlap_diagnostics'],
                      'acceptance':r['acceptance'], 'n_samples':r['n_samples']}
        else:
            raise ValueError(method)
        results[method] = result
        print(json.dumps({method:result}, indent=2), flush=True)
    (run/'evaluation.json').write_text(json.dumps(results, indent=2))


def run_training(args):
    if args.resume:
        run, system, network, training, params, opt, key, states, start = read_checkpoint(args.resume)
        if args.optimizer and args.optimizer != training.optimizer:
            raise ValueError('Cannot change optimizer in resumed training (optimizer state differs).')
        if args.kind and args.kind != network.kind:
            raise ValueError('Cannot change network kind in resumed training.')
        if training.optimizer == 'spring':
            validate_spring_state(opt, params, training, network.kind)
        print('Restoring original NES-style parameters and persistent walkers', flush=True)
    else:
        system, network, training = configs_from_json(args.config)
        if args.seed is not None: training=replace(training, seed=args.seed)
        if args.optimizer is not None: training=replace(training, optimizer=args.optimizer)
        if args.kind is not None: network=replace(network, kind=args.kind)
        run = Path(args.run_dir)
        if (run/'latest.pkl').exists(): raise FileExistsError('Checkpoint exists: use --resume')
        key, init_key=jax.random.split(jax.random.PRNGKey(training.seed))
        ansatz = make_ansatz(network, system.sites)
        params = ansatz.initialize(init_key)
        opt = initial_optimizer_state(params, training, network.kind)
        model = BoseHubbard(system)
        key, states = initial_samples(key, training.chains, network.k, model)
        key, states = repair_singular_walkers(key, states, model, ansatz, params)
        start = 0
    model=BoseHubbard(system)
    ansatz=make_ansatz(network, system.sites)
    # Shared sampler supports >1 saved joint bundle per chain. Old configs
    # (n_samples=1, sweeps_per_replica=None) retain their original behavior.
    proposals = (training.sweeps if training.sweeps_per_replica is None
                 else network.k * training.sweeps_per_replica)
    if training.rank1_sampling:
        rank1_options = dict(recompute_every=training.rank1_recompute_every,
                             fallback=training.rank1_fallback,
                             condition_threshold=training.rank1_condition_threshold,
                             ratio_floor=training.rank1_ratio_floor)
        sampler = make_rank1_nes_sample_collector(
            model, ansatz, n_samples=training.n_samples,
            sweeps=training.sweeps, sweeps_per_replica=training.sweeps_per_replica,
            report_fallback=training.rank1_report_fallback, **rank1_options)
        warmup_sampler = make_rank1_nes_sample_collector(
            model, ansatz, n_samples=1, sweeps=proposals,
            report_fallback=False, **rank1_options)
    else:
        sampler = make_nes_sample_collector(model, ansatz, n_samples=training.n_samples,
                                           sweeps=training.sweeps,
                                           sweeps_per_replica=training.sweeps_per_replica)
        warmup_sampler = make_nes_sampler(model, ansatz, proposals)
    if not args.resume:
        for _ in range(training.warmup):
            if training.rank1_sampling:
                key, states, _, _, _ = warmup_sampler(key, states, params)
            else:
                key, states, _ = warmup_sampler(key, states, params)
    if args.state_schedule == 'all':
        masks = [None]
    else:
        if network.kind == 'shared_ffn':
            raise ValueError('state_schedule requires independent_ffn or rbm')
        labels = list(range(network.k)) if args.state_schedule == 'round_robin' else [int(args.state_schedule)]
        masks = [ansatz.parameter_mask(params, [i]) for i in labels]
    updates = [train_step(model, ansatz, training, m) for m in masks]
    final = start+args.steps if args.resume and args.steps is not None else (
        args.steps if args.steps is not None else training.iterations)
    if final <= start: raise ValueError('No steps requested beyond checkpoint iteration')
    run.mkdir(parents=True, exist_ok=True)
    hist = run/'history.csv'
    if not hist.exists():
        header = ('step,trace_real,trace_imag,trace_std,acceptance,grad_norm,'
                  'valid_walkers,update_applied,elapsed_sec')
        if training.rank1_sampling:
            header += (',rank1_fallback_moves,rank1_periodic_rebuilds,'
                       'rank1_invalid_proposals,rank1_condition_alerts')
        hist.write_text(header + '\n')
    with hist.open(newline='', encoding='utf-8') as file:
        history_columns = next(csv.reader(file))
    began = time.monotonic()
    for it in range(start+1,final+1):
        sample_result = sampler(key, states, params)
        if training.rank1_sampling:
            key, states, bundles, acceptance, sampler_stats = sample_result
        else:
            key, states, bundles, acceptance = sample_result
            sampler_stats = {}
        # Use absolute iteration for round-robin continuity across resumes.
        params, opt, trace, std, grad_norm, nv, good = updates[(it-1)%len(updates)](
            params, opt, bundles, jnp.asarray(learning_rate_at(it, training)))
        if it == 1 or it % training.log_every == 0 or it == final:
            values = {
                'step': it, 'trace_real': float(trace.real),
                'trace_imag': float(trace.imag), 'trace_std': float(std),
                'acceptance': float(acceptance), 'grad_norm': float(grad_norm),
                'valid_walkers': int(nv), 'update_applied': int(good),
                'elapsed_sec': time.monotonic()-began,
                **{k: float(v) for k,v in sampler_stats.items()},
            }
            row = [values[c] for c in history_columns]
            with hist.open('a', newline='') as f:
                csv.writer(f).writerow(row)
            print(f'{it:6d} trace={values["trace_real"]:+.7f}, imag={values["trace_imag"]:+.2e}, '
                  f'accept={values["acceptance"]:.3f}, valid={values["valid_walkers"]}, '
                  f'good={values["update_applied"]}',flush=True)
        if it % training.eval_every == 0 or it == final:
            write_checkpoint(run, params, opt, it, key, states, system, network, training)
    if args.evaluate_after != 'none':
        args.method = args.evaluate_after
        evaluate(run, model, ansatz, params, key, args)
    print(f'Finished. Checkpoint: {run/"latest.pkl"}', flush=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest='cmd', required=True)
    t=subs.add_parser('train')
    t.add_argument('--config')
    t.add_argument('--run-dir', default='runs/bosonic')
    t.add_argument('--resume')
    t.add_argument('--steps',type=int)
    t.add_argument('--seed',type=int)
    t.add_argument('--optimizer',choices=['adam','sr','spring'])
    t.add_argument('--kind',choices=['shared_ffn','independent_ffn','rbm','vit'])
    t.add_argument('--state-schedule',default='all',help='all, round_robin, or a zero-based head index')
    t.add_argument('--evaluate-after',choices=['none','nes','ritz-exact','ritz-mc','all'],default='none')
    e=subs.add_parser('eval')
    e.add_argument('--checkpoint',required=True)
    e.add_argument('--method',choices=['nes','nex','ritz-exact','ritz-mc','all'],default='all')
    ed=subs.add_parser('ed')
    ed.add_argument('--config',required=True)
    ed.add_argument('--levels',type=int,default=5)
    scan=subs.add_parser('ed-scan')
    scan.add_argument('--config',required=True)
    scan.add_argument('--axis',choices=['x','y'],default='x')
    scan.add_argument('--points',type=int,default=9)
    scan.add_argument('--levels',type=int,default=4)
    scan.add_argument('--output',default='spectral_flow.json')
    for x in [t,e]:
        x.add_argument('--eval-chains',type=int,default=64)
        x.add_argument('--eval-sweeps',type=int,default=12)
        x.add_argument('--eval-warmup',type=int,default=100)
        x.add_argument('--eval-samples',type=int,default=50)
        x.add_argument('--max-basis',type=int,default=30000)
    args=p.parse_args(argv)
    if args.cmd == 'train': run_training(args)
    elif args.cmd == 'eval':
        run, sc, nc, tc, params, opt, key, states, it = read_checkpoint(args.checkpoint)
        model=BoseHubbard(sc)
        args.method='nes' if args.method=='nex' else args.method
        evaluate(run, model, make_ansatz(nc,sc.sites), params, key, args)
    elif args.cmd == 'ed':
        sc,_,_ = configs_from_json(args.config)
        levels,basis=BoseHubbard(sc).exact_levels(args.levels)
        print(json.dumps({'dimension':len(basis),'flux':sc.alpha*sc.sites,
                          'filling':sc.actual_filling,**spectrum(levels)},indent=2))
    elif args.cmd == 'ed-scan':
        sc,_,_ = configs_from_json(args.config)
        if args.points < 2: raise ValueError('points must be >=2')
        results=[]
        for twist in np.linspace(0,2*np.pi,args.points):
            spec=replace(sc, **{'twist_'+args.axis:float(twist)})
            vals,basis=BoseHubbard(spec).exact_levels(args.levels)
            results.append({'twist_radians':float(twist),**spectrum(vals)})
        data={'system':asdict(sc),'axis':args.axis,'basis_dimension':len(basis),'points':results}
        Path(args.output).write_text(json.dumps(data,indent=2))
        print(f'Saved {args.output}')

if __name__ == '__main__': main()
