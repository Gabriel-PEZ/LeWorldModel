# %%
"""Compare CEM and calibrated MPPI on the common historical PushT benchmark."""
import csv
import hashlib
import inspect
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from leworldmodel.baselines.authors import load_authors_model
from leworldmodel.experiments.pusht_eval import (
    PlannerPolicy,
    build_pusht_world,
    evaluate_planner,
    load_action_stats,
    load_or_create_pairs,
    save_results,
)
from leworldmodel.planning.cem import cem
from leworldmodel.planning.mppi import mppi

# %%
# Configuration — reuse the historical benchmark and calibrated MPPI parameters.
repo_root = next(p for p in (Path.cwd(), *Path.cwd().parents)
                 if (p / 'pyproject.toml').is_file())
dataset_path = repo_root / 'data' / 'pusht' / 'pusht_expert_train.h5'
authors_repo = repo_root.parent / 'le-wm-official'
calibration_dir = repo_root / 'results' / 'experiments' / '02_mppi_calibration'
reference_path = repo_root / 'results' / 'experiments' / '01_reference_old' / 'results.json'
# Never overwrite the reference used by experiments 04 and 05.
output_dir = repo_root / 'results' / 'experiments' / '01_reference'
selection_path = calibration_dir / 'selected_parameters.json'
pairs_path = repo_root / 'results' / 'pusht_eval_pairs_50.json'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


for path in (selection_path, pairs_path, reference_path, dataset_path,
             authors_repo / 'config' / 'eval' / 'pusht.yaml'):
    if not path.is_file():
        raise FileNotFoundError(path)

selection = json.loads(selection_path.read_text(encoding='utf-8'))
calibration = selection['calibration_config']
temperature = float(selection['temperature'])
sampling_std = float(selection['sampling_std'])
seed = selection['test_seed']
n_eval = selection['n_test']
H = calibration['horizon']
K = calibration['action_block']
receding_horizon = calibration['receding_horizon']
goal_offset = calibration['goal_offset']
eval_budget = calibration['eval_budget']
n_samples = calibration['n_samples']
n_elites = calibration['n_elites_reference_cem']
n_iters = calibration['n_iters']
clip_actions = calibration['clip_actions']
warm_start = calibration['warm_start']

assert n_eval == calibration['n_test'] == 50
assert seed == calibration['seed']
assert calibration['dataset'] == dataset_path.name
assert sha256(pairs_path) == calibration['historical_pairs_sha256']
assert (seed, n_eval, H, K, receding_horizon, goal_offset, eval_budget,
        n_samples, n_elites, n_iters, clip_actions, warm_start) == (
        42, 50, 5, 5, 5, 25, 50, 300, 30, 30, True, False)
assert temperature in calibration['temperatures'] and sampling_std in calibration['sampling_stds']
assert temperature > 0 and sampling_std > 0

print(f'MPPI selected: temperature={temperature:g}, sampling_std={sampling_std:g}')
print('Test tasks:', n_eval)

# %%
# Load the historical benchmark. The original sampling need not use unique episodes.
pairs = load_or_create_pairs(dataset_path, pairs_path, seed=seed,
                             n_eval=n_eval, goal_offset=goal_offset)
assert len(pairs) == n_eval
for stage in ('screen', 'refine'):
    path = calibration_dir / f'pairs_{stage}.json'
    assert sha256(path) == calibration['pairs_sha256'][stage]
    previous = json.loads(path.read_text(encoding='utf-8'))
    assert not np.intersect1d(pairs.episodes, previous['episodes']).size

# %%
# Check the historical rows against the public authors' eval.py sampling rule.
# https://github.com/lucas-maes/le-wm/blob/main/eval.py
with h5py.File(dataset_path, 'r') as f:
    ep_idx = np.asarray(f['episode_idx'][:]).ravel()
    step_idx = np.asarray(f['step_idx'][:], dtype=np.int64).ravel()
_, inverse = np.unique(ep_idx, return_inverse=True)
inverse = inverse.ravel()
last_steps = np.full(int(inverse.max()) + 1, -1, dtype=np.int64)
np.maximum.at(last_steps, inverse, step_idx)
valid_rows = np.flatnonzero(step_idx <= last_steps[inverse] - goal_offset)
rng = np.random.default_rng(seed)
official_rows = np.sort(valid_rows[rng.choice(len(valid_rows) - 1, size=n_eval, replace=False)])
if not (np.array_equal(official_rows, pairs.selected_rows)
        and np.array_equal(ep_idx[official_rows], pairs.episodes)
        and np.array_equal(step_idx[official_rows], pairs.start_steps)):
    raise ValueError('Historical tasks differ from the public official sampling rule. '
                     'Inspect the dataset and local eval.py; do not overwrite the benchmark.')
print('Historical tasks match the public official sampling rule: 50/50.')

# %%
# Read the original reference for a diagnostic comparison; never write to it.
reference = json.loads(reference_path.read_text(encoding='utf-8'))
ref_config = reference['config']
expected = {'model': calibration['model'], 'dataset': dataset_path.name,
            'pairs_file': str(pairs_path.relative_to(repo_root)), 'seed': seed,
            'n_eval': n_eval, 'horizon': H, 'action_block': K,
            'receding_horizon': receding_horizon, 'goal_offset': goal_offset,
            'eval_budget': eval_budget, 'n_samples': n_samples,
            'n_elites': n_elites, 'n_iters': n_iters, 'clip_actions': clip_actions,
            'bounded_planning': True}
if any(ref_config.get(k) != v for k, v in expected.items()) or ref_config.get('warm_start', False):
    raise ValueError('Original CEM reference has another protocol.')

# %%
# Load the same frozen model and action normalization as in calibration.
model = load_authors_model().eval().requires_grad_(False)
device = next(model.parameters()).device
action_mean, action_std = load_action_stats(dataset_path, device)


def model_hash(model):
    h = hashlib.sha256()
    for key, val in model.state_dict().items():
        h.update(key.encode())
        h.update(str((val.dtype, tuple(val.shape))).encode())
        h.update(val.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


weights_hash = model_hash(model)
if weights_hash != selection['model_sha256'] or weights_hash != calibration['model_sha256']:
    raise ValueError('The official model differs from the calibrated model.')
if action_mean.tolist() != calibration['action_mean'] or action_std.tolist() != calibration['action_std']:
    raise ValueError('Action normalization differs from calibration.')
code_hash = {
    'mppi': sha256(inspect.getsourcefile(inspect.unwrap(mppi))),
    'evaluator': sha256(inspect.getsourcefile(PlannerPolicy)),
    'world_config': sha256(authors_repo / 'config' / 'eval' / 'pusht.yaml'),
}
if code_hash != calibration['code_sha256']:
    raise ValueError('MPPI, evaluator or world configuration differs from calibration.')
code_hash['cem'] = sha256(inspect.getsourcefile(inspect.unwrap(cem)))

config = {
    'experiment': 'reference_calibrated', 'model': calibration['model'],
    'benchmark': 'historical_official_sampling', 'reference_sha256': sha256(reference_path),
    'bounded_planning': True,
    'model_sha256': weights_hash, 'dataset': dataset_path.name,
    'selection_sha256': sha256(selection_path),
    'pairs_file': str(pairs_path.relative_to(repo_root)), 'pairs_sha256': sha256(pairs_path),
    'seed': seed, 'n_eval': n_eval, 'horizon': H, 'action_block': K,
    'receding_horizon': receding_horizon, 'goal_offset': goal_offset,
    'eval_budget': eval_budget, 'n_samples': n_samples, 'n_elites': n_elites,
    'n_iters': n_iters, 'temperature': temperature, 'sampling_std': sampling_std,
    'clip_actions': clip_actions, 'warm_start': warm_start,
    'collect_mppi_diagnostics': False, 'device': str(device),
    'torch_version': str(torch.__version__), 'action_mean': action_mean.tolist(),
    'action_std': action_std.tolist(), 'code_sha256': code_hash,
}

# %%
# Recover completed conditions only if the protocol is unchanged.
def validate(data):
    if len(data['episodes']) != n_eval or len(data['successes']) != n_eval:
        raise ValueError('Incomplete evaluation.')
    for r, ok, row, ep, step in zip(data['episodes'], data['successes'],
                                    pairs.selected_rows, pairs.episodes, pairs.start_steps):
        if (r['selected_row'], r['episode'], r['start_step']) != (int(row), int(ep), int(step)):
            raise ValueError('Evaluation tasks or ordering differ.')
        if bool(r['success']) != bool(ok) or 'mppi_ess' in r:
            raise ValueError('Invalid outcome or timing diagnostics enabled.')
        if not np.isfinite(r['time_seconds']) or r['time_seconds'] < 0:
            raise ValueError('Invalid episode runtime.')


validate(reference['cem'])

output_dir.mkdir(parents=True, exist_ok=True)
results_file = output_dir / 'results.json'
results = {}
if results_file.is_file():
    results = json.loads(results_file.read_text(encoding='utf-8'))
    if results.pop('config') != config or not set(results).issubset({'cem', 'mppi'}):
        raise ValueError('Existing results use another protocol. Choose a new output directory.')
    for data in results.values():
        validate(data)
    print('Recovered:', list(results))

# %%
# Evaluate both planners on the same 50 tasks, with the same optimization budget.
# ESS diagnostics are disabled to avoid GPU synchronization overhead in MPPI.
if set(results) != {'cem', 'mppi'}:
    world, dataset, eval_callables = build_pusht_world(
        dataset_path, authors_repo, eval_budget=eval_budget)
    print('Device:', device)
    for planner_name in ('cem', 'mppi'):
        if planner_name in results:
            print('Skipping completed condition:', planner_name)
            continue
        policy = PlannerPolicy(
            planner=planner_name, model=model, action_mean=action_mean, action_std=action_std,
            H=H, K=K, receding_horizon=receding_horizon, n_samples=n_samples,
            n_elites=n_elites, n_iters=n_iters, clip_actions=clip_actions, warm_start=warm_start,
            temperature=temperature if planner_name == 'mppi' else 10.0,
            sampling_std=sampling_std if planner_name == 'mppi' else 1.0,
            collect_mppi_diagnostics=False,
        )
        data = evaluate_planner(world, dataset, eval_callables, pairs, policy,
                                eval_budget=eval_budget, verbose=True)
        validate(data)
        if model_hash(model) != weights_hash:
            raise RuntimeError('Frozen model changed during evaluation.')
        results[planner_name] = data
        save_results(output_dir, results, config)

# %%
# Numerical summary. Episode runtime includes planning and simulation.
results = json.loads(results_file.read_text(encoding='utf-8'))
assert results.pop('config') == config
rows = []
for name in ('cem', 'mppi'):
    data = results[name]
    validate(data)
    times = np.asarray([r['time_seconds'] for r in data['episodes']])
    successes = int(sum(data['successes']))
    rows.append({'planner': name, 'n_eval': n_eval, 'successes': successes,
                 'success_rate': 100 * successes / n_eval,
                 'mean_seconds': float(times.mean()), 'std_seconds': float(times.std(ddof=1)),
                 'total_seconds': data['time_seconds']})
with (output_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

cem_ok = np.asarray(results['cem']['successes'], dtype=bool)
mppi_ok = np.asarray(results['mppi']['successes'], dtype=bool)
old_cem_ok = np.asarray(reference['cem']['successes'], dtype=bool)
print(f'Historical CEM: {old_cem_ok.sum()}/{n_eval}')
print(f'Reevaluated CEM: {cem_ok.sum()}/{n_eval}')
print(f'Changed CEM outcomes: {np.count_nonzero(old_cem_ok != cem_ok)}/{n_eval}')
if not np.array_equal(old_cem_ok, cem_ok):
    print('WARNING: CEM outcomes differ from the historical run; investigate before interpreting.')

paired = {'both_success': int(sum(cem_ok & mppi_ok)),
          'cem_only': int(sum(cem_ok & ~mppi_ok)),
          'mppi_only': int(sum(~cem_ok & mppi_ok)),
          'both_fail': int(sum(~cem_ok & ~mppi_ok))}
with (output_dir / 'paired_outcomes.csv').open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=list(paired))
    writer.writeheader()
    writer.writerow(paired)
for row in rows:
    print(row)
print('Paired outcomes:', paired)
print('Results saved to:', output_dir)
# %%
