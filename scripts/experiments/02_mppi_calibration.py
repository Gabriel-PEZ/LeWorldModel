# %%
"""MPPI calibration on episode-disjoint PushT tasks; run cells in order."""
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
from leworldmodel.planning.mppi import mppi

# %%
# Configuration: same optimization and execution budget as experiment 01.
repo_root = next(p for p in (Path.cwd(), *Path.cwd().parents)
                 if (p / 'pyproject.toml').is_file())
dataset_path = repo_root / 'data' / 'pusht' / 'pusht_expert_train.h5'
authors_repo = repo_root.parent / 'le-wm-official'
old_pairs_path = repo_root / 'results' / 'pusht_eval_pairs_50.json'
output_dir = repo_root / 'results' / 'experiments' / '02_mppi_calibration'
output_dir.mkdir(parents=True, exist_ok=True)

seed = 42
split_seed = 2027
n_screen = 20
n_refine = 30
n_test = 50
n_finalists = 3
H = 5
K = 5
receding_horizon = 5
goal_offset = 25
eval_budget = 50
n_samples = 300
n_elites = 30
n_iters = 30
clip_actions = True
warm_start = False

temperatures = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
sampling_stds = [0.5, 1.0, 2.0]
grid = [(lam, std) for std in sampling_stds for lam in temperatures]

for path in (dataset_path, old_pairs_path, authors_repo / 'config' / 'eval' / 'pusht.yaml'):
    if not path.is_file():
        raise FileNotFoundError(path)
if 'collect_mppi_diagnostics' not in inspect.signature(PlannerPolicy).parameters:
    raise RuntimeError('Install the updated pusht_eval.py and restart the kernel.')
if not {'sampling_std', 'diagnostics'} <= set(inspect.signature(mppi).parameters):
    raise RuntimeError('Install the updated mppi.py and restart the kernel.')

# %%
# Freeze three disjoint splits before looking at any calibration outcomes.
# Sample one valid start-goal pair per episode, excluding all historical tasks.
# Saved pair files use the existing load_or_create_pairs format.
old_pairs = json.loads(old_pairs_path.read_text(encoding='utf-8'))
old_episodes = np.asarray(old_pairs['episodes'], dtype=np.int64)
with h5py.File(dataset_path, 'r') as f:
    episode_idx = np.asarray(f['episode_idx'][:]).ravel()
    step_idx = np.asarray(f['step_idx'][:]).ravel()

valid_rows = np.flatnonzero(
    (episode_idx[:-goal_offset] == episode_idx[goal_offset:])
    & (step_idx[goal_offset:] - step_idx[:-goal_offset] == goal_offset)
    & ~np.isin(episode_idx[:-goal_offset], old_episodes)
)
valid_episodes = episode_idx[valid_rows]
order = np.argsort(valid_episodes, kind='stable')
valid_rows, valid_episodes = valid_rows[order], valid_episodes[order]
unique_eps, starts, counts = np.unique(valid_episodes, return_index=True, return_counts=True)
rng = np.random.default_rng(split_seed)
n_total = n_screen + n_refine + n_test
if len(unique_eps) < n_total:
    raise ValueError('Not enough distinct eligible episodes')
chosen = rng.choice(len(unique_eps), size=n_total, replace=False)
chosen_rows = np.array([rng.choice(valid_rows[starts[i]:starts[i]+counts[i]])
                        for i in chosen], dtype=np.int64)

pairs_by_stage = {}
pair_paths = {}
for stage, selected in (
    ('screen', chosen_rows[:n_screen]),
    ('refine', chosen_rows[n_screen:n_screen+n_refine]),
    ('test', chosen_rows[n_screen+n_refine:]),
):
    selected = np.sort(selected)
    path = output_dir / f'pairs_{stage}.json'
    payload = {'dataset': dataset_path.name, 'seed': seed, 'n_eval': len(selected),
                   'goal_offset': goal_offset, 'selected_rows': selected.tolist(),
                   'episodes': episode_idx[selected].astype(int).tolist(),
                   'start_steps': step_idx[selected].astype(int).tolist()}
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != payload:
            raise ValueError(f'Existing split differs: {path}; use a new output directory.')
    else:
        path.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    pair_paths[stage] = path
    pairs_by_stage[stage] = load_or_create_pairs(
        dataset_path, path, seed=seed, n_eval=len(selected), goal_offset=goal_offset)

all_eps = np.concatenate([p.episodes for p in pairs_by_stage.values()])
assert len(np.unique(all_eps)) == n_total
assert not np.intersect1d(all_eps, old_episodes).size
print('Disjoint splits:', {s: len(p) for s, p in pairs_by_stage.items()})

# %%
# Load the frozen official model and shared evaluation environment.
model = load_authors_model().eval().requires_grad_(False)
device = next(model.parameters()).device
action_mean, action_std = load_action_stats(dataset_path, device)
world, dataset, eval_callables = build_pusht_world(
    dataset_path, authors_repo, eval_budget=eval_budget)
print('Device:', device)

# %%
# Reproducibility and resume. Do not mix conditions from previous sweeps.
def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_hash(model):
    h = hashlib.sha256()
    for key, val in model.state_dict().items():
        h.update(key.encode())
        h.update(str((val.dtype, tuple(val.shape))).encode())
        h.update(val.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


config = {'experiment': 'mppi_calibration', 'model': 'authors_pretrained_pusht',
              'model_sha256': model_hash(model), 'dataset': dataset_path.name,
              'historical_pairs_sha256': sha256(old_pairs_path), 'seed': seed, 'split_seed': split_seed,
              'pairs_sha256': {s: sha256(p) for s, p in pair_paths.items()},
              'n_screen': n_screen, 'n_refine': n_refine, 'n_test': n_test, 'n_finalists': n_finalists,
              'horizon': H, 'action_block': K, 'receding_horizon': receding_horizon,
              'goal_offset': goal_offset, 'eval_budget': eval_budget, 'n_samples': n_samples,
              'n_elites_reference_cem': n_elites, 'n_iters': n_iters, 'clip_actions': clip_actions,
              'warm_start': warm_start, 'temperatures': temperatures, 'sampling_stds': sampling_stds,
              'device': str(device), 'torch_version': str(torch.__version__),
              'action_mean': action_mean.tolist(), 'action_std': action_std.tolist(),
              'code_sha256': {'mppi': sha256(inspect.getsourcefile(inspect.unwrap(mppi))),
                           'evaluator': sha256(inspect.getsourcefile(PlannerPolicy)),
                           'world_config': sha256(authors_repo / 'config' / 'eval' / 'pusht.yaml')}}


def condition_label(lam, std):
    return f'mppi_lambda_{lam:g}_std_{std:g}'


def validate(data, pairs):
    records = data['episodes']
    if len(records) != len(pairs) or len(data['successes']) != len(pairs):
        raise ValueError('Incomplete condition')
    for r, ok, row, ep, step in zip(records, data['successes'], pairs.selected_rows,
                                    pairs.episodes, pairs.start_steps):
        if (r['selected_row'], r['episode'], r['start_step']) != (int(row), int(ep), int(step)):
            raise ValueError('Evaluation tasks differ from fixed split')
        if bool(r['success']) != bool(ok):
            raise ValueError('Inconsistent success record')
        ess = np.asarray(r['mppi_ess'], dtype=float)
        if ess.size != r['n_replans'] * n_iters or not np.isfinite(ess).all():
            raise ValueError('Incorrect ESS logging; check reset and evaluator.')
        if np.any(ess < 1 - 1e-4) or np.any(ess > n_samples + 1e-3):
            raise ValueError('ESS out of range')


def load_stage(stage, candidates):
    stage_dir = output_dir / stage
    stage_config = {**config, 'stage': stage,
                    'candidates': [list(x) for x in candidates]}
    path = stage_dir / 'results.json'
    if not path.is_file():
        return {}, stage_config
    saved = json.loads(path.read_text(encoding='utf-8'))
    if saved.pop('config') != stage_config:
        raise ValueError(f'Incompatible saved protocol: {path}')
    if not set(saved).issubset({condition_label(*x) for x in candidates}):
        raise ValueError('Unexpected saved condition')
    for data in saved.values():
        validate(data, pairs_by_stage[stage])
    print(stage, '| recovered:', list(saved))
    return saved, stage_config


def run_stage(stage, candidates, results, stage_config):
    pairs = pairs_by_stage[stage]
    for lam, std in candidates:
        label = condition_label(lam, std)
        if label in results:
            print('Skipping completed condition:', label)
            continue
        print(f'\n{stage} | lambda={lam:g} | sampling std={std:g}')
        policy = PlannerPolicy(
            planner='mppi', model=model, action_mean=action_mean, action_std=action_std,
            H=H, K=K, receding_horizon=receding_horizon, n_samples=n_samples,
            n_elites=n_elites, n_iters=n_iters, temperature=lam, clip_actions=clip_actions,
            warm_start=warm_start, sampling_std=std, collect_mppi_diagnostics=True,
        )
        data = evaluate_planner(world, dataset, eval_callables, pairs, policy,
                                eval_budget=eval_budget, verbose=True)
        validate(data, pairs)
        results[label] = data
        save_results(output_dir / stage, results, stage_config)
    return results


def ranking(results, candidates):
    # Primary criterion: closed-loop successes. Predetermined tie-breaker:
    # prefer the settings closest to the original lambda=10, std=1 in log space.
    if not all(condition_label(*x) in results for x in candidates):
        raise ValueError('Complete the stage before selecting configurations.')
    return sorted(candidates, key=lambda x: (
        -sum(results[condition_label(*x)]['successes']),
        np.log(x[0]/10.)**2 + np.log(x[1])**2, x[0], x[1]))

# %%
# Stage 1: 21 configurations on 10 common tasks (210 evaluations).
screen_results, screen_config = load_stage('screen', grid)
screen_results = run_stage('screen', grid, screen_results, screen_config)
finalists = ranking(screen_results, grid)[:n_finalists]
print('Selected for refinement:', finalists)

# %%
# Stage 2: the three finalists on 30 new common tasks (90 evaluations).
# Recompute finalists from saved results if the kernel has been restarted.
screen_results, screen_config = load_stage('screen', grid)
finalists = ranking(screen_results, grid)[:n_finalists]
refine_results, refine_config = load_stage('refine', finalists)
refine_results = run_stage('refine', finalists, refine_results, refine_config)
best_lambda, best_std = ranking(refine_results, finalists)[0]

selection = {'temperature': best_lambda, 'sampling_std': best_std,
                 'selection_rule': 'refine successes; ties: log-distance to original settings',
                 'refinement_success_rate': refine_results[condition_label(best_lambda, best_std)]['success_rate'],
                 'test_pairs_file': str(pair_paths['test'].relative_to(repo_root)),
                 'test_pairs_sha256': sha256(pair_paths['test']),
                 'test_seed': seed, 'n_test': n_test,
                 'model_sha256': config['model_sha256'], 'calibration_config': config}
(output_dir / 'selected_parameters.json').write_text(json.dumps(selection, indent=2), encoding='utf-8')
print('Selected MPPI:', best_lambda, best_std)
print('Reserved test pairs:', pair_paths['test'])

# %%
# Analysis: reload explicitly from disk, so this cell cannot use stale results.
screen_results, _ = load_stage('screen', grid)
finalists = ranking(screen_results, grid)[:n_finalists]
refine_results, _ = load_stage('refine', finalists)
rows = []
for stage, candidates, results in (('screen', grid, screen_results),
                                    ('refine', finalists, refine_results)):
    for lam, std in candidates:
        label = condition_label(lam, std)
        if label not in results:
            continue
        data = results[label]
        rec = data['episodes']
        ess = np.concatenate([np.asarray(r['mppi_ess']) for r in rec])
        rows.append({'stage': stage, 'temperature': lam, 'sampling_std': std, 'n_eval': len(rec),
                         'successes': int(sum(data['successes'])), 'success_rate': data['success_rate'],
                         'mean_ess': float(ess.mean()) if ess.size else None,
                         'mean_seconds': float(np.mean([r['time_seconds'] for r in rec]))})
with (output_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
for r in rows:
    print(r)

print('Results saved to:', output_dir)
# The reserved test split is evaluated separately with diagnostics disabled.

# %%
