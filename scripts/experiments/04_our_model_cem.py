# %%

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from leworldmodel.experiments.pusht_eval import (
    PlannerPolicy,
    build_pusht_world,
    evaluate_planner,
    load_or_create_pairs,
    save_results,
)
from leworldmodel.models.model import LeWorldModel


# %%
# Compatibility adapter: expose the interface used by the official-model planner.
# Images are already preprocessed by PlannerPolicy. Do not normalize twice.
class PredictorAdapter(nn.Module):
    def __init__(self, predictor):
        super().__init__()
        self.base = predictor

    @property
    def pos_embedding(self):
        return self.base.E_pos

    @property
    def E_pos(self):
        return self.base.E_pos

    def forward(self, z, actions, mask=True):
        return self.base(z, actions, mask=mask)

    def predict_embedded(self, z, embedded_actions):
        # Same operations as our Predictor.forward, AFTER its action embedder.
        p = self.base
        z = z + p.E_pos[:, :z.shape[1], :]
        for block in p.transformer_blocks:
            z = block(z, embedded_actions, True)
        return p.proj(p.ln(z))


class PlanningAdapter(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.encoder
        self.predictor = PredictorAdapter(model.predictor)

    @property
    def action_encoder(self):
        return self.predictor.base.action_embedder

    def encode(self, info):
        pixels = info['pixels']  # (B, T, C, H, W), normalized by evaluator
        if pixels.ndim != 5 or pixels.shape[2] != 3:
            raise ValueError(f'Expected (B,T,3,H,W); got {pixels.shape}')
        if not pixels.is_floating_point():
            raise TypeError('PlannerPolicy must preprocess images before encode')
        b, t = pixels.shape[:2]
        z = self.encoder(pixels.flatten(0, 1)).reshape(b, t, -1)
        return {**info, 'emb': z}

    def predict(self, z, embedded_actions):
        return self.predictor.predict_embedded(z, embedded_actions)


# %%
repo_root = next(p for p in (Path.cwd(), *Path.cwd().parents)
                 if (p / 'pyproject.toml').is_file())
dataset_path = repo_root / 'data' / 'pusht' / 'pusht_expert_train.h5'
authors_repo = repo_root.parent / 'le-wm-official'
pairs_path = repo_root / 'results' / 'pusht_eval_pairs_50.json'
reference_path = repo_root / 'results' / 'experiments' / '01_reference' / 'results.json'
checkpoint_dir = repo_root / 'checkpoints' / 'run_02'
output_dir = repo_root / 'results' / 'experiments' / '04_our_model_cem'

epochs_to_evaluate = (10, 20, 30, 40, 50, 60)  # append 40, 50 when available; retain earlier epochs to resume
seed = 42
n_eval = 50
H = 5
K = 5
receding_horizon = 5
goal_offset = 25
eval_budget = 50
n_samples = 300
n_elites = 30
n_iters = 30
temperature = 10.0  # unused by CEM; same PlannerPolicy signature as 01
clip_actions = True
warm_start = False  # no warm-start in reference 01

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
for path in (dataset_path, authors_repo / 'config' / 'eval' / 'pusht.yaml', pairs_path):
    if not path.is_file():
        raise FileNotFoundError(path)
checkpoint_paths = {ep: checkpoint_dir / f'epoch_{ep:03d}_bn_calibrated.pt'
                    for ep in epochs_to_evaluate}
for path in checkpoint_paths.values():
    if not path.is_file():
        raise FileNotFoundError(path)

# %%
# Never regenerate the benchmark; compare the same ordered tasks as experiment 01.
pairs_hash = hashlib.sha256(pairs_path.read_bytes()).hexdigest()
pairs = load_or_create_pairs(dataset_path, pairs_path, seed=seed,
                             n_eval=n_eval, goal_offset=goal_offset)
if len(pairs) != n_eval or hashlib.sha256(pairs_path.read_bytes()).hexdigest() != pairs_hash:
    raise RuntimeError('Unexpected change in fixed evaluation pairs')


def validate_results(data):
    records = data['episodes']
    if len(data['successes']) != n_eval or len(records) != n_eval:
        raise ValueError('Incomplete evaluation')
    for record, row, episode, step in zip(records, pairs.selected_rows,
                                          pairs.episodes, pairs.start_steps):
        if (int(record['selected_row']), int(record['episode']), int(record['start_step'])) != (
            int(row), int(episode), int(step)
        ):
            raise ValueError('Evaluation tasks or ordering differ from fixed pairs')


# %%
# Record checkpoint identity and evaluation protocol for safe resume.
# Hash in chunks rather than reading potentially large checkpoints into RAM.
def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


protocol = {
    'dataset': dataset_path.name,
    'pairs_file': str(pairs_path.relative_to(repo_root)),
    'seed': seed, 'n_eval': n_eval, 'horizon': H, 'action_block': K,
    'receding_horizon': receding_horizon, 'goal_offset': goal_offset,
    'eval_budget': eval_budget, 'n_samples': n_samples, 'n_elites': n_elites,
    'n_iters': n_iters, 'temperature': temperature, 'clip_actions': clip_actions,
    'bounded_planning': True,
}
config = {
    **protocol, 'experiment': 'our_model_cem', 'model': 'run_02',
    'planner': 'cem', 'warm_start': warm_start, 'bn_calibrated': True,
    'action_stats': 'from_each_training_checkpoint', 'pairs_sha256': pairs_hash,
    'device': str(device),
    'checkpoints': {str(ep): {'path': str(path.relative_to(repo_root)),
                              'sha256': sha256_file(path)}
                    for ep, path in checkpoint_paths.items()},
}
output_dir.mkdir(parents=True, exist_ok=True)
results_file = output_dir / 'results.json'
results = {}
if results_file.is_file():
    saved = json.loads(results_file.read_text(encoding='utf-8'))
    # Allow adding checkpoints, but never change the benchmark or reuse results
    # for a checkpoint whose identity has changed.
    saved_config = saved.get('config', {})
    saved_checkpoints = saved_config.get('checkpoints', {})
    current_checkpoints = config['checkpoints']
    if ({k: v for k, v in saved_config.items() if k != 'checkpoints'} !=
            {k: v for k, v in config.items() if k != 'checkpoints'}):
        raise ValueError('Existing results use a different protocol. Choose a new output_dir.')
    if not isinstance(saved_checkpoints, dict) or any(
            current_checkpoints.get(ep) != identity
            for ep, identity in saved_checkpoints.items()):
        raise ValueError('Existing checkpoint identity changed or was removed. Choose a new output_dir.')
    results = {k: v for k, v in saved.items() if k != 'config'}
    if not set(results).issubset({f'epoch_{int(ep):03d}' for ep in saved_checkpoints}):
        raise ValueError('Unexpected saved condition')
    for data in results.values():
        validate_results(data)

# %%
# Compare to the measured CEM reference only if its settings and tasks match.
reference_cem = None

if reference_path.is_file():
    reference = json.loads(reference_path.read_text(encoding='utf-8'))
    ref_cfg = reference.get('config', {})

    same_config = (
        ref_cfg.get('model') == 'authors_pretrained_pusht'
        and all(
            ref_cfg.get(k) == v
            for k, v in protocol.items()
            if k != 'temperature'
        )
        and ref_cfg.get('warm_start', False) == warm_start
        and ref_cfg.get('pairs_sha256', pairs_hash) == pairs_hash
    )

    if same_config and 'cem' in reference:
        validate_results(reference['cem'])
        reference_cem = reference['cem']
        print('Official CEM reference loaded successfully.')
    else:
        print('Official reference omitted: incompatible configuration.')

# %%
# Load and freeze one checkpoint at a time to limit GPU memory.
def load_our_model(path, epoch):
    # Only load trusted, locally produced checkpoints (contains Python/NumPy objects).
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    if (int(ckpt['epoch']) != epoch or not ckpt.get('bn_calibrated', False)
            or int(ckpt['bn_source_epoch']) != epoch):
        raise ValueError(f'Wrong epoch or uncalibrated checkpoint: {path}')
    if ckpt['params_predictor']['frame_skip'] != K:
        raise ValueError('Checkpoint frame skip differs from benchmark')
    model = LeWorldModel(params_encoder=ckpt['params_encoder'],
                         params_predictor=ckpt['params_predictor'])
    model.load_state_dict(ckpt['model'], strict=True)
    model.eval().requires_grad_(False)
    adapter = PlanningAdapter(model).to(device).eval().requires_grad_(False)
    mean = torch.as_tensor(ckpt['action_mean'], dtype=torch.float32, device=device).reshape(-1)
    std = torch.as_tensor(ckpt['action_std'], dtype=torch.float32, device=device).reshape(-1)
    if (mean.numel() != 2 or std.numel() != 2 or not torch.isfinite(mean).all()
            or not torch.isfinite(std).all() or not (std > 0).all()):
        raise ValueError('Invalid action normalization in checkpoint')

    # Check that the adapter does not change the native model computation.
    with torch.no_grad():
        n = ckpt['params_predictor']['N']
        d = ckpt['params_predictor']['embedding_dim']
        a_dim = K * ckpt['params_predictor']['action_dim']
        z = torch.zeros(2, n, d, device=device)
        a = torch.linspace(-1, 1, 2 * n * a_dim, device=device).reshape(2, n, a_dim)
        expected = adapter.predictor(z, a)
        actual = adapter.predict(z, adapter.action_encoder(a))
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    # Report possible train/validation overlap; do not filter the common benchmark.
    trained = set(ckpt['train_episodes']) | set(ckpt.get('previous_episodes', []))
    val = set(ckpt['val_episodes'])
    test = set(ckpt['test_episodes'])
    overlap = {
        'train': sum(int(e) in trained for e in pairs.episodes),
        'validation': sum(int(e) in val for e in pairs.episodes),
        'reserved_test': sum(int(e) in test for e in pairs.episodes),
    }
    print(f'Epoch {epoch} | benchmark task counts by episode membership: {overlap}')
    return adapter, mean, std, overlap


# %%
print('Device:', device, '| Fixed pairs:', len(pairs))
world, dataset, eval_callables = build_pusht_world(dataset_path, authors_repo,
                                                   eval_budget=eval_budget)
for epoch, path in checkpoint_paths.items():
    label = f'epoch_{epoch:03d}'
    if label in results:
        print('Skipping completed condition:', label)
        continue
    model, action_mean, action_std, overlap = load_our_model(path, epoch)
    policy = PlannerPolicy(
        planner='cem', model=model, action_mean=action_mean, action_std=action_std,
        H=H, K=K, receding_horizon=receding_horizon, n_samples=n_samples,
        n_elites=n_elites, n_iters=n_iters, temperature=temperature,
        clip_actions=clip_actions, warm_start=warm_start,
    )
    data = evaluate_planner(world, dataset, eval_callables, pairs, policy,
                            eval_budget=eval_budget, verbose=True)
    validate_results(data)
    data['episode_membership_counts'] = overlap
    results[label] = data
    save_results(output_dir, results, config, filename='results.json')
    print(f"{label}: {sum(data['successes'])}/{n_eval} successes")
    del policy, model, action_mean, action_std
    if device.type == 'cuda':
        torch.cuda.empty_cache()

# %%
# Numerical summary: success rate with the measured official baseline.
def wilson95(n_ok, n):
    z = 1.96
    p = n_ok / n
    denom = 1 + z**2/n
    center = (p + z**2/(2*n))/denom
    radius = z*np.sqrt(p*(1-p)/n + z**2/(4*n*n))/denom
    return 100*max(0, center-radius), 100*min(1, center+radius)

rows = []
for ep in epochs_to_evaluate:
    data = results[f'epoch_{ep:03d}']
    n_ok = int(np.count_nonzero(data['successes']))
    low, high = wilson95(n_ok, n_eval)
    rows.append(dict(model='ours', epoch=ep, n_eval=n_eval, successes=n_ok,
                     success_rate=100*n_ok/n_eval, ci95_lower=low, ci95_upper=high,
                     seconds_per_episode=data['time_seconds']/n_eval,
                     **{f'{k}_tasks': v for k, v in data['episode_membership_counts'].items()}))
if reference_cem is not None:
    n_ok = int(np.count_nonzero(reference_cem['successes']))
    low, high = wilson95(n_ok, n_eval)
    rows.append({'model': 'official', 'epoch': '', 'n_eval': n_eval, 'successes': n_ok,
                     'success_rate': 100*n_ok/n_eval, 'ci95_lower': low, 'ci95_upper': high,
                     'seconds_per_episode': reference_cem['time_seconds']/n_eval,
                     'train_tasks': '', 'validation_tasks': '', 'reserved_test_tasks': ''})

with (output_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for row in rows:
    print(f"{row['model']} {row['epoch']}: {row['successes']}/{n_eval} "
          f"({row['success_rate']:.0f}%)")


print('Results saved to', output_dir)

# %%