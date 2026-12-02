# %%
"""PushT: frozen-encoder linear probes and effective rank.
Run from the LeWorldModel repository (or a subdirectory), in its usual env.
Only trusted local checkpoints / the existing official loader are used.
No world-model training, BN recalibration, or simulator interaction.
"""
import csv
import gc
import hashlib
import json
import re
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
from sklearn.linear_model import LinearRegression  # type: ignore
from torch.utils.data import DataLoader, Dataset

from leworldmodel.experiments.artifacts import sha256_file
from leworldmodel.models.model import LeWorldModel


# %%
# Helpers: fixed episode-disjoint split, frozen features, metrics.
def model_hash(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        v = value.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str((v.dtype, tuple(v.shape))).encode())
        h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def sample_rows(episode_idx, step_idx, episodes, frames_per_episode, seed):
    """Uniformly spaced temporal strata, one random frame per stratum."""
    rng = np.random.default_rng(seed)
    order = np.argsort(episode_idx, kind='stable')
    sorted_ids = episode_idx[order]
    rows, groups = [], []
    for ep in episodes:
        lo, hi = np.searchsorted(sorted_ids, ep, side='left'), np.searchsorted(sorted_ids, ep, side='right')
        candidates = order[lo:hi]
        candidates = candidates[np.argsort(step_idx[candidates], kind='stable')]
        if len(candidates) < frames_per_episode:
            raise ValueError(f'Episode {ep} too short: {len(candidates)} frames')
        if len(np.unique(step_idx[candidates])) != len(candidates):
            raise ValueError(f'Duplicate timesteps in episode {ep}')
        selected = [int(rng.choice(part)) for part in np.array_split(candidates, frames_per_episode)]
        rows.extend(selected)
        groups.extend([int(ep)] * frames_per_episode)
    rows, groups = np.asarray(rows, dtype=np.int64), np.asarray(groups, dtype=np.int64)
    order = np.argsort(rows)
    return rows[order], groups[order]


class ProbeImages(Dataset):
    def __init__(self, path, rows):
        self.path, self.rows, self.file = path, rows, None
        self.mean = torch.tensor([.485, .456, .406]).view(3, 1, 1)
        self.std = torch.tensor([.229, .224, .225]).view(3, 1, 1)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.file is None:
            self.file = h5py.File(self.path, 'r')
        image = np.asarray(self.file['pixels'][int(self.rows[i])])
        if image.shape != (224, 224, 3) or image.dtype != np.uint8:
            raise ValueError(f'Unexpected pixel format: {image.shape}, {image.dtype}')
        x = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255.
        return (x - self.mean) / self.std

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None


def extract(model, kind, path, rows, batch_size, device):
    ds = ProbeImages(path, rows)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0,
                        pin_memory=device.type == 'cuda')
    features = []
    model.eval().requires_grad_(False)
    try:
        with torch.inference_mode():
            for i, x in enumerate(loader):
                x = x.to(device, non_blocking=True)
                if kind == 'our':
                    z = model.encoder(x)
                else:
                    # Same official encode interface as PlannerPolicy / exp. 05.
                    z = model.encode({'pixels': x[:, None]})['emb']
                    if z.ndim != 3 or z.shape[1] != 1:
                        raise ValueError(f'Unexpected official latent shape {z.shape}')
                    z = z[:, 0]
                if z.shape != (len(x), 192) or not torch.isfinite(z).all():
                    raise ValueError(f'Invalid latents: {z.shape}')
                features.append(z.float().cpu().numpy())
                if (i + 1) % 100 == 0:
                    print(f'  {min((i+1)*batch_size, len(ds))}/{len(ds)} images', flush=True)
    finally:
        ds.close()
    return np.concatenate(features)


def targets(state):
    # State: agent x,y; block x,y; block angle (radians).
    # Circular embedding avoids the discontinuity between 0 and 2*pi.
    return np.column_stack([state[:, :4], np.sin(state[:, 4]), np.cos(state[:, 4])])


def effective_rank(z):
    z = z.astype(np.float64)
    z -= z.mean(axis=0)
    eig = np.linalg.eigvalsh(z.T @ z / (len(z) - 1)).clip(0)
    if eig.sum() <= 0:
        return 0., 0.
    p = eig[eig > 0] / eig.sum()
    # Shannon effective rank of covariance (variance-spectrum entropy).
    erank = float(np.exp(-np.sum(p * np.log(p))))
    # Alternative convention: entropy of singular values of centered Z.
    q = np.sqrt(eig[eig > 0]); q /= q.sum()
    return erank, float(np.exp(-np.sum(q * np.log(q))))


def group_metrics(y, pred, theta):
    residual = pred - y
    mse = np.mean(residual**2, axis=0)
    var = np.var(y, axis=0)
    r2 = np.divide(mse, var, out=np.full_like(mse, np.nan), where=var > 0)
    r2 = 1 - r2
    yc, pc = y-y.mean(0), pred-pred.mean(0)
    den = np.sqrt(np.sum(yc**2, 0)*np.sum(pc**2, 0))
    r = np.divide(np.sum(yc*pc, 0), den, out=np.full_like(den, np.nan), where=den>0)
    angle = np.arctan2(pred[:, 4], pred[:, 5])
    error = np.arctan2(np.sin(angle-theta), np.cos(angle-theta))
    out = {}
    for name, sl in [('agent', slice(0,2)), ('block', slice(2,4)), ('angle_sincos', slice(4,6))]:
        out[name+'_r2'] = float(np.mean(r2[sl]))
        out[name+'_pearson'] = float(np.mean(r[sl]))
        out[name+'_mse'] = float(np.mean(mse[sl]))
    out['angle_mae_deg'] = float(np.mean(np.abs(error))*180/np.pi)
    out['angle_rmse_deg'] = float(np.sqrt(np.mean(error**2))*180/np.pi)
    out['agent_rmse_2d'] = float(np.sqrt(np.mean(np.sum(residual[:,:2]**2, 1))))
    out['block_rmse_2d'] = float(np.sqrt(np.mean(np.sum(residual[:,2:4]**2, 1))))
    return out


def bootstrap_ci(y, pred, theta, episodes, n_boot, seed):
    # Resample complete episodes, not individual correlated frames.
    # Fixed fitted probe; intervals describe test-set sampling variability.
    order = np.argsort(episodes, kind='stable')
    unique, counts = np.unique(episodes[order], return_counts=True)
    if np.any(counts != counts[0]):
        raise ValueError('Expected identical frame count per episode')
    rows = order.reshape(len(unique), counts[0])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        idx = rows[rng.integers(0, len(rows), size=len(rows))].reshape(-1)
        draws.append(group_metrics(y[idx], pred[idx], theta[idx]))
    out = {}
    for key in draws[0]:
        vals = np.array([d[key] for d in draws])
        if np.isfinite(vals).all():
            out[key+'_lo'], out[key+'_hi'] = map(float, np.quantile(vals, [.025, .975]))
    return out


def write_csv(path, records):
    fields = list(dict.fromkeys(k for row in records for k in row))
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(records)


# %%
# Configuration. Keep unchanged when adding E40/E50.
repo_root = next(p for p in (Path.cwd(), *Path.cwd().parents)
                 if (p / 'pyproject.toml').is_file())
data_path = repo_root / 'data' / 'pusht' / 'pusht_expert_train.h5'
run_name = 'pusht_lewm'
if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', run_name):
    raise ValueError('Run name must start with a letter or digit and use only letters, digits, _ or -.')
checkpoint_dir = repo_root / 'checkpoints' / run_name
output_dir = repo_root / 'results' / 'experiment_runs' / '06_physical_linear_probing' / run_name
state_key = 'state'
# stable-worldmodel PushT: first five entries agent xy, block xy, angle radians.
# Check the printed schema against YOUR dataset if using a different version.
state_columns = [0, 1, 2, 3, 4]
n_fit_episodes = 1000
n_test_episodes = 1000
frames_per_episode = 5
batch_size = 32  # decrease on CUDA OOM; no effect on split
seed = 3072
n_boot = 500
include_official = True
# Discover only completed, BN-calibrated snapshots (E40/E50 automatically added).
checkpoints = sorted(checkpoint_dir.glob('epoch_*_bn_calibrated.pt'),
                     key=lambda p: int(p.name.split('_')[1]))
if not checkpoints:
    raise FileNotFoundError(f'No calibrated checkpoints in {checkpoint_dir}')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(seed)
if device.type == 'cuda':
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
output_dir.mkdir(parents=True, exist_ok=True)
print('Device:', device, '| Checkpoints:', [p.name for p in checkpoints])

# %%
# Metadata checks: never use episodes involved in our world-model training/BN/validation.
# weights_only=False because our own trusted snapshots include NumPy metadata.
reserved = None
for path in checkpoints:
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    ep = int(path.name.split('_')[1])
    if int(ckpt['epoch']) != ep or not ckpt.get('bn_calibrated') or int(ckpt['bn_source_epoch']) != ep:
        raise ValueError(f'Invalid calibrated checkpoint: {path}')
    test_ids = np.sort(np.asarray(ckpt['test_episodes'], dtype=np.int64))
    if reserved is None:
        reserved = test_ids
    if not np.array_equal(reserved, test_ids):
        raise ValueError('Checkpoints do not share reserved test episodes')
    if 'previous_episodes' not in ckpt and ep > 10:
        raise ValueError('Missing previous episode metadata')
    used = set(ckpt['train_episodes']) | set(ckpt.get('previous_episodes', [])) | set(ckpt['val_episodes'])
    if used.intersection(reserved.tolist()):
        raise ValueError(f'World-model episode leakage at E{ep}')
    del ckpt
    gc.collect()
if len(np.unique(reserved)) != len(reserved) or len(reserved) < n_fit_episodes+n_test_episodes:
    raise ValueError('Insufficient distinct reserved episodes')

# %%
# Fixed probe split and HDF5 schema. Sampling is independent of any model scores.
with h5py.File(data_path, 'r') as f:
    print('HDF5 schema:', {k: (v.shape, str(v.dtype)) for k,v in f.items() if isinstance(v,h5py.Dataset)})
    if state_key not in f:
        raise KeyError(f'Missing {state_key!r}; inspect HDF5 schema and set the physical state key explicitly')
    episode_idx = np.asarray(f['episode_idx'][:]).flatten()
    step_idx = np.asarray(f['step_idx'][:]).flatten()
    state_ds = f[state_key]
    if state_ds.ndim != 2 or state_ds.shape[1] not in (5,7) or max(state_columns) >= state_ds.shape[1]:
        raise ValueError(f'Unexpected state shape {state_ds.shape}; verify column semantics before adapting')
    if not len(episode_idx) == len(step_idx) == len(state_ds) == len(f['pixels']):
        raise ValueError('HDF5 row alignment failure')
    if not np.isin(reserved, np.unique(episode_idx)).all():
        raise ValueError('Reserved episodes missing from dataset')
    shuffled = np.random.default_rng(seed).permutation(reserved)
    fit_eps = shuffled[:n_fit_episodes]
    test_eps = shuffled[n_fit_episodes:n_fit_episodes+n_test_episodes]
    fit_rows, fit_groups = sample_rows(episode_idx, step_idx, fit_eps, frames_per_episode, seed+1)
    test_rows, test_groups = sample_rows(episode_idx, step_idx, test_eps, frames_per_episode, seed+2)
    fit_state = np.asarray(state_ds[fit_rows], dtype=np.float64)[:, state_columns]
    test_state = np.asarray(state_ds[test_rows], dtype=np.float64)[:, state_columns]
    if not np.isfinite(fit_state).all() or not np.isfinite(test_state).all():
        raise ValueError('Non-finite physical labels; investigate rather than dropping rows per model')
assert not np.intersect1d(fit_groups, test_groups).size
assert not np.intersect1d(fit_rows, test_rows).size
print('State columns: agent x/y, block x/y, angle rad')
print('Fit label ranges:', fit_state.min(0), fit_state.max(0))
print('First three labels:', fit_state[:3])
print('Probe fit / test:', len(fit_rows), len(test_rows), 'images')

# Record actual sampled rows, labels, and source file metadata. The HDF5 image bytes
# are not fully hashed (large dataset); do not replace this file during experiments.
h = hashlib.sha256()
for a in (fit_rows, test_rows, fit_groups, test_groups, fit_state, test_state):
    h.update(np.ascontiguousarray(a).tobytes())
protocol = {'dataset': str(data_path.resolve()), 'dataset_size': data_path.stat().st_size,
                'dataset_mtime_ns': data_path.stat().st_mtime_ns,
                'split_hash': h.hexdigest(), 'seed': seed, 'state_key': state_key,
                'state_columns': state_columns, 'n_fit_episodes': n_fit_episodes,
                'n_test_episodes': n_test_episodes, 'frames_per_episode': frames_per_episode,
                'n_boot': n_boot, 'preprocessing': 'uint8 RGB /255, ImageNet normalization',
                'probe': 'OLS with intercept, sin/cos angle targets, no tuning',
                'effective_rank': 'entropy of centered covariance eigenvalues; also singular-value convention',
                'device': str(device), 'torch_version': str(torch.__version__)}
protocol_file = output_dir / 'protocol.json'
if protocol_file.exists() and json.loads(protocol_file.read_text()) != protocol:
    raise ValueError('Existing output uses different protocol; choose a new output directory')
protocol_file.write_text(json.dumps(protocol, indent=2), encoding='utf-8')
np.savez_compressed(output_dir/'probe_split.npz', fit_rows=fit_rows, test_rows=test_rows,
                    fit_groups=fit_groups, test_groups=test_groups, fit_state=fit_state, test_state=test_state)

# %%
# Fit a fresh linear probe for each frozen encoder, exactly the same samples.
y_fit, y_test = targets(fit_state), targets(test_state)
rows = np.concatenate([fit_rows, test_rows])
records = []
for path in checkpoints + ([None] if include_official else []):
    kind = 'our' if path is not None else 'official'
    if kind == 'our':
        epoch = int(path.name.split('_')[1]); label = f'Epoch {epoch}'
        digest = sha256_file(path)
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        model = LeWorldModel(params_encoder=ckpt['params_encoder'], params_predictor=ckpt['params_predictor'])
        model.load_state_dict(ckpt['model'], strict=True)
        del ckpt
    else:
        from leworldmodel.baselines.authors import load_authors_model
        model = load_authors_model()
        epoch = None; label = 'Official LeWM'; digest = model_hash(model)
    model = model.to(device).eval().requires_grad_(False)
    print('\n', label, flush=True)
    cache_path = output_dir / f'{kind}_{epoch or "reference"}_{digest[:16]}_features.npz'
    if cache_path.exists():
        with np.load(cache_path) as cached:
            if str(cached['split_hash']) != protocol['split_hash'] or str(cached['model_hash']) != digest:
                raise ValueError('Feature cache identity mismatch')
            z = cached['z']
    else:
        z = extract(model, kind, data_path, rows, batch_size, device)
        np.savez_compressed(cache_path, z=z, split_hash=protocol['split_hash'], model_hash=digest)
    if z.shape != (len(rows),192) or not np.isfinite(z).all():
        raise ValueError('Unexpected cached features')
    del model
    gc.collect()
    if device.type == 'cuda': torch.cuda.empty_cache()
    z_fit, z_test = z[:len(fit_rows)].astype(np.float64), z[len(fit_rows):].astype(np.float64)
    # OLS: one multi-output linear map, equivalent to six separate regressions.
    # No test-fitted normalization, early stopping or hyperparameter selection.
    probe = LinearRegression(fit_intercept=True).fit(z_fit, y_fit)
    pred = probe.predict(z_test)
    erank, erank_sv = effective_rank(z_test)
    metrics = group_metrics(y_test, pred, test_state[:,4])
    ci = bootstrap_ci(y_test, pred, test_state[:,4], test_groups, n_boot, seed+3)
    record = dict(model=label, epoch=epoch, checkpoint_hash=digest,
                  n_fit=len(fit_rows), n_test=len(test_rows),
                  effective_rank=erank, effective_rank_singular_values=erank_sv,
                  mean_dimension_std=float(z_test.std(axis=0, ddof=1).mean()), **metrics, **ci)
    records.append(record)
    np.savez_compressed(output_dir/f'{kind}_{epoch or "reference"}_predictions.npz',
                        rows=test_rows, episodes=test_groups, true=y_test, pred=pred,
                        theta=test_state[:,4], coef=probe.coef_, intercept=probe.intercept_,
                        model_hash=digest)
    write_csv(output_dir/'metrics.csv', records)
    print(f'Rank {erank:.2f} | R2 agent {metrics["agent_r2"]:.3f} | block {metrics["block_r2"]:.3f} | angle {metrics["angle_sincos_r2"]:.3f} | angle MAE {metrics["angle_mae_deg"]:.2f} deg')

# %%
print('Results saved to', output_dir)

# %%
