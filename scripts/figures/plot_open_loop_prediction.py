# %%
"""Plot open-loop prediction errors from evaluate_learning.py (no inference).

Run from the repository or a subdirectory. Use --metrics and --output-dir
for custom paths, and --epoch to select a specific evaluated checkpoint.
"""
import argparse  # noqa: I001
import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--metrics', type=Path)
parser.add_argument('--output-dir', type=Path)
parser.add_argument('--epoch', type=int)
args, _ = parser.parse_known_args()

root = next(
    (p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'pyproject.toml').is_file()),
    None,
)
metrics_path = args.metrics
if metrics_path is None:
    if root is None:
        raise FileNotFoundError('Run from the repository or pass --metrics PATH.')
    metrics_path = root / 'results' / 'archive' / 'pusht_lewm_e070' / 'learning_metrics.csv'

output_dir = args.output_dir
if output_dir is None:
    if root is None:
        raise ValueError('Pass --output-dir PATH when running outside the repository.')
    output_dir = root / 'results' / 'figures'

# %%
# Load experimental results.
with metrics_path.open(newline='', encoding='utf-8') as f:
    rows = list(csv.DictReader(f))

# %%
# Select a checkpoint and validate the three MSE series.
if not rows:
    raise ValueError('No evaluated checkpoints in learning_metrics.csv.')
by_epoch = {int(r['epoch']): r for r in rows}
if len(by_epoch) != len(rows):
    raise ValueError('Duplicate epochs in learning_metrics.csv.')
epoch = max(by_epoch) if args.epoch is None else args.epoch
if epoch not in by_epoch:
    raise ValueError(f'Epoch {epoch} not evaluated. Available: {sorted(by_epoch)}')
row = by_epoch[epoch]
horizons = np.arange(1, 4)


def values(prefix):
    result = np.array([float(row[f'{prefix}_h{h}']) for h in horizons])
    if not np.isfinite(result).all() or np.any(result < 0):
        raise ValueError(f'Invalid MSE: {prefix}, epoch {epoch}')
    return result


correct = values('mse')
wrong = values('wrong')
persistence = values('persistence')

# %%
# Plot.
plt.style.use('default')
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "medium",
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
})
fig, ax = plt.subplots(figsize=(4.2, 3.2))
ax.plot(horizons, correct, 'o-', linewidth=2, markersize=5, label='Correct actions')
ax.plot(horizons, wrong, 'o--', linewidth=2, markersize=5, label="Shuffled actions")
ax.plot(horizons, persistence, 'o:', linewidth=2, markersize=5, label='Constant latent')
ax.set(title='Open-loop prediction',
       xlabel='Prediction horizon (latent steps)', ylabel='Latent MSE',
       xticks=horizons, ylim=(0, None))
ax.set_axisbelow(True)
ax.grid(True, alpha=0.25)
ax.legend(loc='upper left')
fig.tight_layout()

# %%
# Save figures.
output_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(output_dir / 'open_loop_prediction_poster.pdf', bbox_inches='tight')
fig.savefig(output_dir / 'open_loop_prediction_poster.png', dpi=300, bbox_inches='tight')
plt.close(fig)

print(f'Open-loop prediction | Epoch {epoch} | {output_dir.resolve()}')
for h, c, w, p in zip(horizons, correct, wrong, persistence):
    print(f'h={h}: correct={c:.6f}, wrong={w:.6f}, persistence={p:.6f}')
