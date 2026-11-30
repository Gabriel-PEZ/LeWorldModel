# %%
"""Plot CEM success from experiment 04; no inference or simulator required."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# %%
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--metrics', type=Path, default=None)
parser.add_argument('--output-dir', type=Path, default=None)
parser.add_argument(
    '--show-intervals',
    action=argparse.BooleanOptionalAction,
    default=True,
)
args, _ = parser.parse_known_args()

root = next(
    (p for p in (Path.cwd(), *Path.cwd().parents)
     if (p / 'pyproject.toml').is_file()),
    None
)

if args.metrics is None:
    if root is None:
        raise FileNotFoundError(
            'Run from the repository or pass --metrics PATH.'
        )
    metrics_path = (
        root / 'results' / 'experiments'
        / '04_our_model_cem' / 'summary.csv'
    )
else:
    metrics_path = args.metrics

output_dir = args.output_dir or (
    root / 'results' / 'figures'
    if root is not None else metrics_path.parent
)

# %%
# Load experimental results.

with metrics_path.open(newline='', encoding='utf-8') as f:
    rows = list(csv.DictReader(f))

ours = sorted(
    (r for r in rows if r['model'] == 'ours'),
    key=lambda r: int(r['epoch'])
)

refs = [r for r in rows if r['model'] == 'official']

if not ours or len(refs) != 1 or len(ours) + len(refs) != len(rows):
    raise ValueError(
        'Expected training checkpoints and one compatible official reference.'
    )

rows = ours + refs
epochs = [int(r['epoch']) for r in ours]

if len(set(epochs)) != len(epochs):
    raise ValueError('Duplicate epochs.')

n = np.array([int(r['n_eval']) for r in rows])
successes = np.array([int(r['successes']) for r in rows])
y = np.array([float(r['success_rate']) for r in rows])

if (
    np.any(n <= 0)
    or len(set(n)) != 1
    or np.any(successes < 0)
    or np.any(successes > n)
    or not np.allclose(y, 100 * successes / n)
):
    raise ValueError('Inconsistent success counts or evaluation sizes.')

# %%
# Plot success rates with 95% Wilson confidence intervals.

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

x = np.arange(len(rows))
labels = [str(ep) for ep in epochs] + ['Official LeWM']
colors = ['C0'] * len(ours) + ['gray']

fig, ax = plt.subplots(figsize=(5.6, 3.2))

if args.show_intervals:

    lo = np.array([float(r['ci95_lower']) for r in rows])
    hi = np.array([float(r['ci95_upper']) for r in rows])

    if not (
        np.isfinite(lo).all()
        and np.isfinite(hi).all()
        and np.all(lo >= 0)
        and np.all(hi <= 100)
        and np.all(lo <= y + 1e-8)
        and np.all(hi >= y - 1e-8)
    ):
        raise ValueError('Invalid Wilson intervals.')

    bars = ax.bar(
        x,
        y,
        width=0.6,
        color=colors,
        yerr=np.maximum(0, np.vstack([y - lo, hi - y])),
        capsize=4,
    )

    ax.legend(
        handles=[bars.errorbar],
        labels=['95% Wilson CI'],
        loc='upper left',
        frameon=True,
    )

    label_y = hi

else:

    ax.bar(x, y, width=0.6, color=colors)
    label_y = y

for i, value in enumerate(y):
    ax.text(
        i,
        label_y[i] + 2,
        f'{value:g}%',
        ha='center',
        va='bottom',
        fontsize=10,
    )

ax.set_xticks(x, labels)
ax.set_title('CEM control performance')
ax.set_xlabel('Cumulative epochs')
ax.set_ylabel('Success rate (%)')
ax.set_ylim(0, 110)
ax.set_yticks(np.arange(0, 101, 20))
ax.set_axisbelow(True)
ax.grid(True, alpha=0.25)

fig.tight_layout()

# %%
# Save figures.

output_dir.mkdir(parents=True, exist_ok=True)

name = 'cem_success_by_checkpoint' + (
    '_poster' if args.show_intervals else '_without_intervals'
)

fig.savefig(
    output_dir / f'{name}.pdf',
    bbox_inches='tight'
)

fig.savefig(
    output_dir / f'{name}.png',
    dpi=300,
    bbox_inches='tight'
)

plt.close(fig)

print(f'Saved {name} in {output_dir.resolve()} | {n[0]} tasks per model')

# %%
