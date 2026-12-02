# %%
"""Plot saved MPPI calibration results without running the simulator."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

repo_root = next(
    p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'pyproject.toml').is_file()
)
results_dir = repo_root / 'results' / 'experiments' / '01_mppi_calibration'
output_dir = repo_root / 'results' / 'figures'

# %%
# Load experimental results.
screen_path = results_dir / 'screen' / 'results.json'
refine_path = results_dir / 'refine' / 'results.json'
if not screen_path.is_file():
    raise FileNotFoundError(f'Missing published screening results from 01_mppi_calibration.py: {screen_path}')

screen_results = json.loads(screen_path.read_text(encoding='utf-8'))
config = screen_results.pop('config')
refine_results = {}
finalists = []
if refine_path.is_file():
    refine_results = json.loads(refine_path.read_text(encoding='utf-8'))
    refine_config = refine_results.pop('config')
    if ({k: v for k, v in config.items() if k not in ('stage', 'candidates')} !=
            {k: v for k, v in refine_config.items() if k not in ('stage', 'candidates')}):
        raise ValueError('Screening and refinement protocols differ.')
    finalists = refine_config['candidates']

print('Screening conditions:', len(screen_results))
print('Refinement conditions:', len(refine_results))

# %%
# Screening: success rate and ESS for each (temperature, sampling std).
def condition_label(lam, std):
    return f'mppi_lambda_{lam:g}_std_{std:g}'


def episode_ess(data):
    return np.concatenate([np.asarray(r['mppi_ess'], dtype=float) for r in data['episodes']])


temperatures = config['temperatures']
sampling_stds = config['sampling_stds']
n_samples = config['n_samples']
n_iters = config['n_iters']
success = np.full((len(sampling_stds), len(temperatures)), np.nan)
mean_ess = np.full_like(success, np.nan)
for i, std in enumerate(sampling_stds):
    for j, lam in enumerate(temperatures):
        label = condition_label(lam, std)
        if label not in screen_results:
            continue
        data = screen_results[label]
        success[i, j] = data['success_rate']
        ess = episode_ess(data)
        if ess.size:
            mean_ess[i, j] = ess.mean()

# ESS evolution per optimizer iteration, averaged over all observed replans.
refine_ess = []
for lam, std in finalists:
    label = condition_label(lam, std)
    if label not in refine_results:
        continue
    ess = episode_ess(refine_results[label])
    if ess.size:
        refine_ess.append((lam, std, ess.reshape(-1, n_iters).mean(axis=0)))

# %%
# Report figure: screening heatmaps (not held-out performance).
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
heatmaps = [(success, 'Screening success (%)', 100), (mean_ess, 'Mean ESS', n_samples)]
for ax, (values, title, vmax) in zip(axes, heatmaps):
    im = ax.imshow(values, aspect='auto', vmin=0, vmax=vmax)
    for i, j in np.ndindex(values.shape):
        if np.isfinite(values[i, j]):
            ax.text(j, i, f'{values[i, j]:.0f}', ha='center', va='center',
                    color='white' if values[i, j] < vmax * .5 else 'black')
    ax.set(xticks=range(len(temperatures)), xticklabels=temperatures,
           yticks=range(len(sampling_stds)), yticklabels=sampling_stds,
           xlabel='Temperature λ', ylabel='Sampling standard deviation',
           title=title)
    fig.colorbar(im, ax=ax)
fig.tight_layout()

ess_fig = None
if refine_results:
    ess_fig, ax = plt.subplots(figsize=(7, 4))
    iterations = np.arange(1, n_iters + 1)
    for lam, std, curve in refine_ess:
        ax.plot(iterations, curve, label=f'λ={lam:g}, std={std:g}')
    ax.set(xlabel='Optimization iteration', ylabel='Mean ESS',
           ylim=(0, n_samples), title='ESS on refinement tasks')
    ax.grid(alpha=.2)
    if ax.lines:
        ax.legend(frameon=False)
    ess_fig.tight_layout()
else:
    print('No refinement results yet. Run the refinement stage first.')

# %%
# Save and display.
output_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(output_dir / 'calibration_heatmaps.pdf', bbox_inches='tight')
fig.savefig(output_dir / 'calibration_heatmaps.png', dpi=300, bbox_inches='tight')
if ess_fig is not None:
    ess_fig.savefig(output_dir / 'ess_per_iteration.pdf', bbox_inches='tight')
    ess_fig.savefig(output_dir / 'ess_per_iteration.png', dpi=300, bbox_inches='tight')
plt.show()

print('Figures saved to:', output_dir)
