# %%
"""Plot CEM vs calibrated MPPI on either saved benchmark."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

repo_root = next(
    p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'pyproject.toml').is_file()
)
# Use the historical benchmark by default; the independent test remains available.
benchmark = 'reference'  # 'reference' or 'held_out'
benchmarks = {
    'reference': ('02_reference_planners', 'cem_vs_mppi_reference_poster'),
    'held_out': ('03_cem_vs_mppi', 'cem_vs_mppi_poster'),
}
experiment, figure_name = benchmarks[benchmark]
results_dir = repo_root / 'results' / 'experiments' / experiment
output_dir = repo_root / 'results' / 'figures'
planners = [('cem', 'CEM', 'C0'), ('mppi', 'MPPI', 'C1')]

# %%
# Load experimental results.
with (results_dir / 'results.json').open(encoding='utf-8') as f:
    results = json.load(f)
config = results['config']

# %%
# Success rate and mean end-to-end runtime per episode.
n_eval = config['n_eval']
keys, labels, colors = zip(*planners)
for key in keys:
    if key not in results or len(results[key]['episodes']) != n_eval or len(results[key]['successes']) != n_eval:
        raise ValueError(f'Complete {experiment} before plotting.')

successes = np.array([sum(results[k]['successes']) for k in keys])
rates = 100 * successes / n_eval
times = np.array([[r['time_seconds'] for r in results[k]['episodes']] for k in keys])
mean_times = times.mean(axis=1)

# Wilson 95% confidence intervals for the individual success proportions.
z = 1.96
p = successes / n_eval
denom = 1 + z**2 / n_eval
center = (p + z**2 / (2 * n_eval)) / denom
radius = z * np.sqrt(p * (1 - p) / n_eval + z**2 / (4 * n_eval**2)) / denom
low = 100 * np.maximum(0, center - radius)
high = 100 * np.minimum(1, center + radius)
yerr = np.maximum(0, np.vstack((rates - low, high - rates)))

# %%
# Compact two-panel poster figure. Caption / protocol belong in the poster text.
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.1))
bars = ax1.bar(labels, rates, color=colors, width=.55, yerr=yerr, capsize=4,
               error_kw={'linewidth': 1.1})
ax1.legend(handles=[bars.errorbar], labels=['95% Wilson CI'],
           loc='lower center', fontsize=8)
ax1.set(ylabel='Success rate (%)', ylim=(0, 115), yticks=np.arange(0, 101, 20))
for i, (rate, count) in enumerate(zip(rates, successes)):
    ax1.text(i, high[i] + 3, f'{rate:.0f}% ({count}/{n_eval})', ha='center', fontsize=9)

ax2.bar(labels, mean_times, color=colors, width=.55)
ax2.set(ylabel='Time per episode (s)', ylim=(0, max(mean_times.max()*1.2, .01)))
for i, seconds in enumerate(mean_times):
    ax2.annotate(f'{seconds:.2f} s', (i, seconds), xytext=(0, 4),
                 textcoords='offset points', ha='center', fontsize=9)

for ax in (ax1, ax2):
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=.2)
fig.tight_layout()

# %%
# Save and display.
output_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(output_dir / f'{figure_name}.pdf', bbox_inches='tight')
fig.savefig(output_dir / f'{figure_name}.png', dpi=300, bbox_inches='tight')
plt.show()

print(f'MPPI: lambda={config["temperature"]:g}, std={config["sampling_std"]:g}')
print('Success rates:', dict(zip(labels, rates)))
print('Mean episode times:', dict(zip(labels, mean_times)))
print('Error bars: individual Wilson 95% intervals; runtime includes simulation and planning.')
