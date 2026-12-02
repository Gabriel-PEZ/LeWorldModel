# %%
"""Plot the saved PushT robustness experiment."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

repo_root = next(
    p for p in (Path.cwd(), *Path.cwd().parents)
    if (p / "pyproject.toml").is_file()
)
results_dir = repo_root / "results" / "experiments" / "05_replanning_robustness"
output_dir = repo_root / "results" / "figures"

# %%
# Load experimental results.
with (results_dir / "results.json").open(encoding="utf-8") as f:
    results = json.load(f)

# %%
# Poster figure — robustness without history.
sigmas = results["config"]["sigmas"]
strategies = [("reference", "Baseline MPC"), ("shrinking", "Our MPC")]
success_rates = [
    [results[f"{strategy}_sigma_{sigma:g}"]["success_rate"] for sigma in sigmas]
    for strategy, _ in strategies
]

# %%
# Plot.
plt.style.use("default")
fig, ax = plt.subplots(figsize=(6, 4))
for (_, label), rates in zip(strategies, success_rates):
    ax.plot(sigmas, rates, "o-", linewidth=2, markersize=5, label=label)

ax.set(
    xlabel=r"Action noise standard deviation $\sigma$",
    ylabel="Success rate (%)",
    ylim=(0, 105),
    xticks=sigmas,
    yticks=np.arange(0, 101, 20),
)
ax.set_axisbelow(True)
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()

# %%
# Save and display.
output_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(output_dir / "robustness_poster.pdf", bbox_inches="tight")
fig.savefig(output_dir / "robustness_poster.png", dpi=300, bbox_inches="tight")
plt.show()
