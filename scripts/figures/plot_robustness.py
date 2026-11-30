# %%
"""Plot the saved PushT robustness experiment."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# %%
repo_root = next(
    p for p in (Path.cwd(), *Path.cwd().parents)
    if (p / "pyproject.toml").is_file()
)

results_dir = repo_root / "results" / "experiments" / "05_robustness"
output_dir = repo_root / "results" / "figures"
output_dir.mkdir(parents=True, exist_ok=True)

with (results_dir / "results.json").open(encoding="utf-8") as f:
    results = json.load(f)

sigmas = results["config"]["sigmas"]

# %%
# Poster figure — robustness without history.

strategies = ["reference", "shrinking"]

names = {
    "reference": "Baseline MPC",
    "shrinking": "Our MPC",
}

plt.style.use("default")

fig, ax = plt.subplots(figsize=(6, 4))

for s in strategies:
    y = [
        results[f"{s}_sigma_{sigma:g}"]["success_rate"]
        for sigma in sigmas
    ]

    ax.plot(
        sigmas,
        y,
        "o-",
        linewidth=2,
        markersize=5,
        label=names[s],
    )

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
fig.savefig(output_dir / "robustness_poster.pdf", bbox_inches="tight")
fig.savefig(output_dir / "robustness_poster.png", dpi=300, bbox_inches="tight")

plt.show()

# %%