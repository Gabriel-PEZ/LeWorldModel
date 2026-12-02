# %%
"""Render poster figures from experiment 07; no model inference required."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--metrics", type=Path)
parser.add_argument("--output-dir", type=Path)
args, _ = parser.parse_known_args()

metrics_path = args.metrics
if metrics_path is None:
    root = next(
        (p for p in (Path.cwd(), *Path.cwd().parents) if (p / "pyproject.toml").is_file()),
        None,
    )
    if root is None:
        raise FileNotFoundError("Run from the repository or pass --metrics PATH.")
    metrics_path = root / "results" / "experiments" / "07_physical_linear_probing" / "metrics.csv"

output_dir = args.output_dir or metrics_path.parent.parent.parent / "figures"
SHOW_INTERVALS = False
properties = [
    ("agent_r2", "Agent position"),
    ("block_r2", "Block position"),
    ("angle_sincos_r2", "Block orientation"),
]

# %%
# Load experimental results.
with metrics_path.open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

# %%
# Compute and validate metrics for both panels.
ours = sorted((r for r in rows if r["epoch"].strip()), key=lambda r: int(r["epoch"]))
refs = [r for r in rows if not r["epoch"].strip() and r["model"] == "Official LeWM"]
if not ours or len(refs) != 1 or len(ours) + len(refs) != len(rows):
    raise ValueError("Expected training checkpoints and exactly one Official LeWM row.")

ref = refs[0]
epochs = np.array([int(r["epoch"]) for r in ours])
if len(np.unique(epochs)) != len(epochs):
    raise ValueError("Duplicate epochs in metrics.csv.")
for key in ("n_fit", "n_test"):
    if len({int(r[key]) for r in rows}) != 1:
        raise ValueError(f"Inconsistent {key} across models.")


def values(key):
    v = np.array([float(r[key]) for r in ours])
    baseline = float(ref[key])
    if not np.isfinite(v).all() or not np.isfinite(baseline):
        raise ValueError(f"Non-finite metric: {key}")
    return v, baseline


rank, ref_rank = values("effective_rank")
if np.any((rank < 0) | (rank > 192 + 1e-8)) or not 0 <= ref_rank <= 192 + 1e-8:
    raise ValueError("Invalid effective covariance rank.")

probes = []
min_score = 0.0
for key, label in properties:
    scores = values(key)
    lower = values(key + "_lo")
    upper = values(key + "_hi")
    v, baseline = scores
    lo, ref_lo = lower
    hi, ref_hi = upper
    if np.any(lo > hi) or ref_lo > ref_hi:
        raise ValueError(f"Invalid confidence interval: {key}")

    # Keep the same axis range when intervals are hidden.
    min_score = min(min_score, lo.min(), ref_lo, v.min(), baseline)
    probes.append((label, scores, lower, upper))

# %%
# Balanced combined poster figure.
plt.style.use("default")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "medium",
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
})
fig, (ax_rank, ax_probe) = plt.subplots(1, 2, figsize=(10, 3.2))

# Effective rank.
ax_rank.plot(epochs, rank, "o-", linewidth=2, markersize=6, label="Our model")
ax_rank.axhline(ref_rank, color="gray", linestyle="--", linewidth=1.8, label="Official LeWM")
ax_rank.set(
    title="Effective rank",
    xlabel="Cumulative epochs",
    ylabel="Effective rank",
    xticks=epochs,
    ylim=(0, max(ref_rank, rank.max()) * 1.08),
)
ax_rank.set_axisbelow(True)
ax_rank.grid(True, alpha=0.25)
ax_rank.legend(loc="center right", frameon=True)

# Physical linear probing.
for label, (v, baseline), (lo, ref_lo), (hi, ref_hi) in probes:
    line, = ax_probe.plot(epochs, v, "o-", linewidth=2, markersize=6, label=label)
    color = line.get_color()
    ax_probe.axhline(baseline, color=color, linestyle="--", linewidth=1.5)
    if SHOW_INTERVALS:
        ax_probe.vlines(epochs, lo, hi, color=color, alpha=0.8)
        ax_probe.axhspan(ref_lo, ref_hi, color=color, alpha=0.10)

ax_probe.set(
    title="Physical linear probing",
    xlabel="Cumulative epochs",
    ylabel=r"$R^2$",
    xticks=epochs,
    ylim=(min_score - 0.025, 1.04),
)
ax_probe.set_axisbelow(True)
ax_probe.grid(True, alpha=0.25)
handles, labels = ax_probe.get_legend_handles_labels()
handles.append(Line2D([0], [0], color="gray", linestyle="--"))
labels.append("Official LeWM")
ax_probe.legend(handles, labels, loc="lower right", frameon=True)
fig.tight_layout()

# %%
# Save figures.
output_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(output_dir / "representation_quality_poster.pdf", bbox_inches="tight")
fig.savefig(output_dir / "representation_quality_poster.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Saved poster figure in {output_dir.resolve()} | epochs: {epochs.tolist()}")
