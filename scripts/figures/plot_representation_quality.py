# %%
"""
Render poster figures from experiment 07; no model inference required.
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

# %%
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--metrics", type=Path, default=None)
parser.add_argument("--output-dir", type=Path, default=None)
args, _ = parser.parse_known_args()

if args.metrics is None:
    root = next(
        (p for p in (Path.cwd(), *Path.cwd().parents)
         if (p / "pyproject.toml").is_file()),
        None,
    )
    if root is None:
        raise FileNotFoundError("Run from the repository or pass --metrics PATH.")

    metrics_path = (
        root / "results" / "experiments"
        / "07_physical_linear_probing" / "metrics.csv"
    )
else:
    metrics_path = args.metrics

output_dir = args.output_dir or metrics_path.parent.parent.parent / "figures"
output_dir.mkdir(parents=True, exist_ok=True)

with metrics_path.open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

ours = sorted(
    (r for r in rows if r["epoch"].strip()),
    key=lambda r: int(r["epoch"]),
)

refs = [
    r for r in rows
    if not r["epoch"].strip() and r["model"] == "Official LeWM"
]

if not ours or len(refs) != 1 or len(ours) + len(refs) != len(rows):
    raise ValueError(
        "Expected training checkpoints and exactly one Official LeWM row."
    )

ref = refs[0]
epochs = np.array([int(r["epoch"]) for r in ours])

if len(np.unique(epochs)) != len(epochs):
    raise ValueError("Duplicate epochs in metrics.csv.")

for key in ("n_fit", "n_test"):
    if len({int(r[key]) for r in rows}) != 1:
        raise ValueError(f"Inconsistent {key} across models.")

# %%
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

properties = [
    ("agent_r2", "Agent position"),
    ("block_r2", "Block position"),
    ("angle_sincos_r2", "Block orientation"),
]

SHOW_INTERVALS = False


def values(key):
    v = np.array([float(r[key]) for r in ours])
    baseline = float(ref[key])

    if not np.isfinite(v).all() or not np.isfinite(baseline):
        raise ValueError(f"Non-finite metric: {key}")

    return v, baseline


def plot_rank(ax):
    v, baseline = values("effective_rank")

    if np.any((v < 0) | (v > 192 + 1e-8)) or not 0 <= baseline <= 192 + 1e-8:
        raise ValueError("Invalid effective covariance rank.")

    ax.plot(
        epochs, v, "o-",
        linewidth=2,
        markersize=6,
        label="Our model",
    )

    ax.axhline(
        baseline,
        color="gray",
        linestyle="--",
        linewidth=1.8,
        label="Official LeWM",
    )

    ax.set_title("Effective rank")
    ax.set_xlabel("Cumulative epochs")
    ax.set_ylabel("Effective rank")
    ax.set_xticks(epochs)
    ax.set_ylim(0, max(baseline, v.max()) * 1.08)
    ax.set_axisbelow(True)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="center right", frameon=True)


def plot_probing(ax):
    min_score = 0.0

    for key, label in properties:
        v, baseline = values(key)
        lo, ref_lo = values(key + "_lo")
        hi, ref_hi = values(key + "_hi")

        if np.any(lo > hi) or ref_lo > ref_hi:
            raise ValueError(f"Invalid confidence interval: {key}")

        line, = ax.plot(
            epochs, v, "o-",
            linewidth=2,
            markersize=6,
            label=label,
        )

        color = line.get_color()

        ax.axhline(
            baseline,
            color=color,
            linestyle="--",
            linewidth=1.5,
        )

        if SHOW_INTERVALS:
            ax.vlines(epochs, lo, hi, color=color, alpha=0.8)
            ax.axhspan(ref_lo, ref_hi, color=color, alpha=0.10)

        min_score = min(min_score, lo.min(), ref_lo, v.min(), baseline)

    ax.set_title("Physical linear probing")
    ax.set_xlabel("Cumulative epochs")
    ax.set_ylabel(r"$R^2$")
    ax.set_xticks(epochs)
    ax.set_ylim(min_score - 0.025, 1.04)
    ax.set_axisbelow(True)
    ax.grid(True, alpha=0.25)

    handles, labels = ax.get_legend_handles_labels()

    handles.append(
        Line2D([0], [0], color="gray", linestyle="--")
    )
    labels.append("Official LeWM")

    ax.legend(handles, labels, loc="lower right", frameon=True)


# %%
# Balanced combined poster figure.

fig, axes = plt.subplots(
    1, 2,
    figsize=(10, 3.2),
    gridspec_kw={"width_ratios": [1, 1]},
)

plot_rank(axes[0])
plot_probing(axes[1])

fig.tight_layout()

# %%
fig.savefig(
    output_dir / "representation_quality_poster.pdf",
    bbox_inches="tight",
)

fig.savefig(
    output_dir / "representation_quality_poster.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)

print(
    f"Saved poster figure in {output_dir.resolve()}"
    f" | epochs: {epochs.tolist()}"
)

# %%