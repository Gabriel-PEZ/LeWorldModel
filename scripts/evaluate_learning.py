# %%

import argparse
import csv
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")  # save PNGs, including on headless WSL
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset

from leworldmodel.data.pusht import PushTDataset
from leworldmodel.models.model import LeWorldModel

# %%

project_root = next(
    p for p in [Path.cwd(), *Path.cwd().parents]
    if (p / "pyproject.toml").exists()
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run", default="run_02", choices=("run_01", "run_02"))
parser.add_argument(
    "--checkpoint", default="auto",
    help="Checkpoint filename, e.g. last.pt, best.pt, epoch_010_bn_calibrated.pt; "
         "auto prefers a calibrated checkpoint at the latest epoch.",
)
parser.add_argument("--max-episodes", type=int, default=200)
parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--pca-episodes", type=int, default=12)
parser.add_argument(
    "--calib-batches", type=int, default=128,
    help="Training-only BatchNorm calibration batches for raw run_01 checkpoints.",
)
args, _ = parser.parse_known_args()
if (args.max_episodes < 2 or args.batch_size < 2 or
        args.calib_batches < 1 or args.pca_episodes < 1):
    parser.error("max-episodes/batch-size >=2; calib-batches/pca-episodes >=1")

device = "cuda" if torch.cuda.is_available() else "cpu"
B = args.batch_size
T = 4
K = 5
MAX_VAL_EPISODES = args.max_episodes  # one fixed window per held-out episode
sample_tag = "" if MAX_VAL_EPISODES == 200 else f"_n{MAX_VAL_EPISODES:03d}"

checkpoint_dir = project_root / "checkpoints" / args.run
results_dir = project_root / "results" / args.run
metrics_path = results_dir / f"learning_metrics{sample_tag}.csv"

if args.checkpoint == "auto":
    raw_path = checkpoint_dir / "last.pt"
    calibrated_path = checkpoint_dir / "last_bn_calibrated.pt"
    if calibrated_path.exists():
        if raw_path.exists():
            # Do not accidentally evaluate a stale nightly calibration.
            raw_metadata = torch.load(raw_path, map_location="cpu", weights_only=False)
            calib_metadata = torch.load(calibrated_path, map_location="cpu", weights_only=False)
            same_epoch = int(raw_metadata["epoch"]) == int(calib_metadata["epoch"])
            del raw_metadata, calib_metadata
            checkpoint_path = calibrated_path if same_epoch else raw_path
        else:
            checkpoint_path = calibrated_path
    else:
        checkpoint_path = raw_path if raw_path.exists() else checkpoint_dir / "best.pt"
else:
    checkpoint_path = checkpoint_dir / args.checkpoint

if not checkpoint_path.is_file():
    raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

# Only load checkpoints produced locally / by a trusted source.
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
epoch = int(checkpoint["epoch"])
print(f"Evaluating {args.run}, epoch {epoch}, checkpoint={checkpoint_path.name}, device={device}")

# %%
# Same held-out episodes AND same normalization every morning.

data_path = project_root / "data" / "pusht" / "pusht_expert_train.h5"
with h5py.File(data_path, "r") as f:
    episode_idx = np.asarray(f["episode_idx"][:]).flatten()

unique_episodes = np.unique(episode_idx)
rng = np.random.default_rng(3072)
rng.shuffle(unique_episodes)

train_pool = unique_episodes[:-4000]
val_pool = unique_episodes[-4000:-2000]
test_episodes = unique_episodes[-2000:]
val_episodes = np.asarray(checkpoint["val_episodes"])

assert np.array_equal(val_episodes, val_pool[:len(val_episodes)])
assert len(np.intersect1d(val_episodes, train_pool)) == 0
assert len(np.intersect1d(val_episodes, test_episodes)) == 0

dataset = PushTDataset(
    path=data_path,
    sequence_length=T,
    frame_skip=K,
    max_episodes=None,
    sample_stride=5,
    # Training always uses the FIRST 2000 episodes for action normalization.
    action_stats_episodes=train_pool[:2000],
)

if not torch.allclose(dataset.action_mean, checkpoint["action_mean"]):
    raise ValueError("Action mean differs from training: check dataset and split")
if not torch.allclose(dataset.action_std, checkpoint["action_std"]):
    raise ValueError("Action std differs from training: check dataset and split")

sequence_episodes = episode_idx[dataset.starts]
eval_indices = []

# Select the middle valid window of each episode, deterministically.
for episode in val_episodes[:MAX_VAL_EPISODES]:
    indices = np.flatnonzero(sequence_episodes == episode)
    if len(indices):
        eval_indices.append(int(indices[len(indices) // 2]))

if not eval_indices:
    raise ValueError("No valid validation windows found")

loader = DataLoader(
    Subset(dataset, eval_indices),
    batch_size=B,
    shuffle=False,
    num_workers=0,
    pin_memory=(device == "cuda"),
)

print("Held-out episodes evaluated:", len(eval_indices))

# %%

model = LeWorldModel(
    params_encoder=checkpoint["params_encoder"],
    params_predictor=checkpoint["params_predictor"],
).to(device)
model.load_state_dict(checkpoint["model"])
model.eval()  # no dropout, no BN updates, no optimizer

if not checkpoint.get("bn_calibrated", False):
    # Legacy run_01 (or an interrupted run_02): learn evaluation-only
    # BatchNorm running statistics from TRAIN windows, never validation/test.
    # No weights or saved checkpoints are changed by this operation.
    train_ids = np.unique(np.concatenate((
        np.asarray(checkpoint.get("previous_episodes", []), dtype=int),
        np.asarray(checkpoint["train_episodes"], dtype=int),
    )))
    if not np.isin(train_ids, train_pool).all():
        raise ValueError("Checkpoint training episodes are not in the training split")

    calib_rng = np.random.default_rng(3072 + epoch)
    calib_rng.shuffle(train_ids)
    calib_indices = []
    for train_id in train_ids:
        available = np.flatnonzero(sequence_episodes == train_id)
        if len(available):
            calib_indices.append(int(available[len(available) // 2]))
        if len(calib_indices) >= args.calib_batches * B:
            break

    if len(calib_indices) < B:
        raise ValueError("Not enough training windows to calibrate BatchNorm")

    calib_loader = DataLoader(
        Subset(dataset, calib_indices), batch_size=B, shuffle=False,
        num_workers=0, pin_memory=(device == "cuda"), drop_last=True,
    )
    bn_layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm1d)]
    old_momenta = [m.momentum for m in bn_layers]
    if bn_layers:
        print(f"Calibrating {len(bn_layers)} BatchNorm layers on "
              f"{len(calib_loader) * B} TRAIN windows (in memory only)")

    model.eval()  # Dropout must stay disabled.
    for bn in bn_layers:
        bn.reset_running_stats()
        bn.momentum = None
        bn.train()
    with torch.no_grad():
        for images, actions in calib_loader:
            model(images.to(device, non_blocking=True),
                  actions.to(device, non_blocking=True))
    for bn, momentum in zip(bn_layers, old_momenta):
        bn.momentum = momentum
        bn.eval()
    model.eval()
else:
    print("Checkpoint already has calibrated BatchNorm statistics")


@torch.no_grad()
def rollout_from_first_state(z0, actions):
    """Open-loop predictions z1, z2, z3 from z0 and three action blocks."""
    n_context = model.predictor.E_pos.shape[1]
    z_history = z0                 # (B, 1, 192)
    a_history = actions[:, :0, :]  # (B, 0, 10)
    predictions = []

    for t in range(actions.shape[1]):
        a_input = torch.cat((a_history, actions[:, t:t + 1, :]), dim=1)
        z_next = model.predictor(z_history, a_input)[:, -1:, :]
        predictions.append(z_next)

        z_history = torch.cat((z_history, z_next), dim=1)[:, -n_context:, :]
        a_history = a_input[:, -(z_history.shape[1] - 1):, :]

    return torch.cat(predictions, dim=1)


# %%
# Compute MSE at each horizon (1, 2, 3), all on the SAME held-out windows.

sum_real = torch.zeros(T - 1, dtype=torch.float64)
sum_shuffled = torch.zeros(T - 1, dtype=torch.float64)
sum_persistence = torch.zeros(T - 1, dtype=torch.float64)
num_coordinates = 0
latents = []
temporal_cosine_total = 0.0
temporal_pairs = 0
shown_targets = []
shown_predictions = []
shown_starts = []
remaining_to_show = args.pca_episodes

with torch.inference_mode():
    for images, actions in loader:
        images = images.to(device, non_blocking=True)
        actions = actions.to(device, non_blocking=True)

        b, t, c, h, w = images.shape
        z = model.encoder(images.reshape(b * t, c, h, w)).reshape(b, t, -1)
        target = z[:, 1:, :]

        pred = rollout_from_first_state(z[:, :1, :], actions)

        # Baseline 1: assume that the state never moves.
        no_change = z[:, :1, :].expand_as(target)

        # Baseline 2: use actions from OTHER trajectories in the same batch.
        # If the model really uses actions, this should usually be worse.
        wrong_actions = actions.roll(shifts=max(1, b // 2), dims=0)
        pred_wrong = rollout_from_first_state(z[:, :1, :], wrong_actions)

        sum_real += (pred - target).square().sum(dim=(0, 2)).cpu().double()
        sum_shuffled += (pred_wrong - target).square().sum(dim=(0, 2)).cpu().double()
        sum_persistence += (no_change - target).square().sum(dim=(0, 2)).cpu().double()
        num_coordinates += b * z.shape[-1]
        latents.append(z.flatten(0, 1).cpu())

        # Straight trajectories in latent space have aligned consecutive
        # displacements; this is descriptive, not a target to maximize alone.
        velocities = z[:, 1:, :] - z[:, :-1, :]
        temporal_cosine_total += F.cosine_similarity(
            velocities[:, :-1, :], velocities[:, 1:, :], dim=-1,
            eps=1e-8,
        ).sum().item()
        temporal_pairs += b * (T - 2)

        if remaining_to_show > 0:
            n = min(b, remaining_to_show)
            shown_starts.append(z[:n, 0].cpu())
            shown_targets.append(z[:n, -1].cpu())
            shown_predictions.append(pred[:n, -1].cpu())
            remaining_to_show -= n

mse_real = (sum_real / num_coordinates).numpy()
mse_shuffled = (sum_shuffled / num_coordinates).numpy()
mse_persistence = (sum_persistence / num_coordinates).numpy()

# Latent diversity: spread in each dimension and effective covariance rank.
z_all = torch.cat(latents, dim=0).float()
mean_std = z_all.std(dim=0, unbiased=False).mean().item()
centered = z_all - z_all.mean(dim=0, keepdim=True)
_, singular_values, vh = torch.linalg.svd(centered, full_matrices=False)
eigenvalues = singular_values.square()
if eigenvalues.sum().item() > 1e-12:
    probabilities = eigenvalues / eigenvalues.sum()
    probabilities = probabilities[probabilities > 1e-12]
    effective_rank = torch.exp(-(probabilities * probabilities.log()).sum()).item()
else:
    effective_rank = 0.0
temporal_cosine = temporal_cosine_total / max(temporal_pairs, 1)

print("\nOpen-loop latent MSE by prediction horizon:")
for i in range(T - 1):
    print(
        f"  h={i+1}: model={mse_real[i]:.5f}, "
        f"persistence={mse_persistence[i]:.5f}, "
        f"wrong actions={mse_shuffled[i]:.5f}"
    )
print(f"Mean latent std: {mean_std:.4f} | Effective rank: {effective_rank:.1f}/192")
print(f"Mean cosine between successive latent displacements: {temporal_cosine:.4f}")

# %%
# Track one evaluation point per epoch, with repeat evaluations replacing it.

fields = [
    "epoch", "mse_h1", "mse_h2", "mse_h3",
    "wrong_h1", "wrong_h2", "wrong_h3",
    "persistence_h1", "persistence_h2", "persistence_h3",
    "mean_latent_std", "effective_rank", "temporal_cosine",
]

new_row = {
    "epoch": epoch,
    **{f"mse_h{i+1}": float(v) for i, v in enumerate(mse_real)},
    **{f"wrong_h{i+1}": float(v) for i, v in enumerate(mse_shuffled)},
    **{f"persistence_h{i+1}": float(v) for i, v in enumerate(mse_persistence)},
    "mean_latent_std": mean_std,
    "effective_rank": effective_rank,
    "temporal_cosine": temporal_cosine,
}

rows = {}
if metrics_path.exists():
    with metrics_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        old_fields = [field for field in fields if field != "temporal_cosine"]
        if reader.fieldnames not in (fields, old_fields):
            raise ValueError(f"Unexpected CSV columns in {metrics_path}")
        for row in reader:
            rows[int(row["epoch"])] = {name: row.get(name, "") for name in fields}

rows[epoch] = new_row  # re-running the same checkpoint does not duplicate it
ordered_rows = [rows[e] for e in sorted(rows)]

metrics_path.parent.mkdir(parents=True, exist_ok=True)
with metrics_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(ordered_rows)

print("History:", metrics_path)

# %%
# Four simple graphs; progressively richer after every evaluated checkpoint.

past_epochs = [int(r["epoch"]) for r in ordered_rows]
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

# 1. All epochs: training vs validation losses.
ax = axes[0, 0]
history = checkpoint["history"]
xs = np.arange(1, len(history["val_mse"]) + 1)
ax.plot(xs, history["train_mse"], label="Training MSE")
ax.plot(xs, history["val_mse"], label="Validation MSE")
ax.set(title="Training progress", xlabel="Epoch", ylabel="One-step MSE")
ax.legend()

# 2. Current checkpoint: does prediction error grow with horizon?
ax = axes[0, 1]
horizons = np.arange(1, T)
ax.plot(horizons, mse_real, "o-", label="Our model")
ax.plot(horizons, mse_shuffled, "o--", label="Wrong actions")
ax.plot(horizons, mse_persistence, "o:", label="No movement")
ax.set(title=f"Open-loop prediction, epoch {epoch}", xlabel="Steps ahead", ylabel="MSE")
ax.set_xticks(horizons)
ax.legend()

# 3. Every morning: relative error is comparable even if latent scale changes.
ax = axes[1, 0]
baseline = np.array([float(r["persistence_h3"]) for r in ordered_rows])
baseline = np.maximum(baseline, 1e-12)
ax.plot(
    past_epochs,
    [float(r["mse_h3"]) for r in ordered_rows] / baseline,
    "o-", label="Our model",
)
ax.plot(
    past_epochs,
    [float(r["wrong_h3"]) for r in ordered_rows] / baseline,
    "o-", label="Wrong actions",
)
ax.axhline(1, color="gray", linestyle=":", label="No movement")
ax.set(
    title="Prediction quality over evenings",
    xlabel="Total epochs", ylabel="3-step MSE / persistence MSE",
)
ax.legend()

# 4. Every morning: are the latent representations collapsing?
ax = axes[1, 1]
ax.plot(
    past_epochs, [float(r["effective_rank"]) for r in ordered_rows],
    "o-", color="tab:purple", label="Effective rank",
)
ax.set(title="Latent representation diversity", xlabel="Total epochs", ylabel="Effective rank")
ax2 = ax.twinx()
ax2.plot(
    past_epochs, [float(r["mean_latent_std"]) for r in ordered_rows],
    "s--", color="tab:green", label="Mean dimension std",
)
ax2.set_ylabel("Mean dimension std")
lines = ax.get_lines() + ax2.get_lines()
ax.legend(lines, [line.get_label() for line in lines], loc="best")

for ax in axes.flat:
    ax.grid(alpha=0.2)
fig.tight_layout()
diagnostics_path = results_dir / f"learning_diagnostics{sample_tag}.png"
fig.savefig(diagnostics_path, dpi=170, bbox_inches="tight")
plt.close(fig)
print("Training/representation curves:", diagnostics_path)

# %%
# 2D PCA is a qualitative snapshot. We refit it at each checkpoint: its
# orientation can flip or rotate between epochs, so DO NOT interpret absolute
# PCA coordinates as comparable across different epochs.

principal_axes = vh[:2].T  # (latent_dim, 2)
pca_all = (centered @ principal_axes).numpy().reshape(-1, T, 2)

def project_pca(tensor):
    return ((tensor.float() - z_all.mean(dim=0)) @ principal_axes).numpy()


starts_2d = project_pca(torch.cat(shown_starts, dim=0))
targets_2d = project_pca(torch.cat(shown_targets, dim=0))
predictions_2d = project_pca(torch.cat(shown_predictions, dim=0))
explained = eigenvalues[:2].sum() / eigenvalues.sum().clamp_min(1e-12)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for t in range(T):
    axes[0].scatter(
        pca_all[:, t, 0], pca_all[:, t, 1],
        s=10, alpha=0.35, label=f"Observed z{t}",
    )
for trajectory in pca_all[:args.pca_episodes]:
    axes[0].plot(trajectory[:, 0], trajectory[:, 1],
                 color="gray", lw=0.9, alpha=0.4)
axes[0].set_title(f"Latent PCA (first 2 PCs: {100 * explained.item():.1f}% variance)")
axes[0].legend(markerscale=1.6)

for start, target, pred in zip(starts_2d, targets_2d, predictions_2d):
    axes[1].plot([start[0], target[0]], [start[1], target[1]],
                 color="tab:blue", lw=1.1, alpha=0.45)
    axes[1].plot([start[0], pred[0]], [start[1], pred[1]],
                 color="tab:orange", lw=1.1, ls="--", alpha=0.45)
axes[1].scatter(starts_2d[:, 0], starts_2d[:, 1],
                s=22, color="black", label="Start z0")
axes[1].scatter(targets_2d[:, 0], targets_2d[:, 1],
                s=30, color="tab:blue", label="True z3")
axes[1].scatter(predictions_2d[:, 0], predictions_2d[:, 1],
                s=30, marker="x", color="tab:orange", label="Predicted z3")
axes[1].set_title(f"3-step predictions ({len(starts_2d)} validation episodes)")
axes[1].legend()

for ax in axes:
    ax.set(xlabel="Principal component 1", ylabel="Principal component 2")
    ax.grid(alpha=0.2)
    ax.set_aspect("equal", adjustable="datalim")
fig.suptitle(f"{args.run} — epoch {epoch} | PCA orientation is snapshot-specific")
fig.tight_layout()
pca_path = results_dir / f"latent_pca_epoch_{epoch:03d}{sample_tag}.png"
fig.savefig(pca_path, dpi=170, bbox_inches="tight")
plt.close(fig)
print("PCA snapshot:", pca_path)

# %%
