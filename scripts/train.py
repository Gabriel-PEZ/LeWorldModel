# %%

import re
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset

from leworldmodel.data.pusht import PushTDataset
from leworldmodel.models.loss import SIGReg
from leworldmodel.models.model import LeWorldModel

# %%

class ReplayBatchSampler:
    """Fixed-length epochs with fresh samples and uniformly sampled replay.

    The Subset is ordered as [fresh sequences, old training sequences].
    Training steps per epoch stay equal to a pass over the fresh data alone.
    """

    def __init__(
        self,
        n_fresh: int,
        n_previous: int,
        batch_size: int,
        replay_fraction: float,
        generator: torch.Generator,
    ):
        if n_fresh < batch_size:
            raise ValueError("Not enough fresh sequences for one batch")
        if not 0.0 <= replay_fraction < 1.0:
            raise ValueError("replay_fraction must be between 0 and 1")
        if replay_fraction > 0.0 and n_previous == 0:
            raise ValueError("Replay requested without previous data")

        self.n_fresh = n_fresh
        self.n_previous = n_previous
        self.batch_size = batch_size
        self.replay_fraction = replay_fraction
        self.generator = generator
        self.n_batches = n_fresh // batch_size

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        n_samples = self.n_batches * self.batch_size
        n_replay = round(n_samples * self.replay_fraction)
        n_current = n_samples - n_replay

        # No repetition among current-session sequences in one epoch.
        current = torch.randperm(
            self.n_fresh, generator=self.generator
        )[:n_current]

        if n_replay:
            # Replay samples from ALL earlier sessions, with replacement.
            previous = self.n_fresh + torch.randint(
                self.n_previous, (n_replay,), generator=self.generator
            )
            sampled = torch.cat((current, previous))
        else:
            sampled = current

        # Mix both sources inside minibatches (also useful for BatchNorm).
        sampled = sampled[torch.randperm(n_samples, generator=self.generator)]
        for batch in sampled.view(self.n_batches, self.batch_size):
            yield batch.tolist()


# %%

project_root = next(
    p for p in [Path.cwd(), *Path.cwd().parents]
    if (p / "pyproject.toml").exists()
)

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(3072)

B = 16
T = 4
K = 5

epochs = 10                 # 10 epochs per session
N_TRAIN = 2000              # 2000 different episodes per session
N_VAL = 200
REPLAY_FRACTION = 0.20      # from evening 2: 80% new / 20% all older train
learning_rate = 5e-5
weight_decay = 1e-3
lamb_reg = 0.09
warmup_epochs = 1

run_name = "pusht_lewm"
RESUME = False

if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_name):
    raise ValueError("Run name must start with a letter or digit and use only letters, digits, _ or -.")
checkpoint_dir = project_root / "checkpoints" / run_name
checkpoint_path = checkpoint_dir / "last.pt"

if RESUME:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("epochs_per_session", epochs) != epochs:
        raise ValueError("Do not change epochs between resumed sessions")
    if checkpoint.get("replay_fraction", REPLAY_FRACTION) != REPLAY_FRACTION:
        raise ValueError("Do not change replay fraction between resumed sessions")
    global_epoch = int(checkpoint["epoch"])
    # One global epoch counter: every 10 epochs, move to 2000 NEW episodes.
    # If interrupted at epoch 7, rerun to finish epochs 8, 9 and 10.
    session = global_epoch // epochs
    start_epoch = global_epoch % epochs
else:
    if checkpoint_dir.exists():
        raise FileExistsError(
            f"{checkpoint_dir} already exists. "
            "Set RESUME=True to continue from last.pt, or choose a new run_name."
        )
    checkpoint = None
    session = 0
    start_epoch = 0
    global_epoch = 0

print("Device:", device)
print(f"Session: {session} | Epochs: {start_epoch + 1}-{epochs}")

# %%
# Fixed split by episode, unchanged across all sessions.

data_path = project_root / "data" / "pusht" / "pusht_expert_train.h5"

with h5py.File(data_path, "r") as f:
    episode_idx = np.asarray(f["episode_idx"][:]).flatten()

unique_episodes = np.unique(episode_idx)
rng = np.random.default_rng(3072)
rng.shuffle(unique_episodes)

train_pool = unique_episodes[:-4000]
val_pool = unique_episodes[-4000:-2000]
test_episodes = unique_episodes[-2000:]
# Each session uses a complete, non-overlapping block of 2000 episodes.
total_epochs = epochs * (len(train_pool) // N_TRAIN)

train_episodes = train_pool[session * N_TRAIN : (session + 1) * N_TRAIN]
previous_episodes = train_pool[:session * N_TRAIN]
val_episodes = val_pool[:N_VAL]

if len(train_episodes) != N_TRAIN:
    raise ValueError("Not enough unused training episodes for another session")

if RESUME:
    assert np.array_equal(checkpoint["val_episodes"], val_episodes)
    assert np.array_equal(checkpoint["test_episodes"], test_episodes)
    if start_epoch > 0:
        assert np.array_equal(checkpoint["train_episodes"], train_episodes)
        if "previous_episodes" in checkpoint:
            assert np.array_equal(checkpoint["previous_episodes"], previous_episodes)

# Important: the action normalization remains fixed to the FIRST 2000
# training episodes, even when we move to a new group of 2000 episodes.
dataset = PushTDataset(
    path=data_path,
    sequence_length=T,
    frame_skip=K,
    max_episodes=None,
    sample_stride=5,
    action_stats_episodes=train_pool[:N_TRAIN],
)

if RESUME:
    assert torch.allclose(dataset.action_mean, checkpoint["action_mean"])
    assert torch.allclose(dataset.action_std, checkpoint["action_std"])

sequence_episodes = episode_idx[dataset.starts]
fresh_indices = np.flatnonzero(np.isin(sequence_episodes, train_episodes))
previous_indices = np.flatnonzero(np.isin(sequence_episodes, previous_episodes))
val_indices = np.flatnonzero(np.isin(sequence_episodes, val_episodes))

train_dataset = Subset(
    dataset, np.concatenate((fresh_indices, previous_indices)).tolist()
)
val_dataset = Subset(dataset, val_indices.tolist())

assert len(np.intersect1d(train_episodes, val_episodes)) == 0
assert len(np.intersect1d(train_episodes, test_episodes)) == 0
assert len(np.intersect1d(val_episodes, test_episodes)) == 0
assert len(np.intersect1d(previous_episodes, train_episodes)) == 0
assert len(np.intersect1d(previous_episodes, val_episodes)) == 0
assert len(np.intersect1d(previous_episodes, test_episodes)) == 0
assert len(fresh_indices) >= B
assert len(val_dataset) > 0

print("Total episodes:", len(unique_episodes))
print("Training episodes for this session:", len(train_episodes))
print("Older training episodes available for replay:", len(previous_episodes))
print("Validation episodes:", len(val_episodes))
print("Reserved test episodes:", len(test_episodes))
print("Training sequences:", len(train_dataset))
print("New training sequences:", len(fresh_indices))
print("Older training sequences:", len(previous_indices))
print("Validation sequences:", len(val_dataset))
print("Planned total epochs:", total_epochs)

# %%

generator = torch.Generator()
if RESUME and start_epoch > 0:
    generator.set_state(checkpoint["dataloader_generator_state"])
else:
    generator.manual_seed(3072 + session)

replay_fraction_this_session = REPLAY_FRACTION if session > 0 else 0.0
batch_sampler = ReplayBatchSampler(
    n_fresh=len(fresh_indices),
    n_previous=len(previous_indices),
    batch_size=B,
    replay_fraction=replay_fraction_this_session,
    generator=generator,
)

dataloader = DataLoader(
    train_dataset,
    batch_sampler=batch_sampler,
    num_workers=0,
    pin_memory=(device == "cuda"),
    generator=generator,
)

val_dataloader = DataLoader(
    val_dataset,
    batch_size=B,
    shuffle=False,
    drop_last=False,
    num_workers=0,
    pin_memory=(device == "cuda"),
)

print("Batches per epoch:", len(dataloader))
print(f"Replay fraction this session: {replay_fraction_this_session:.0%}")
samples_per_epoch = len(dataloader) * B
replayed_per_epoch = round(samples_per_epoch * replay_fraction_this_session)
print(
    "Sequences per epoch:", samples_per_epoch,
    "| New:", samples_per_epoch - replayed_per_epoch,
    "| Replayed:", replayed_per_epoch,
)

# %%

params_encoder = {
    "num_layers": 12,
    "patch_size": 14,
    "image_size": 224,
    "num_heads": 3,
    "embedding_dim": 192,
    "QK_dim": 64,
    "V_dim": 64,
    "hidden_dim_mlp": 768,
    "hidden_dim_proj": 2048,
}

params_predictor = {
    "num_layers": 6,
    "num_heads": 16,
    "embedding_dim": 192,
    "QK_dim": 64,
    "V_dim": 64,
    "hidden_dim_mlp": 2048,
    "p_dropout": 0.1,
    "frame_skip": 5,
    "action_dim": 2,
    "hidden_dim_proj": 2048,
    "N": 3,
}

model = LeWorldModel(
    params_encoder=params_encoder,
    params_predictor=params_predictor,
).to(device)

if RESUME:
    assert checkpoint["params_encoder"] == params_encoder
    assert checkpoint["params_predictor"] == params_predictor
    model.load_state_dict(checkpoint["model"])

# %%

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate,
    weight_decay=weight_decay,
)

def make_scheduler():
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_epochs - warmup_epochs,
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs],
    )


scheduler = make_scheduler()

if RESUME:
    # Restore one GLOBAL schedule across all evenings.
    scheduler.load_state_dict(checkpoint["scheduler"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    # Restore RNG after model initialization (which itself consumes RNG).
    # Older checkpoints are still accepted; those resume non-bit-exactly.
    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng_state"])
    if device == "cuda" and checkpoint.get("cuda_rng_states") is not None:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])

# %%

checkpoint_dir.mkdir(parents=True, exist_ok=RESUME)

history = checkpoint["history"] if RESUME else {
    "train_loss": [],
    "val_loss": [],
    "train_mse": [],
    "val_mse": [],
    "train_sigreg": [],
    "val_sigreg": [],
}

# %%

for epoch in range(start_epoch, epochs):

    model.train()

    total_loss = 0.0
    total_mse = 0.0
    total_sigreg = 0.0

    for batch_idx, (images, actions) in enumerate(dataloader):

        images = images.to(device, non_blocking=True)
        actions = actions.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        Z, Z_pred = model(images, actions)

        loss_mse = F.mse_loss(Z_pred, Z[:, 1:, :])
        loss_sigreg = SIGReg(
            Z, M=1024, a=0.0, b=3.0, J=17, lamb=1.0
        )

        loss = loss_mse + lamb_reg * loss_sigreg
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        total_mse += loss_mse.item()
        total_sigreg += loss_sigreg.item()

        if (batch_idx + 1) % 100 == 0:
            print(
                f"Session {session + 1} | Epoch {epoch + 1}/{epochs} | "
                f"Batch {batch_idx + 1}/{len(dataloader)} | "
                f"Loss {loss.item():.4f}",
                flush=True,
            )

    avg_loss = total_loss / len(dataloader)
    avg_mse = total_mse / len(dataloader)
    avg_sigreg = total_sigreg / len(dataloader)

    # Validation: same episodes every session.
    model.eval()
    val_total_loss = 0.0
    val_total_mse = 0.0
    val_total_sigreg = 0.0

    with torch.no_grad():
        for images, actions in val_dataloader:
            images = images.to(device, non_blocking=True)
            actions = actions.to(device, non_blocking=True)

            Z, Z_pred = model(images, actions)
            loss_mse = F.mse_loss(Z_pred, Z[:, 1:, :])
            loss_sigreg = SIGReg(
                Z, M=1024, a=0.0, b=3.0, J=17, lamb=1.0
            )
            loss = loss_mse + lamb_reg * loss_sigreg

            val_total_loss += loss.item()
            val_total_mse += loss_mse.item()
            val_total_sigreg += loss_sigreg.item()

    avg_val_loss = val_total_loss / len(val_dataloader)
    avg_val_mse = val_total_mse / len(val_dataloader)
    avg_val_sigreg = val_total_sigreg / len(val_dataloader)

    scheduler.step()
    global_epoch += 1

    history["train_loss"].append(avg_loss)
    history["val_loss"].append(avg_val_loss)
    history["train_mse"].append(avg_mse)
    history["val_mse"].append(avg_val_mse)
    history["train_sigreg"].append(avg_sigreg)
    history["val_sigreg"].append(avg_val_sigreg)

    print(
        f"Session {session + 1} | Epoch {epoch + 1}/{epochs} | "
        f"Train loss {avg_loss:.4f} | Val loss {avg_val_loss:.4f} | "
        f"Train MSE {avg_mse:.4f} | Val MSE {avg_val_mse:.4f} | "
        f"LR {optimizer.param_groups[0]['lr']:.2e}",
        flush=True,
    )

    checkpoint = {
        "epoch": global_epoch,
        "session": session,
        "session_epoch": epoch + 1,
        "epochs_per_session": epochs,
        "replay_fraction": REPLAY_FRACTION,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "dataloader_generator_state": generator.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_states": (
            torch.cuda.get_rng_state_all() if device == "cuda" else None
        ),
        "train_loss": avg_loss,
        "val_loss": avg_val_loss,
        "params_encoder": params_encoder,
        "params_predictor": params_predictor,
        "history": history,
        "train_episodes": train_episodes.tolist(),
        "previous_episodes": previous_episodes.tolist(),
        "val_episodes": val_episodes.tolist(),
        "test_episodes": test_episodes.tolist(),
        "action_mean": dataset.action_mean,
        "action_std": dataset.action_std,
    }

    # Save only LAST (the previous best.pt is deliberately not used).
    tmp_path = checkpoint_dir / "last.pt.tmp"
    torch.save(checkpoint, tmp_path)
    tmp_path.replace(checkpoint_path)

# %%
# Recalibrate BatchNorm for evaluation; do not use the calibrated checkpoint
# to resume training. Use only current / previous TRAIN episodes, never val/test.

calib_generator = torch.Generator().manual_seed(3072 + session)
calib_sampler = ReplayBatchSampler(
    n_fresh=len(fresh_indices),
    n_previous=len(previous_indices),
    batch_size=B,
    replay_fraction=replay_fraction_this_session,
    generator=calib_generator,
)
calib_loader = DataLoader(
    train_dataset,
    batch_sampler=calib_sampler,
    num_workers=0,
    pin_memory=(device == "cuda"),
    generator=calib_generator,
)

model.eval()  # keeps dropout disabled
bn_layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm1d)]
old_momenta = [m.momentum for m in bn_layers]

for bn in bn_layers:
    bn.reset_running_stats()
    bn.momentum = None
    bn.train()

with torch.no_grad():
    for batch_idx, (images, actions) in enumerate(calib_loader):
        if batch_idx >= 128:
            break
        model(
            images.to(device, non_blocking=True),
            actions.to(device, non_blocking=True),
        )

for bn, momentum in zip(bn_layers, old_momenta):
    bn.momentum = momentum
    bn.eval()

calibrated_checkpoint = {
    **checkpoint,
    "model": model.state_dict(),
    "bn_calibrated": True,
    "bn_source_epoch": global_epoch,
}
calibrated_path = checkpoint_dir / "last_bn_calibrated.pt"
calibrated_tmp_path = checkpoint_dir / "last_bn_calibrated.pt.tmp"
torch.save(calibrated_checkpoint, calibrated_tmp_path)
calibrated_tmp_path.replace(calibrated_path)

# Keep one permanent, evaluation-ready snapshot per completed evening.
# last.pt remains the only checkpoint used for the normal training resume.
evening_path = checkpoint_dir / f"epoch_{global_epoch:03d}_bn_calibrated.pt"
if evening_path.exists():
    raise FileExistsError(f"Evening checkpoint already exists: {evening_path}")
evening_tmp_path = checkpoint_dir / f"epoch_{global_epoch:03d}_bn_calibrated.pt.tmp"
torch.save(calibrated_checkpoint, evening_tmp_path)
evening_tmp_path.replace(evening_path)

print("Raw checkpoint:", checkpoint_path)
print("Calibrated checkpoint:", calibrated_path)
print("Archived evening checkpoint:", evening_path)

# %%
