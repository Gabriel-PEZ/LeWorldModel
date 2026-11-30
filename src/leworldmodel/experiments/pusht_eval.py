# %%

import csv
import json
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import stable_worldmodel as swm
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from sklearn.preprocessing import StandardScaler

from leworldmodel.planning.cem import cem
from leworldmodel.planning.mppi import mppi


# %%
@dataclass
class EvalPairs:
    """Fixed episode / start-step pairs; goals are goal_offset steps later."""

    selected_rows: np.ndarray
    episodes: np.ndarray
    start_steps: np.ndarray
    goal_offset: int
    seed: int

    def __len__(self):
        return len(self.selected_rows)


# %%
def load_or_create_pairs(
    dataset_path: str | Path,
    pairs_path: str | Path,
    *,
    seed: int = 42,
    n_eval: int = 50,
    goal_offset: int = 25,
) -> EvalPairs:
    """Save once, then reuse the exact same start/goal pairs.

    First creation intentionally preserves the reference script's sampling:
    rng.choice(len(valid_rows) - 1, size=n_eval, replace=False).
    For another goal_offset, use a DIFFERENT pairs_path.
    """
    dataset_path = Path(dataset_path)
    pairs_path = Path(pairs_path)

    if n_eval < 1 or goal_offset < 1:
        raise ValueError("n_eval and goal_offset must be positive")

    with h5py.File(dataset_path, "r") as f:
        episode_idx = np.asarray(f["episode_idx"][:]).ravel()
        step_idx = np.asarray(f["step_idx"][:]).ravel()

    valid = (
        (episode_idx[:-goal_offset] == episode_idx[goal_offset:])
        & (step_idx[goal_offset:] - step_idx[:-goal_offset] == goal_offset)
    )
    valid_rows = np.flatnonzero(valid)

    if pairs_path.is_file():
        saved = json.loads(pairs_path.read_text(encoding="utf-8"))
        if (
            saved["dataset"] != dataset_path.name
            or saved["n_eval"] != n_eval
            or saved["goal_offset"] != goal_offset
            or saved["seed"] != seed
        ):
            raise ValueError("Saved pairs do not match the requested configuration")

        selected_rows = np.asarray(saved["selected_rows"], dtype=np.int64)
        if (
            len(selected_rows) != n_eval
            or len(np.unique(selected_rows)) != n_eval
            or not np.isin(selected_rows, valid_rows).all()
        ):
            raise ValueError("Saved start/goal pairs are invalid for this dataset")
        if not np.array_equal(
            episode_idx[selected_rows], np.asarray(saved["episodes"])
        ):
            raise ValueError("Saved episode IDs differ from the dataset")
        if not np.array_equal(
            step_idx[selected_rows], np.asarray(saved["start_steps"])
        ):
            raise ValueError("Saved start steps differ from the dataset")

        print("Evaluation pairs loaded from:", pairs_path)
    else:
        # Exact sampling convention from the existing reference experiment.
        if n_eval > len(valid_rows) - 1:
            raise ValueError("Not enough valid start/goal pairs")

        rng = np.random.default_rng(seed)
        selected_positions = rng.choice(
            len(valid_rows) - 1,
            size=n_eval,
            replace=False,
        )
        selected_rows = np.sort(valid_rows[selected_positions])

        saved = {
            "dataset": dataset_path.name,
            "seed": seed,
            "n_eval": n_eval,
            "goal_offset": goal_offset,
            "selected_rows": selected_rows.tolist(),
            "episodes": episode_idx[selected_rows].astype(int).tolist(),
            "start_steps": step_idx[selected_rows].astype(int).tolist(),
        }
        pairs_path.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation prevents overwriting another benchmark by accident.
        with pairs_path.open("x", encoding="utf-8") as f:
            json.dump(saved, f, indent=2)

        print("Evaluation pairs saved to:", pairs_path)

    print(f"Evaluation pairs: {len(selected_rows)} | Valid pairs: {len(valid_rows)}")
    return EvalPairs(
        selected_rows=selected_rows,
        episodes=episode_idx[selected_rows].astype(int),
        start_steps=step_idx[selected_rows].astype(int),
        goal_offset=goal_offset,
        seed=seed,
    )


# %%
def load_action_stats(dataset_path: str | Path, device: torch.device | str):
    """Exact action standardization used by the reference authors-model script."""
    with h5py.File(dataset_path, "r") as f:
        actions = np.asarray(f["action"][:], dtype=np.float32)

    actions = actions[np.isfinite(actions).all(axis=1)]
    scaler = StandardScaler().fit(actions)
    mean = torch.as_tensor(scaler.mean_, device=device, dtype=torch.float32)
    std = torch.as_tensor(scaler.scale_, device=device, dtype=torch.float32)
    return mean, std


# %%
def build_pusht_world(
    dataset_path: str | Path,
    authors_repo: str | Path,
    *,
    eval_budget: int = 50,
):
    """Create the same PushT world, dataset and success callables as the base script."""
    authors_repo = Path(authors_repo)
    with initialize_config_dir(
        version_base=None,
        config_dir=str((authors_repo / "config" / "eval").resolve()),
    ):
        cfg = compose(config_name="pusht")

    world_cfg = OmegaConf.to_container(cfg.world, resolve=True)
    world_cfg["num_envs"] = 1
    world_cfg["max_episode_steps"] = 2 * eval_budget

    world = swm.World(**world_cfg, image_shape=(224, 224))
    dataset = swm.data.load_dataset(str(dataset_path), format="hdf5")
    eval_callables = OmegaConf.to_container(cfg.eval.get("callables"), resolve=True)
    return world, dataset, eval_callables


# %%
class PlannerPolicy:
    """CEM/MPPI policy, preserving the reference script's planning behavior.

    receding_horizon is measured in action BLOCKS (each block contains K actions).
    For instance, H=5, K=5, receding_horizon=1 means replan every 5 actions.
    """

    def __init__(
        self,
        planner: str,
        model,
        action_mean: torch.Tensor,
        action_std: torch.Tensor,
        *,
        H: int = 5,
        K: int = 5,
        receding_horizon: int = 5,
        n_samples: int = 300,
        n_elites: int = 30,
        n_iters: int = 30,
        temperature: float = 10.0,
        clip_actions: bool = True,
        warm_start: bool = False,
        sampling_std: float = 1.0,
        collect_mppi_diagnostics: bool = False,
    ):
        if planner not in ("cem", "mppi"):
            raise ValueError("planner must be 'cem' or 'mppi'")
        if not 1 <= receding_horizon <= H:
            raise ValueError("receding_horizon must be between 1 and H")

        self.planner = planner
        self.model = model
        self.device = next(model.parameters()).device
        self.action_mean = action_mean.to(self.device)
        self.action_std = action_std.to(self.device)
        self.H = H
        self.K = K
        self.receding_horizon = receding_horizon
        self.n_samples = n_samples
        self.n_elites = n_elites
        self.n_iters = n_iters
        self.temperature = temperature
        self.clip_actions = clip_actions
        self.action_low = None
        self.action_high = None
        if clip_actions:
            self.action_low = ((-1.0 - self.action_mean) / self.action_std).repeat(K)
            self.action_high = ((1.0 - self.action_mean) / self.action_std).repeat(K)
        self.warm_start = warm_start
        self.action_queue = deque()
        self.previous_plan = None
        self.n_replans = 0
        self.sampling_std = sampling_std
        self.collect_mppi_diagnostics = collect_mppi_diagnostics
        self.mppi_diagnostics = []

        self.image_mean = torch.tensor(
            [0.485, 0.456, 0.406], device=self.device
        ).view(1, 1, 3, 1, 1)
        self.image_std = torch.tensor(
            [0.229, 0.224, 0.225], device=self.device
        ).view(1, 1, 3, 1, 1)

    def set_env(self, env):
        self.env = env

    def reset(self, *args, **kwargs):
        self.action_queue.clear()
        self.previous_plan = None
        self.n_replans = 0
        self.mppi_diagnostics.clear()

    def preprocess_pixels(self, x):
        x = torch.as_tensor(x, device=self.device).permute(0, 1, 4, 2, 3)
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        else:
            x = x.float()
        return (x - self.image_mean) / self.image_std

    @torch.inference_mode()
    def get_action(self, info, **kwargs):
        if not self.action_queue:
            pixels = self.preprocess_pixels(info["pixels"])
            goal = self.preprocess_pixels(info["goal"])

            Z = self.model.encode({"pixels": pixels})["emb"]
            Z_goal = self.model.encode({"pixels": goal})["emb"][0, 0]
            A_past = torch.empty(1, 0, self.K * 2, device=self.device)

            mu_init = None
            if self.warm_start and self.previous_plan is not None:
                shift = self.receding_horizon
                mu_init = torch.cat(
                    [
                        self.previous_plan[shift:],
                        torch.zeros_like(self.previous_plan[:shift]),
                    ],
                    dim=0,
                )

            if self.planner == "cem":
                U = cem(
                    self.model, Z, A_past, Z_goal,
                    H=self.H,
                    n_samples=self.n_samples,
                    n_elites=self.n_elites,
                    n_iters=self.n_iters,
                    action_low=self.action_low,
                    action_high=self.action_high,
                    mu_init=mu_init,
                )
            else:
                U = mppi(
                    self.model, Z, A_past, Z_goal,
                    H=self.H,
                    n_samples=self.n_samples,
                    n_iters=self.n_iters,
                    temperature=self.temperature,
                    action_low=self.action_low,
                    action_high=self.action_high,
                    mu_init=mu_init,
                    sampling_std=self.sampling_std,
                    diagnostics=(self.mppi_diagnostics
                                 if self.collect_mppi_diagnostics else None),
                )

            self.previous_plan = U.detach().clone()

            raw_actions = (
                U.reshape(self.H * self.K, 2) * self.action_std
                + self.action_mean
            )
            if self.clip_actions:
                raw_actions = raw_actions.clamp(-1.0, 1.0)
            raw_actions = raw_actions[:self.receding_horizon * self.K]
            self.action_queue.extend(raw_actions.cpu().numpy())
            self.n_replans += 1

        return np.asarray([self.action_queue.popleft()], dtype=np.float32)


# %%
def evaluate_planner(
    world,
    dataset,
    eval_callables,
    pairs: EvalPairs,
    policy: PlannerPolicy,
    *,
    eval_budget: int = 50,
    verbose: bool = True,
) -> dict:
    """Evaluate a planner on fixed pairs, reseeding each episode as in the base script.

    Returns aggregate metrics AND per-episode records (for paired comparisons).
    """
    world.set_policy(policy)
    successes = []
    records = []
    start = time.perf_counter()

    for i, (episode, step) in enumerate(zip(pairs.episodes, pairs.start_steps)):
        torch.manual_seed(pairs.seed + int(pairs.selected_rows[i]))
        policy.reset()

        episode_start = time.perf_counter()
        metrics = world.evaluate(
            dataset=dataset,
            episodes_idx=[int(episode)],
            start_steps=[int(step)],
            goal_offset=pairs.goal_offset,
            eval_budget=eval_budget,
            callables=eval_callables,
        )
        episode_seconds = time.perf_counter() - episode_start

        success = bool(np.asarray(metrics["episode_successes"]).ravel()[0])
        successes.append(success)
        records.append({
            "eval_id": i,
            "selected_row": int(pairs.selected_rows[i]),
            "episode": int(episode),
            "start_step": int(step),
            "goal_step": int(step) + pairs.goal_offset,
            "success": success,
            "time_seconds": episode_seconds,
            "n_replans": policy.n_replans,
        })
        if policy.planner == "mppi" and policy.collect_mppi_diagnostics:
            records[-1]["mppi_ess"] = policy.mppi_diagnostics.copy()
        if verbose:
            print(f"{policy.planner.upper()} | {i + 1}/{len(pairs)} | success={success}")

    elapsed = time.perf_counter() - start
    summary = {
        "success_rate": 100.0 * float(np.mean(successes)),
        "successes": successes,
        "time_seconds": elapsed,
        "episodes": records,
    }
    print(f"{policy.planner.upper()} success: {summary['success_rate']:.1f}%")
    return summary


# %%
def save_results(
    output_dir: str | Path,
    results: dict,
    config: dict,
    *,
    filename: str = "results.json",
):
    """Write a JSON summary and a CSV with one row per evaluated episode.

    Results should map experiment labels (e.g. 'cem', 'mppi_lambda_1') to
    the dictionaries returned by evaluate_planner.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = {**results, "config": config}
    json_path = output_dir / filename
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    rows = [
        {"experiment": name, **record}
        for name, result in results.items()
        for record in result["episodes"]
    ]
    csv_path = output_dir / "episodes.csv"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)

    print("Results saved to:", json_path)
    if rows:
        print("Per-episode results saved to:", csv_path)
    return json_path

# %%
