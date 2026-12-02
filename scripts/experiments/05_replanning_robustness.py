# %%
"""
Paired PushT robustness experiment
"""
import csv
import hashlib
import inspect
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from leworldmodel.baselines.authors import load_authors_model
from leworldmodel.experiments import pusht_eval as pe


# %%
class RobustPlannerPolicy(pe.PlannerPolicy):
    """Reference policy, or shrinking-horizon CEM with optional real history."""

    def __init__(self, *, strategy, sigma, noise_seed, eval_budget, **kwargs):
        if strategy not in ("reference", "shrinking", "shrinking_history"):
            raise ValueError(f"Unknown strategy: {strategy}")
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError("sigma must be finite and nonnegative")
        super().__init__(**kwargs)
        self.strategy = strategy
        self.sigma = float(sigma)
        self.noise_seed = int(noise_seed)
        self.eval_budget = int(eval_budget)
        self.phase_actions = self.H * self.K
        if (self.planner != "cem" or not self.clip_actions or self.warm_start
                or self.K != 5 or self.H != 5 or self.eval_budget != 50
                or self.receding_horizon != (self.H if strategy == "reference" else 1)):
            raise ValueError("Unexpected robustness protocol")
        self.history_len = 3 if strategy == "shrinking_history" else 1
        self.noise = None
        self.t = 0
        self.finished = True
        self.latents = deque(maxlen=self.history_len)
        self.past_blocks = deque(maxlen=self.history_len - 1)
        self.pending_commands = []
        self.plan_log = []
        self.n_predicted_blocks = 0
        self.command_log = []
        self.executed_log = []

    def prepare_task(self, selected_row):
        self.finished = True  # permit resetting after the previous evaluation
        self.reset()
        rng = np.random.default_rng(np.random.SeedSequence([
            self.noise_seed, int(selected_row)
        ]))
        self.noise = rng.standard_normal((self.eval_budget, 2)).astype(np.float32)
        self.finished = False

    def reset(self, *args, **kwargs):
        # Several resets before action 0 are harmless. A mid-task reset must not
        # silently restart the noise or history clock.
        if not getattr(self, "finished", True) and getattr(self, "t", 0) > 0:
            raise RuntimeError("Unexpected policy reset after actions were issued")
        super().reset(*args, **kwargs)
        self.t = 0
        self.latents.clear()
        self.past_blocks.clear()
        self.pending_commands.clear()
        self.plan_log.clear()
        self.command_log.clear()
        self.executed_log.clear()
        self.n_predicted_blocks = 0

    def _encode_current(self, info):
        pixels = self.preprocess_pixels(info["pixels"])
        if pixels.ndim != 5 or tuple(pixels.shape[:2]) != (1, 1):
            raise ValueError(f"Expected one current image, got {tuple(pixels.shape)}")
        z = self.model.encode({"pixels": pixels})["emb"]
        if z.ndim != 3 or tuple(z.shape[:2]) != (1, 1):
            raise ValueError(f"Unexpected latent shape: {tuple(z.shape)}")
        return z

    def _encode_goal(self, info):
        goal = self.preprocess_pixels(info["goal"])
        if tuple(goal.shape[:2]) != (1, 1):
            raise ValueError("Expected one goal image")
        return self.model.encode({"pixels": goal})["emb"][0, 0]

    def _history(self, info):
        z = self._encode_current(info)
        if self.history_len == 1:
            return z, z.new_empty((1, 0, self.K * 2))
        if self.t > 0:
            if len(self.pending_commands) != self.K:
                raise RuntimeError("Past action block is not aligned with observations")
            raw = torch.as_tensor(np.stack(self.pending_commands),
                                  dtype=self.action_mean.dtype, device=self.device)
            block = ((raw - self.action_mean) / self.action_std).reshape(1, 1, -1)
            self.past_blocks.append(block.to(dtype=z.dtype))
        self.pending_commands.clear()
        self.latents.append(z)
        Z = torch.cat(tuple(self.latents), dim=1)
        A = (torch.cat(tuple(self.past_blocks), dim=1) if self.past_blocks
             else z.new_empty((1, 0, self.K * 2)))
        if A.shape[1] != Z.shape[1] - 1:
            raise RuntimeError("Misaligned real history")
        return Z, A

    def _new_plan(self, info):
        if self.t % self.K:
            raise RuntimeError("Replanning is not aligned with the action block")
        H = (self.phase_actions - self.t % self.phase_actions) // self.K
        Z, A_past = self._history(info)
        goal = self._encode_goal(info)
        # At a phase boundary, there is no remaining plan to warm-start from.
        mu_init = None
        if self.t % self.phase_actions:
            if self.previous_plan is None or self.previous_plan.shape[0] != H + 1:
                raise RuntimeError("Warm-start plan length is inconsistent")
            mu_init = self.previous_plan[1:].clone()
        U = pe.cem(self.model, Z, A_past, goal, H=H,
                   n_samples=self.n_samples, n_elites=self.n_elites,
                   n_iters=self.n_iters, action_low=self.action_low,
                   action_high=self.action_high, mu_init=mu_init)
        if tuple(U.shape) != (H, self.K * 2) or not torch.isfinite(U).all():
            raise RuntimeError("Invalid CEM output")
        self.previous_plan = U.detach().clone()
        raw = (U.reshape(H * self.K, 2) * self.action_std + self.action_mean).clamp(-1., 1.)
        self.action_queue.extend(raw[:self.K].cpu().numpy())
        self.n_replans += 1
        self.n_predicted_blocks += H
        self.plan_log.append([self.t, H, int(Z.shape[1]), mu_init is not None])

    @torch.inference_mode()
    def get_action(self, info, **kwargs):
        if self.noise is None or self.finished or not 0 <= self.t < self.eval_budget:
            raise RuntimeError("No active task or action budget exceeded")
        if self.strategy == "reference":
            # Delegate to the exact reference implementation, including at sigma=0.
            if not self.action_queue:
                if tuple(np.shape(info["pixels"])[:2]) != (1, 1):
                    raise RuntimeError("Reference does not receive one current observation")
                self.plan_log.append([self.t, self.H, 1, False])
                self.n_predicted_blocks += self.H
            command = super().get_action(info, **kwargs)
        else:
            if not self.action_queue:
                self._new_plan(info)
            command = np.asarray([self.action_queue.popleft()], dtype=np.float32)
        if command.shape != (1, 2) or not np.isfinite(command).all():
            raise RuntimeError("Unexpected primitive action")
        if np.any(np.abs(command) > 1.000001):
            raise RuntimeError("Command out of bounds")
        if self.strategy == "shrinking_history":
            # Only commanded actions are known to the controller, never the noise.
            self.pending_commands.append(command[0].copy())
        executed = (np.clip(command + self.sigma * self.noise[self.t], -1., 1.)
                    if self.sigma != 0 else command.copy()).astype(np.float32)
        self.command_log.append(command[0].copy())
        self.executed_log.append(executed[0].copy())
        self.t += 1
        return executed

    def diagnostics(self):
        if self.t != len(self.command_log) or self.t != len(self.executed_log):
            raise RuntimeError("Invalid action count")
        interval = 25 if self.strategy == "reference" else 5
        expected = list(range(0, self.t, interval))
        if [p[0] for p in self.plan_log] != expected or self.n_replans != len(expected):
            raise RuntimeError("Unexpected planning schedule")
        if self.strategy != "reference":
            for t, H, L, warm in self.plan_log:
                if H != (25 - t % 25) // 5 or warm != bool(t % 25):
                    raise RuntimeError("Incorrect shrinking horizon / warm-start")
                if L != min(self.history_len, t // 5 + 1):
                    raise RuntimeError("Incorrect real history length")
        cmd = np.asarray(self.command_log, dtype=np.float32).reshape(-1, 2)
        exe = np.asarray(self.executed_log, dtype=np.float32).reshape(-1, 2)
        expected_exe = np.clip(cmd + self.sigma * self.noise[:self.t], -1., 1.)
        np.testing.assert_allclose(exe, expected_exe, rtol=0, atol=1e-7)
        return {"n_actions": self.t, "n_predicted_blocks": self.n_predicted_blocks,
                "noise_sha256": hashlib.sha256(self.noise.tobytes()).hexdigest(),
                "plan_schedule": self.plan_log.copy(),
                "effective_noise_rms": float(np.sqrt(np.mean((exe-cmd)**2))) if self.t else 0.0,
                "commanded_actions": cmd.tolist(), "executed_actions": exe.tolist()}


# %%
def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def preflight(model, mean, std):
    """Exercise the actual CEM installed in the user's environment, not a copy."""
    required = {"H", "n_samples", "n_elites", "n_iters", "action_low", "action_high", "mu_init"}
    if not required.issubset(inspect.signature(pe.cem).parameters):
        raise RuntimeError("Your local cem.py is outdated (missing clipping or warm-start)")
    if mean.shape != (2,) or std.shape != (2,) or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not (std > 0).all():
        raise RuntimeError("Invalid action statistics")
    p = model.predictor
    pos = getattr(p, "pos_embedding", None)
    if pos is None:
        pos = getattr(p, "E_pos", None)
    if pos is None or pos.ndim != 3 or pos.shape[1] < 3:
        raise RuntimeError("Cannot verify the official predictor supports 3 real latents")
    d = pos.shape[-1]
    device = mean.device
    low = ((-1. - mean) / std).repeat(5)
    high = ((1. - mean) / std).repeat(5)
    roll = getattr(inspect.unwrap(pe.cem), "__globals__", {}).get("rollout")
    if not callable(roll):
        raise RuntimeError("Cannot identify rollout used by local CEM; inspect cem.py first")  # noqa: TRY004
    # Compare the installed rollout against an explicit causal, sliding-window
    # rollout. The direct predictor API is the same one used in the model adapter.
    def direct_predict(z, a):
        if callable(getattr(model, "predict", None)) and callable(getattr(model, "action_encoder", None)):
            return model.predict(z, model.action_encoder(a))
        return model.predictor(z, a)
    N = int(pos.shape[1])
    with torch.inference_mode():
        for L in (1, 2, 3):
            z = torch.linspace(-.6, .7, L*d, device=device, dtype=pos.dtype).reshape(1,L,d)
            past = torch.linspace(-.7, .4, (L-1)*10, device=device, dtype=pos.dtype).reshape(1,L-1,10) if L > 1 else z.new_empty((1,0,10))
            future = torch.linspace(.1, .9, 50, device=device, dtype=pos.dtype).reshape(1,5,10)
            zz, aa = z, past
            preds = []
            for j in range(5):
                actions = torch.cat((aa, future[:,j:j+1]), dim=1)
                next_z = direct_predict(zz, actions)[:, -1:]
                preds.append(next_z)
                zz = torch.cat((zz, next_z), dim=1)[:, -N:]
                aa = actions[:, -(zz.shape[1]-1):] if zz.shape[1] > 1 else actions[:, :0]
            actual = roll(model, z, past, future)
            torch.testing.assert_close(actual, torch.cat(preds, dim=1), rtol=1e-4, atol=1e-5)
    print("Preflight: causal rollout matches direct prediction for L=1,2,3.")
    # Use the same model and local solver for every combination of L and H.
    # This checks interface/shape compatibility, not predictive accuracy.
    with torch.inference_mode():
        for L in (1, 2, 3):
            z = torch.zeros(1, L, d, device=device, dtype=pos.dtype)
            a = torch.zeros(1, L-1, 10, device=device, dtype=pos.dtype)
            target = torch.zeros(d, device=device, dtype=pos.dtype)
            for H in (1, 2, 3, 4, 5):
                mu = ((low + high) / 2).repeat(H, 1)
                u = pe.cem(model, z, a, target, H=H, n_samples=4, n_elites=2,
                           n_iters=2, action_low=low, action_high=high, mu_init=mu)
                if tuple(u.shape) != (H, 10) or not torch.isfinite(u).all():
                    raise RuntimeError(f"CEM preflight failed: L={L}, H={H}")
                if not ((u >= low-1e-6) & (u <= high+1e-6)).all():
                    raise RuntimeError("CEM preflight produced out-of-bounds plan")
    print("Preflight: local CEM accepts L=1,2,3 and H=1,...,5.")


def evaluate_condition(world, dataset, callables, pairs, policy):
    """Use the unmodified shared evaluator on one fixed pair at a time.

    This lets us inject the task ID before its reset, without editing pusht_eval.py.
    The shared evaluator still owns torch seeding, reset, simulator and success.
    """
    records = []
    successes = []
    start = time.perf_counter()
    for i in range(len(pairs)):
        row = int(pairs.selected_rows[i])
        one = pe.EvalPairs(pairs.selected_rows[i:i+1], pairs.episodes[i:i+1],
                           pairs.start_steps[i:i+1], pairs.goal_offset, pairs.seed)
        policy.prepare_task(row)
        data = pe.evaluate_planner(world, dataset, callables, one, policy,
                                   eval_budget=policy.eval_budget, verbose=False)
        if len(data["episodes"]) != 1 or len(data["successes"]) != 1:
            raise RuntimeError("Expected exactly one evaluation result")
        record = dict(data["episodes"][0])
        if (int(record["selected_row"]), int(record["episode"]), int(record["start_step"])) != (row, int(one.episodes[0]), int(one.start_steps[0])):
            raise RuntimeError("Evaluator changed the task")
        record["eval_id"] = i
        record.update(policy.diagnostics())
        policy.finished = True
        records.append(record)
        successes.append(bool(data["successes"][0]))
        print(f"{policy.strategy} | sigma={policy.sigma:g} | {i+1}/{len(pairs)} | success={successes[-1]}")
    return {"success_rate": 100. * float(np.mean(successes)), "successes": successes,
            "time_seconds": time.perf_counter() - start, "episodes": records}


def validate(data, pairs, noise_seed, eval_budget):
    if len(data["successes"]) != len(pairs) or len(data["episodes"]) != len(pairs):
        raise ValueError("Incomplete saved condition")
    for i, rec in enumerate(data["episodes"]):
        expected = (int(pairs.selected_rows[i]), int(pairs.episodes[i]), int(pairs.start_steps[i]))
        if (int(rec["selected_row"]), int(rec["episode"]), int(rec["start_step"])) != expected:
            raise ValueError("Saved conditions differ in tasks or ordering")
        if bool(rec["success"]) != bool(data["successes"][i]):
            raise ValueError("Inconsistent success record")
        rng = np.random.default_rng(np.random.SeedSequence([noise_seed, expected[0]]))
        noise = rng.standard_normal((eval_budget, 2)).astype(np.float32)
        if rec["noise_sha256"] != hashlib.sha256(noise.tobytes()).hexdigest():
            raise ValueError("Noise does not match the fixed task seed")



def same_protocol(old_cfg, new_cfg):
    """Compare every configuration field except the experiment script's hash."""
    def without_script_hash(cfg):
        cfg = dict(cfg)
        hashes = dict(cfg["code_sha256"])
        hashes.pop("script", None)
        cfg["code_sha256"] = hashes
        return cfg
    return without_script_hash(old_cfg) == without_script_hash(new_cfg)


# %%
# Configuration — unchanged from the original robustness experiment.
root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "pyproject.toml").is_file())
dataset_path = root / "data" / "pusht" / "pusht_expert_train.h5"
authors_repo = root.parent / "le-wm-official"
pairs_path = root / "results" / "pusht_eval_pairs_50.json"
ref_path = root / "results" / "experiments" / "02_reference_planners" / "results.json"
# The published sweep has separate historical provenance. Write new runs elsewhere.
out = root / "results" / "experiment_runs" / "05_replanning_robustness"
seed, n_eval, goal_offset, eval_budget = 42, 50, 25, 50
noise_seed = 1234  # independent of PyTorch / CEM; fixed before evaluation
sigmas = [0., .05, .1, .2, .3]
strategies = ["reference", "shrinking", "shrinking_history"]
common = {"H": 5, "K": 5, "n_samples": 300, "n_elites": 30, "n_iters": 30,
              "clip_actions": True, "warm_start": False}
for p in (dataset_path, pairs_path, ref_path, authors_repo / "config" / "eval" / "pusht.yaml"):
    if not p.is_file():
        raise FileNotFoundError(p)

# %%
# Load the historical benchmark and validate the official CEM reference.
pairs_hash = sha256(pairs_path)
pairs = pe.load_or_create_pairs(dataset_path, pairs_path, seed=seed, n_eval=n_eval, goal_offset=goal_offset)
if sha256(pairs_path) != pairs_hash or len(pairs) != n_eval:
    raise RuntimeError("Fixed benchmark changed")
reference = json.loads(ref_path.read_text(encoding="utf-8"))
ref_cfg = reference["config"]
ref_expected = {"model": "authors_pretrained_pusht", "dataset": dataset_path.name,
                    "pairs_file": str(pairs_path.relative_to(root)), "seed": seed, "n_eval": n_eval,
                    "horizon": 5, "action_block": 5, "receding_horizon": 5, "goal_offset": 25,
                    "eval_budget": 50, "n_samples": 300, "n_elites": 30, "n_iters": 30,
                    "clip_actions": True, "bounded_planning": True}
if any(ref_cfg.get(k) != v for k, v in ref_expected.items()) or ref_cfg.get("warm_start", False):
    raise RuntimeError("Experiment 02 configuration differs")
ref_records = reference["cem"]["episodes"]
if len(ref_records) != n_eval or len(reference["cem"]["successes"]) != n_eval or any(
    (int(r["selected_row"]), int(r["episode"]), int(r["start_step"])) != (int(row), int(ep), int(step))
    for r, row, ep, step in zip(ref_records, pairs.selected_rows, pairs.episodes, pairs.start_steps)
):
    raise RuntimeError("Experiment 02 pairs differ")

# %%
# Load the frozen model and check the actual planner interfaces.
model = load_authors_model().eval().requires_grad_(False)
device = next(model.parameters()).device
mean, std = pe.load_action_stats(dataset_path, device)
preflight(model, mean, std)

# %%
# Record the exact experimental protocol and code identities.
# Record the actual code used; refuse to mix old/new implementations on resume.
code_hash = {}
# Use the repository file explicitly: __file__ may be unavailable in VS Code cells.
script_path = root / "scripts" / "experiments" / "05_replanning_robustness.py"
code_hash["script"] = sha256(script_path)
for label, obj in (("planner", pe.PlannerPolicy), ("cem", pe.cem), ("model_loader", load_authors_model)):
    path = inspect.getsourcefile(obj)
    if path and Path(path).is_file():
        code_hash[label] = sha256(path)
roll = getattr(inspect.unwrap(pe.cem), "__globals__", {}).get("rollout")
if roll is not None and inspect.getsourcefile(inspect.unwrap(roll)):
    code_hash["rollout"] = sha256(inspect.getsourcefile(inspect.unwrap(roll)))
cost = getattr(inspect.unwrap(pe.cem), "__globals__", {}).get("latent_cost")
if callable(cost) and inspect.getsourcefile(inspect.unwrap(cost)):
    code_hash["cost"] = sha256(inspect.getsourcefile(inspect.unwrap(cost)))
code_hash["world_config"] = sha256(authors_repo / "config" / "eval" / "pusht.yaml")
# Hash the state dict (including buffers) for checkpoint identity and no mutation.
def model_hash():
    h = hashlib.sha256()
    for key, val in model.state_dict().items():
        h.update(key.encode()); h.update(str(val.dtype).encode()); h.update(str(tuple(val.shape)).encode())
        h.update(val.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
weights_hash = model_hash()
cfg = {"experiment": "robustness", "model": "authors_pretrained_pusht", "model_sha256": weights_hash,
       "pairs_sha256": pairs_hash, "reference_sha256": sha256(ref_path), "seed": seed,
       "noise_seed": noise_seed, "noise_type": "iid_gaussian_primitive_command_then_clip",
       "sigmas": sigmas, "strategies": strategies, "n_eval": n_eval, "goal_offset": goal_offset,
       "eval_budget": eval_budget, "H": 5, "K": 5, "phase_actions": 25,
       "n_samples": 300, "n_elites": 30, "n_iters": 30, "clip_actions": True,
       "warm_start": {"reference": False, "shrinking": "remaining_mean", "shrinking_history": "remaining_mean"},
       "history_len": {"reference": 1, "shrinking": 1, "shrinking_history": 3},
       "history_actions": "commanded_before_noise", "device": str(device), "torch": str(torch.__version__),
       "numpy": np.__version__, "action_mean": mean.tolist(), "action_std": std.tolist(), "code_sha256": code_hash}

# %%
# Resume completed conditions, checking the saved protocol.
out.mkdir(parents=True, exist_ok=True)
result_file = out / "results.json"
results = {}
labels = {f"{s}_sigma_{v:g}" for s in strategies for v in sigmas}
if result_file.is_file():
    saved = json.loads(result_file.read_text(encoding="utf-8"))
    saved_cfg = saved.pop("config")
    if not set(saved).issubset(labels):
        raise RuntimeError("Unexpected saved condition; use a new output directory")
    if saved_cfg != cfg:
        # Allow the original nominal-only migration, or the exact source version
        # from which this cell-only refactor was made. Every other hash and
        # protocol field must still match; never silently accept evaluator changes.
        previous_script_hashes = {
            "066cbf3c82e0ef9417b3bb0584d232ee2df55838a8bdf73c898481e226f0d2f9",
            "0ab38eeaf116398a1c89c484e334d85b9e347f3eac4af7767ba396a0143dea8a",
        }
        old_script_hash = saved_cfg.get("code_sha256", {}).get("script")
        known_refactor = old_script_hash in previous_script_hashes
        legacy_nominal = set(saved) == {"reference_sigma_0"}
        if not same_protocol(saved_cfg, cfg) or not (legacy_nominal or known_refactor):
            raise RuntimeError("Saved configuration differs; use a new output directory. "
                               "For existing figures, run plot_robustness.py directly.")
        for data in saved.values():
            validate(data, pairs, noise_seed, eval_budget)
        backup = out / ("results_before_cell_refactor.json" if known_refactor
                        else "results_before_diagnostic_update.json")
        if not backup.exists():
            with backup.open("xb") as f:
                f.write(result_file.read_bytes())
        print("Resuming after a script-only update.")
        print("Original results preserved at:", backup)
    results = saved
    for data in results.values():
        validate(data, pairs, noise_seed, eval_budget)
    print("Completed conditions recovered:", list(results))

# %%
# Evaluate all missing strategy/noise combinations and save each condition.
world, dataset, callables = pe.build_pusht_world(dataset_path, authors_repo, eval_budget=eval_budget)
# Start with the nominal reference. Report differences from exp. 02 without blocking.
for sigma in sigmas:
    for strategy in strategies:
        label = f"{strategy}_sigma_{sigma:g}"
        if label not in results:
            policy = RobustPlannerPolicy(strategy=strategy, sigma=sigma, noise_seed=noise_seed,
                                         eval_budget=eval_budget, planner="cem", model=model,
                                         action_mean=mean, action_std=std,
                                         receding_horizon=5 if strategy == "reference" else 1, **common)
            data = evaluate_condition(world, dataset, callables, pairs, policy)
            validate(data, pairs, noise_seed, eval_budget)
            if model_hash() != weights_hash:
                raise RuntimeError("Model parameters or buffers changed during evaluation")
            results[label] = data
            # Atomic checkpoint; each condition is saved immediately.
            tmp = result_file.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({**results, "config": cfg}, indent=2), encoding="utf-8")
            tmp.replace(result_file)
        if label == "reference_sigma_0":
            old = np.asarray(reference["cem"]["successes"], dtype=bool)
            new = np.asarray(results[label]["successes"], dtype=bool)
            n_diff = int(np.count_nonzero(old != new))
            print(f"Experiment 02 nominal reference: {old.sum()}/{len(old)}")
            print(f"Experiment 05 nominal reference: {new.sum()}/{len(new)}")
            print(f"Different outcomes: {n_diff}/{len(old)}")
            if n_diff:
                print("WARNING: Nominal reference differs from exp. 02. "
                      "Continuing with the measured exp. 05 reference.")
            else:
                print("Nominal reference matches experiment 02 task-by-task.")

# %%
# Save JSON, episode CSV, summary and paired outcomes.
# Reuse the shared serializer (all records have the same fields).
pe.save_results(out, results, cfg)
rows = []
for s in strategies:
    nominal = results[f"{s}_sigma_0"]["success_rate"]
    for sigma in sigmas:
        data = results[f"{s}_sigma_{sigma:g}"]
        rec = data["episodes"]
        rows.append({"strategy": s, "sigma": sigma, "successes": int(sum(data["successes"])), "n_eval": n_eval,
                         "success_rate": data["success_rate"], "nominal_drop": nominal-data["success_rate"],
                         "mean_seconds": float(np.mean([r["time_seconds"] for r in rec])),
                         "mean_replans": float(np.mean([r["n_replans"] for r in rec])),
                         "mean_predicted_blocks": float(np.mean([r["n_predicted_blocks"] for r in rec])),
                         "mean_actions": float(np.mean([r["n_actions"] for r in rec])),
                         "mean_effective_noise_rms": float(np.mean([r["effective_noise_rms"] for r in rec]))})
with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
paired = []
for sigma in sigmas:
    for a, b in (("reference", "shrinking"), ("reference", "shrinking_history"), ("shrinking", "shrinking_history")):
        A = np.asarray(results[f"{a}_sigma_{sigma:g}"]["successes"], dtype=bool)
        B = np.asarray(results[f"{b}_sigma_{sigma:g}"]["successes"], dtype=bool)
        paired.append({"sigma": sigma, "method_a": a, "method_b": b, "both_success": int(sum(A&B)),
                           "a_only": int(sum(A&~B)), "b_only": int(sum(~A&B)), "both_fail": int(sum(~A&~B))})
with (out / "paired_outcomes.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(paired[0])); w.writeheader(); w.writerows(paired)
print("Results saved to", out)

# %%
