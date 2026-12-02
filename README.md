# LeWorldModel — PyTorch Reimplementation

We reimplement LeWorldModel from scratch in PyTorch and use PushT to compare CEM and MPPI, evaluate adaptive replanning under execution noise, and probe what the learned representations encode about physical state. LeWorldModel uses a joint-embedding predictive architecture (JEPA) to learn action-conditioned latent dynamics from pixels for model predictive control. This project was developed for the Robotics course of the MVA Master's program at ENS Paris-Saclay. [Original paper](https://arxiv.org/abs/2603.19312) · [Official implementation](https://github.com/lucas-maes/le-wm) · [Project poster](assets/poster.pdf)

## Demonstration

<p align="center">
  <img src="assets/pusht_demo.gif" width="360" alt="A PushT agent pushes and rotates the T-shaped block into the green goal pose">
</p>

Selected successful PushT rollout using our epoch-60 trained model, with calibrated BatchNorm and the Cross-Entropy Method (CEM). The frames come from the PushT simulator.

## Contributions

- From-scratch PyTorch implementation of LeWorldModel.
- Comparison of CEM and Model Predictive Path Integral (MPPI) planning.
- Adaptive replanning under noise applied to executed actions.
- Linear probing of learned representations for agent position, block position and block orientation.

## Architecture

![Visual encoder and action-conditioned dynamics predictor](assets/architecture.png)

A Vision Transformer encodes each observation into a latent vector. A causal Transformer predicts the next latent from observation and action history, with AdaLN-Zero injecting the action conditioning. Training combines latent prediction error with SIGReg, which encourages Gaussian projections of the embeddings. At evaluation time, CEM or MPPI searches over action sequences by minimizing the squared distance between the predicted terminal latent and the encoded goal.

## Experimental results

### Robustness to execution noise

With the official pretrained model, adaptive CEM increased success from **40% to 58% at action-noise σ = 0.2** on the same 50 PushT tasks. Both strategies shown here use the same history length. Episode time includes planning and simulation. [Saved robustness results](results/experiments/05_replanning_robustness/results.json)

| CEM strategy (σ = 0.2) | Success | Mean replans | Mean episode time |
| --- | ---: | ---: | ---: |
| Fixed replanning | 40% (20/50) | 1.82 | 2.26 s |
| Adaptive replanning | 58% (29/50) | 7.46 | 5.69 s |

The fixed strategy replans every 25 actions. The adaptive strategy replans every 5 actions, shortens the horizon to the end of the current 25-action phase, and warm-starts from the remaining CEM mean within that phase. The measured gain and roughly 2.5× episode time reflect these changes together.

### Planner comparison and local model performance

Both planner comparisons use the frozen official model. MPPI uses temperature 3 and sampling standard deviation 0.5, selected on separate calibration episodes. The independent benchmark is held out from MPPI calibration and excludes the historical benchmark episodes. Its episodes may still have been used to train the official model. [Calibration selection](results/experiments/01_mppi_calibration/selected_parameters.json) · [Historical comparison](results/experiments/02_reference_planners/results.json) · [Independent comparison](results/experiments/03_cem_vs_mppi/results.json)

| PushT benchmark | CEM success | MPPI success |
| --- | ---: | ---: |
| Historical, official sampling | 98% (49/50) | 88% (44/50) |
| Independent, calibration-held-out | 80% (40/50) | 82% (41/50) |

Our calibrated snapshots were evaluated with CEM on the historical benchmark. By epochs 60 and 70, respectively, 33 and 37 of the 50 evaluation tasks came from episodes already used in training. The scores describe performance on this fixed benchmark and include those overlapping tasks. [Saved control metrics](results/experiments/04_our_model_cem/summary.csv)

| Model | CEM success | Tasks from episodes used in local training |
| --- | ---: | ---: |
| Official pretrained | 98% (49/50) | — |
| Ours, epoch 60 | 64% (32/50) | 33/50 |
| Ours, epoch 70 | 54% (27/50) | 37/50 |

With episode-disjoint fit and test splits, the epoch-70 linear probes achieved test R² of 0.975 for agent position, 0.957 for block position and 0.651 for block orientation (sine and cosine). [Saved probe metrics](results/experiments/06_physical_linear_probing/metrics.csv)

## Installation

Install uv, then clone the repository. [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)

```sh
git clone https://github.com/Gabriel-PEZ/LeWorldModel.git
cd LeWorldModel
```

Choose one profile. Both use Python 3.13.15 and the frozen `uv.lock`.

```sh
# CPU for inference, tests and figure regeneration
uv sync --frozen --extra cpu --python 3.13.15

# NVIDIA CUDA 13.0 for training and GPU evaluation
uv sync --frozen --extra cu130 --python 3.13.15
```

The profiles are mutually exclusive. `cu130` provides PyTorch 2.14.1 and torchvision 0.29.1 with CUDA 13.0 and requires a compatible NVIDIA driver. If uv reports a certificate error, retry the same command with `--system-certs`. After installation, `uv run --no-sync` keeps the selected environment in use without synchronizing it again.

## Data and pretrained models

Tests and figures use the files in the clone. Training and simulator evaluations use the PushT dataset. Official-model evaluations also use the pinned upstream code and weights.

| Input | Official source and revision | Expected local path |
| --- | --- | --- |
| PushT dataset | Download `pusht_expert_train.h5.zst` and decompress it with Zstandard. [Dataset at `655cd446`](https://huggingface.co/datasets/quentinll/lewm-pusht/tree/655cd446b9929369d7d406001da85c15d1457850) | `data/pusht/pusht_expert_train.h5` |
| Official checkpoint | Download `config.json` and `weights.pt`. [Model at `22b330c2`](https://huggingface.co/quentinll/lewm-pusht/tree/22b330c28c27ead4bfd1888615af1340e3fe9052) | `checkpoints/authors/pusht/config.json` and `checkpoints/authors/pusht/weights.pt` |
| Official source | Use the pinned checkout below. [Source at `8edfeb33`](https://github.com/lucas-maes/le-wm/tree/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac) | Sibling directory `../le-wm-official`, including `config/eval/pusht.yaml` |

```sh
git clone https://github.com/lucas-maes/le-wm.git ../le-wm-official
git -C ../le-wm-official checkout --detach 8edfeb336732b5f3ce7b8b210d0ba370a09e2cac
```

The unified environment supplies the dependencies for the official baseline. Our trained checkpoints are kept locally and are not distributed.

## Repository structure

- `src/leworldmodel/` contains the model, rollout, planners and evaluation utilities.
- `scripts/` contains training and learning evaluation. `scripts/experiments/` runs the six experiment protocols and `scripts/figures/` regenerates their figures.
- `results/experiments/` and `results/archive/` contain published artifacts. New run outputs and generated figures stay local.
- `tests/` contains CPU unit tests. `assets/` contains the poster, architecture diagram and demonstration.

## Training and experiments

Set `run_name` in the configuration cell of `scripts/train.py`. The default is `pusht_lewm`. `RESUME = False` starts a fresh run and requires a new `checkpoints/<run_name>/` directory. To continue, set `RESUME = True` and retain that run's `last.pt`.

```sh
uv run --no-sync python scripts/train.py
uv run --no-sync python scripts/evaluate_learning.py --run pusht_lewm
```

Training progresses in 10-epoch sessions with 2,000 new episodes per session and 20% replay sampling from earlier sessions after the first. Action normalization stays fixed to the first training session. Training-only BatchNorm calibration produces `epoch_*_bn_calibrated.pt` snapshots for evaluation. The official baseline uses separate action statistics fitted on finite dataset actions. The learning evaluation writes metrics and diagnostics to `results/runs/<run_name>/`.

The scripts in `scripts/experiments/` have editable `# %%` configuration cells. Run `01` before `02` and `03` to generate their calibration inputs. `04` and `05` read the published official reference from `02`. Set the same `run_name` in `04` and `06` to use your calibrated snapshots.

| Script | Protocol |
| --- | --- |
| `01_mppi_calibration.py` | Screen and refine MPPI settings and save the independent task split. |
| `02_reference_planners.py` | Compare CEM and calibrated MPPI on the historical tasks. |
| `03_cem_vs_mppi.py` | Compare the planners on the independent test split. |
| `04_our_model_cem.py` | Evaluate local checkpoints with CEM on the historical tasks. |
| `05_replanning_robustness.py` | Compare replanning strategies under execution noise with the official model. |
| `06_physical_linear_probing.py` | Probe physical state from frozen representations. |

Published results live under `results/experiments/` and `results/archive/`. New experiments write to `results/experiment_runs/`, with run-specific subdirectories for `04` and `06`.

### Regenerate the figures

From the repository root, run the six scripts below. They read the tracked JSON and CSV files and save PNG and PDF outputs to `results/figures/`. For headless rendering, set `MPLBACKEND=Agg` in your shell. For the independent CEM/MPPI panel, set `benchmark = 'held_out'` in the figure script's configuration cell and run it again.

```sh
uv run --no-sync python scripts/figures/plot_mppi_calibration.py
uv run --no-sync python scripts/figures/plot_cem_vs_mppi.py
uv run --no-sync python scripts/figures/plot_control_performance.py
uv run --no-sync python scripts/figures/plot_robustness.py
uv run --no-sync python scripts/figures/plot_representation_quality.py
uv run --no-sync python scripts/figures/plot_open_loop_prediction.py
```

## Testing and reproducibility

Run the 35 unit tests in the `cpu` environment. They use synthetic inputs and require no dataset, simulator, pretrained checkpoint or GPU.

```sh
uv run --no-sync python -B -m pytest -p no:cacheprovider -q tests
```

- **Figures.** A fresh Windows clone with the frozen CPU profile passed all 35 tests and reproduced the figure variants from tracked artifacts. Pixel-level agreement was checked against the Windows CUDA environment's plotting baselines.
- **New experiments.** Reruns require the PushT data, the relevant checkpoint and upstream files, and the task and model settings in each script. Train locally to produce checkpoints for the reimplementation.
- **Historical replay and resume.** Exact historical replay remains unverified. Resume checks can reject platform-specific legacy calibration paths in `03` and `run_02` checkpoint identifiers in `04`. The `05` guard rejects the published sweep because of differences in the reference digest, evaluator fingerprint and NumPy version, and because the sweep predates the current script fingerprint.

## License

The MIT license covers the original source code. The published results, architecture diagram, poster, and demonstration GIF are outside its scope. Third-party resources and institutional logos remain subject to their respective licenses and rights. Upstream LeWorldModel material retains its MIT terms and copyright notice. [Project license](LICENSE) · [Upstream license](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/LICENSE)

## Acknowledgements and citation

Project by **Gabriel Pézennec** and **Jules Hajjar** for the MVA Robotics course. The original LeWorldModel authors released the upstream implementation, PushT dataset and pretrained baseline used here.

If you use LeWorldModel, cite Lucas Maes, Quentin Le Lidec, Damien Scieur, Yann LeCun, and Randall Balestriero (2026), arXiv:2603.19312. [LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels](https://arxiv.org/abs/2603.19312)

```bibtex
@article{maes_lelidec2026lewm,
  title   = {{LeWorldModel}: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels},
  author  = {Maes, Lucas and Le Lidec, Quentin and Scieur, Damien and LeCun, Yann and Balestriero, Randall},
  journal = {arXiv preprint arXiv:2603.19312},
  year    = {2026},
  doi     = {10.48550/arXiv.2603.19312},
  url     = {https://arxiv.org/abs/2603.19312}
}
```
