# CEDA-FGCS

Multi-agent reinforcement learning for emergency drone dispatch. Five drones share a 100×100 grid world and must reach patients of varying severity before their survival odds decay, while managing battery, avoiding obstacles, and coping with wind and low-signal hazard zones.

Training uses **centralized training with decentralized execution (CTDE)**: each drone acts from its own local observation through a shared Q-network, while a QMIX-style mixer with a central state encoder learns the joint value during training.

## Highlights

- **Environment**: 100×100 grid, 800 obstacles, 5 drones, up to 50 patients (3 severity levels, stochastic survival decay), periodic patient spawns, wind zones (extra battery drain, 15% move failure) and low-signal zones (50% move failure).
- **Actions**: north, south, west, east, hover, land.
- **Agent network**: entity set transformers over drones and patients, action–entity cross-attention, and a local 21×21 grid view.
- **Learning**: QMIX mixer, prioritized replay, 5-step returns, target networks, curriculum learning, and periodic greedy (ε = 0) evaluation.
- **Engineering**: headless mode for servers, batched multi-environment rollouts, CUDA BF16 mixed precision, and resumable checkpoints.

## Repository contents

| File | Description |
|---|---|
| `ceda_fgcs.py` | Environment, models, training loop, and evaluation (single script) |
| `ctde_agent_marl_FGCS.pth` | Trained model: policy, mixer, target networks, and optimizer state |
| `requirements.txt` | Python dependencies |
| `evaluation/` | Scripts that regenerate the paper's evaluation results and figures |
| `results/` | The result files the paper's numbers are taken from |

## Installation

Requires Python 3.10+.

```bash
git clone https://github.com/FyneappleJuice/CEDA.git
cd CEDA
pip install -r requirements.txt
```

For GPU training, install the CUDA build of PyTorch that matches your system (see [pytorch.org](https://pytorch.org/get-started/locally/)).

## Usage

Quick check that everything works (2 short episodes):

```bash
python ceda_fgcs.py --smoke-test --headless
```

Full training (12,000 episodes by default):

```bash
python ceda_fgcs.py --headless --output-dir runs/exp1
```

Leave out `--headless` to watch the simulation in a Pygame window.

Resume from a checkpoint:

```bash
python ceda_fgcs.py --headless --output-dir runs/exp1 --resume runs/exp1/checkpoint_ep250.pt
```

### Command-line options

| Option | Default | Description |
|---|---|---|
| `--headless` | off | Disable the Pygame display (also set by `CEDA_HEADLESS=1`) |
| `--output-dir` | `.` | Where metrics and models are written (also `CEDA_OUTPUT_DIR`) |
| `--episodes` | 12000 | Training episodes |
| `--max-steps` | 800 | Max steps per episode |
| `--seed` | 7 | Random seed |
| `--checkpoint-every` | 250 | Checkpoint interval (episodes) |
| `--device` | `auto` | `auto`, `cpu`, or e.g. `cuda:0` |
| `--fast-math` | off | Enable TF32 on NVIDIA GPUs |
| `--no-amp` | off | Disable BF16 mixed precision |
| `--evaluation-every` | see script | Greedy evaluation interval (0 disables) |
| `--evaluation-episodes` | see script | Episodes per evaluation |
| `--rollout-workers` | see script | Parallel environments (1 = serial) |
| `--resume` | none | Checkpoint to resume from |
| `--profile-memory` | off | Enable `tracemalloc` (slow) |
| `--smoke-test` | off | Run a 2-episode sanity check |

### Outputs

- `training_metrics.json` / `training_metrics.jsonl`: per-episode and evaluation metrics
- `checkpoint_ep<N>.pt`: periodic resumable checkpoints
- `ctde_agent_marl_FGCS.pth`: final model

## Loading the trained model

```python
import torch

ckpt = torch.load("ctde_agent_marl_FGCS.pth", map_location="cpu", weights_only=False)
print(ckpt["model_version"], ckpt["num_agents"], ckpt["grid_size"])
policy_state = ckpt["policy_state_dict"]
mixer_state = ckpt["mixer_state_dict"]
```

The checkpoint's `model_version` field reads `CEDA-FGCS-PX4`, while `ceda_fgcs.py` sets `MODEL_VERSION = "CEDA-FGCS"`. Apart from this tag, every configuration field that `ceda_fgcs.py` writes into a checkpoint (121 fields, including the curriculum stages and all reward constants) has the same value in the released checkpoint, and the checkpoint loads into the script's networks with strict key matching.

SHA-256 of `ctde_agent_marl_FGCS.pth`: `3d0df78d5291edb730bfb507568d2a9c0c5b0f03cf70842a14e329bc1abd6275`

## Reproducing the paper's results

All evaluation scripts load the released model, run the greedy policy (ε = 0) in headless mode, and seed `random`, NumPy and PyTorch at the start of every episode, so a rerun reproduces the result files in `results/`. `requirements.txt` includes the plotting and statistics packages the scripts need:

```bash
pip install -r requirements.txt
```

| Paper | Command | Output | Runtime* |
|---|---|---|---|
| Sec. 5.4, Fig. 7: per-class response times, cumulative delivery proportions | `python evaluation/fairness_eval.py` | `results/fairness_records.csv`, `results/fairness_by_class.json`, `figures/fairness_wait_by_class.png` | ~15 min |
| Sec. 5.6, Table 6: CEDA column of the baseline comparison (same episodes as Fig. 7) | `python evaluation/table_eval.py` | `results/table_ceda.json`, `results/table_ceda_episodes.csv` | ~10 min |
| Sec. 5.7, Supp. S2: cross-layer stress grid | `python evaluation/cross_layer.py` | `results/crosslayer_stress.json`, `figures/crosslayer_heatmap.png` | ~1.5 h |
| Sec. 5.8, Fig. 8: cross-layer awareness ablation | `python evaluation/ablation_eval.py` | `results/ablation_seeded.json` (+ paired statistics printed) | ~1.2 h |
| Fig. 8 plot | `python evaluation/ablation_figure.py` | `figures/ablation_figure.png` | seconds |
| Sec. 5.8 paired confidence intervals | `python evaluation/ablation_stats.py` | printed | seconds |
| Supp. S1: parameter counts and memory | `python evaluation/model_info.py` | printed | seconds |

\*On one NVIDIA RTX 4080 SUPER. `python evaluation/fairness_eval.py --records results/fairness_records.csv` and `python evaluation/ablation_figure.py` recompute statistics and figures from the saved files without simulating.

Seeds: the fairness, baseline-table and stress evaluations use seed 12345 + *i* for episode *i*; the ablation uses 1000 + *i*. Every ablation condition and every stress cell uses the same seeds, so conditions are compared on identical episodes.

The files in `results/` were produced with PyTorch 2.11 (CUDA 12.8) and NumPy 2.1 on the GPU above. Running on a CPU or with other library versions can change floating-point results slightly, which can flip near-tied greedy actions and alter individual episodes; summary statistics should agree closely but not necessarily to every digit.

Training-time quantities (the learning curves, and the inference and update latencies) are written by the training script to `training_metrics.json`; latency depends on the hardware.

## License

[MIT](LICENSE)
