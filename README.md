# CEDA-FGCS

Multi-agent reinforcement learning for emergency drone dispatch. Five drones share a 100×100 grid world and must reach patients of varying severity before their survival odds decay, while managing battery, avoiding obstacles, and coping with wind and low-signal hazard zones.

Training uses **centralized training with decentralized execution (CTDE)**: each drone acts from its own local observation through a shared Q-network, while a QMIX-style mixer with a central state encoder learns the joint value during training.

## Highlights

- **Environment**: 100×100 grid, 800 obstacles, 5 drones, up to 50 patients (3 severity levels, stochastic survival decay), periodic patient spawns, wind zones (extra battery drain, 15% move failure) and low-signal zones (50% action failure).
- **Actions**: north, south, west, east, hover, land.
- **Agent network**: entity set transformers over drones and patients, action–entity cross-attention, and a local 21×21 grid view.
- **Learning**: QMIX mixer, prioritized replay, 5-step returns, target networks, curriculum learning, and periodic greedy (ε = 0) evaluation.
- **Engineering**: headless mode for servers, batched multi-environment rollouts, CUDA BF16 mixed precision, and resumable checkpoints.

## Repository structure

```
CEDA/
├── train.py                  # Command-line entry point
├── ceda/
│   ├── config.py             # All constants: grid, hazards, rewards, hyperparameters, curriculum stages
│   ├── environment.py        # Grid-world dispatch environment (drones, patients, wind / low-signal zones)
│   ├── networks.py           # Entity transformers, shared local Q-network, central encoder, QMIX mixer
│   ├── replay.py             # Prioritized joint replay buffer (sum tree)
│   ├── agent.py              # CTDE agent: action selection, TD updates, target networks
│   ├── curriculum.py         # Epsilon schedules and curriculum manager
│   ├── evaluation.py         # Greedy (ε = 0) policy evaluation
│   ├── metrics.py            # Per-episode tracking and metric export
│   ├── training.py           # Main training loop
│   └── utils.py              # Device selection, memory measurement
├── models/
│   └── ctde_agent_marl_FGCS.pth   # Trained model
└── requirements.txt
```

To change the environment or hyperparameters, edit `ceda/config.py`.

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
python train.py --smoke-test --headless
```

Full training (12,000 episodes by default):

```bash
python train.py --headless --output-dir runs/exp1
```

Leave out `--headless` to watch the simulation in a Pygame window.

Resume from a checkpoint:

```bash
python train.py --headless --output-dir runs/exp1 --resume runs/exp1/checkpoint_ep250.pt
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

ckpt = torch.load("models/ctde_agent_marl_FGCS.pth", map_location="cpu", weights_only=False)
print(ckpt["model_version"], ckpt["num_agents"], ckpt["grid_size"])
from ceda.config import ACTION_DIM
from ceda.networks import SharedLocalQNetwork, QMixer

policy = SharedLocalQNetwork(ACTION_DIM)
policy.load_state_dict(ckpt["policy_state_dict"])
mixer = QMixer()
mixer.load_state_dict(ckpt["mixer_state_dict"])
```

## License

[MIT](LICENSE)
