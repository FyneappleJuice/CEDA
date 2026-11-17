"""Train the CEDA-FGCS CTDE agent.

Run `python train.py --help` for options.
"""
import argparse
import os
import sys

# Windows consoles/pipes default to cp1252, which cannot print symbols such as "ε".
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from ceda import config
from ceda.training import train


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the CEDA-FGCS CTDE agent."
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Disable Pygame display and rendering for cloud training."
    )
    parser.add_argument(
        "--output-dir",
        default=os.environ.get("CEDA_OUTPUT_DIR", "."),
        help="Directory for training JSON and model files."
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=config.NUM_EPISODES,
        help=f"Training episodes; default: {config.NUM_EPISODES}."
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=config.MAX_STEPS,
        help=f"Maximum steps per episode; default: {config.MAX_STEPS}."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Random seed; default: 7."
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=250,
        help="Save metrics and a model/optimizer checkpoint every N episodes."
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="auto, cpu, or a CUDA device such as cuda:0."
    )
    parser.add_argument(
        "--fast-math",
        action="store_true",
        help="Enable NVIDIA TF32 math for faster FP32 training."
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable default CUDA BF16 mixed-precision training."
    )
    parser.add_argument(
        "--profile-memory",
        action="store_true",
        help="Enable tracemalloc for diagnostic runs; it slows long training."
    )
    parser.add_argument(
        "--evaluation-every",
        type=int,
        default=config.EVALUATION_EVERY_EPISODES,
        help=(
            "Run isolated epsilon-zero evaluation every N training episodes; "
            f"default: {config.EVALUATION_EVERY_EPISODES}. Use 0 to disable."
        )
    )
    parser.add_argument(
        "--evaluation-episodes",
        type=int,
        default=config.EVALUATION_EPISODES,
        help=(
            "Number of fixed-seed greedy episodes per evaluation; "
            f"default: {config.EVALUATION_EPISODES}."
        )
    )
    parser.add_argument(
        "--rollout-workers",
        type=int,
        default=config.ROLLOUT_WORKERS,
        help=(
            "Independent environments collected with batched policy inference; "
            f"default: {config.ROLLOUT_WORKERS}. Use 1 for the legacy serial path."
        )
    )
    parser.add_argument(
        "--resume",
        default=None,
        help=(
            "Resume policy, mixer, targets, optimizer, curriculum, and global "
            "step from a matching current-model checkpoint. Replay is rebuilt "
            "after restart."
        )
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run two short episodes to verify the environment and GPU."
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.smoke_test:
        # Tiny replay/batch settings so two short episodes exercise every path.
        config.BATCH_SIZE = 8
        config.BUFFER_CAPACITY = 128
        config.REPLAY_WARMUP = 8
        config.TARGET_UPDATE_STEPS = 4
        config.EVALUATION_EVERY_EPISODES = 1
        config.EVALUATION_EPISODES = 2
    train(
        headless=args.headless or config.HEADLESS_MODE,
        output_dir=args.output_dir,
        episodes=2 if args.smoke_test else args.episodes,
        max_steps=min(args.max_steps, 100) if args.smoke_test else args.max_steps,
        seed=args.seed,
        checkpoint_every=1 if args.smoke_test else args.checkpoint_every,
        device_name=args.device,
        fast_math=args.fast_math,
        mixed_precision=not args.no_amp,
        profile_memory=args.profile_memory,
        evaluation_every=(
            config.EVALUATION_EVERY_EPISODES
            if args.smoke_test else args.evaluation_every
        ),
        evaluation_episodes=(
            config.EVALUATION_EPISODES
            if args.smoke_test else args.evaluation_episodes
        ),
        rollout_workers=(
            min(2, args.rollout_workers)
            if args.smoke_test else args.rollout_workers
        ),
        resume_checkpoint=args.resume,
    )


if __name__ == "__main__":
    main()
