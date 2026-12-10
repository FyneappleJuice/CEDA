"""Parameter counts and memory of the released model (paper Supplementary S1).

    python evaluation/model_info.py

Prints the trainable parameters of the shared policy network and of the QMIX
mixer and the memory of those parameter tensors (the figures reported in the
paper), the size of the full state dicts (which also hold non-trainable
buffers), and the training-progress counters stored in the checkpoint.
"""
import torch

from _common import MODEL_PATH, load_agent, model_sha256


def tensor_stats(state_dict):
    n = sum(t.numel() for t in state_dict.values())
    b = sum(t.numel() * t.element_size() for t in state_dict.values())
    return n, b


def main():
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    print(f"model     {MODEL_PATH}")
    print(f"sha256    {model_sha256()}")
    print(f"version   {ckpt.get('model_version')}")
    agent = load_agent(device="cpu")
    print("trainable parameters (as reported in the paper):")
    total_n = total_b = 0
    for name, module in (("policy network", agent.policy_net),
                         ("mixer", agent.mixer)):
        params = [p for p in module.parameters() if p.requires_grad]
        n = sum(p.numel() for p in params)
        b = sum(p.numel() * p.element_size() for p in params)
        total_n += n
        total_b += b
        print(f"  {name:16s} {n:>10,}  {b / 2**20:6.2f} MiB")
    print(f"  {'total':16s} {total_n:>10,}  {total_b / 2**20:6.2f} MiB "
          f"({total_b / 1e6:.2f} MB)")
    print("state dicts (parameters + buffers):")
    total_n = total_b = 0
    for key in ("policy_state_dict", "mixer_state_dict"):
        n, b = tensor_stats(ckpt[key])
        total_n += n
        total_b += b
        print(f"  {key:16s} {n:>10,}  {b / 2**20:6.2f} MiB")
    print(f"  {'total':16s} {total_n:>10,}  {total_b / 2**20:6.2f} MiB")
    print(f"global_step       {ckpt.get('global_step'):,}")
    print(f"learner_steps     {ckpt.get('learner_steps'):,}")
    state = ckpt.get("curriculum_state", {})
    if "stage_episode_counts" in state:
        counts = state["stage_episode_counts"]
        print(f"episodes per curriculum stage {counts}  (total {sum(counts):,})")


if __name__ == "__main__":
    main()
