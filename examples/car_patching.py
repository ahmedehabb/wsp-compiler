"""
Surgical Weight-Space Patching Demo (Takehi et al., 2026):
  1. Repair a broken lane-keeping car controller by injecting 2 ReLU neurons (zero retraining).
  2. Suppress an undesired output direction via exact rank-1 weight projection.
"""

import os
import sys
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import FeedforwardPolicy, patch_mlp_add_rule, patch_linear_suppress_direction


def main():
    pol = FeedforwardPolicy(name="broken_car", actions=["LEFT", "STRAIGHT", "RIGHT", "BRAKE"], sharpness=500.0)
    x = pol.input("lane_offset")
    _dist = pol.input("obstacle_dist")
    pol.default_action("STRAIGHT", bias=1.0)
    pol.add_rule(x >= 0.1, action="LEFT", score=5.0)
    pol.add_rule(x <= -0.1, action="RIGHT", score=5.0)
    broken_mlp = pol.compile(dtype=torch.float32)

    safe_states = torch.tensor([[0.0, 0.8], [0.5, 0.9], [-0.5, 0.7]])
    danger_states = torch.tensor([[0.0, 0.1], [0.5, 0.05], [-0.5, 0.15]])

    print("Before patch — safe:  ", broken_mlp(safe_states).argmax(-1).tolist())
    print("Before patch — danger:", broken_mlp(danger_states).argmax(-1).tolist())

    fixed_mlp = patch_mlp_add_rule(
        broken_mlp,
        w_cond=[0.0, -1.0],
        b_cond=0.2,
        delta_logits=[0.0, 0.0, 0.0, 20.0],
        sharpness=500.0,
    )
    safe_after = fixed_mlp(safe_states).argmax(-1).tolist()
    danger_after = fixed_mlp(danger_states).argmax(-1).tolist()
    print("After patch  — safe:  ", safe_after)
    print("After patch  — danger:", danger_after)
    assert safe_after == [1, 0, 2] and danger_after == [3, 3, 3]

    lin = nn.Linear(16, 16)
    bad_dir = torch.randn(16)
    bad_dir = bad_dir / bad_dir.norm()
    x_test = torch.randn(32, 16)
    before = (lin(x_test) @ bad_dir).abs().max().item()
    patch_linear_suppress_direction(lin, bad_dir, strength=1.0)
    after = (lin(x_test) @ bad_dir).abs().max().item()
    print(f"Rank-1 direction suppression: {before:.4f} -> {after:.2e}")
    assert after < 1e-5


if __name__ == "__main__":
    main()
