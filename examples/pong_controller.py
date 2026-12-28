"""
Continuous-Input Pong Paddle Controller compiled into a standard 2-layer PyTorch ReLU MLP.
"""

import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import FeedforwardPolicy


def build_pong_mlp():
    pol = FeedforwardPolicy(name="pong_paddle", actions=["LEFT", "STAY", "RIGHT"], sharpness=500.0)
    ball_x = pol.input("ball_x")
    paddle_x = pol.input("paddle_x")
    ball_vx = pol.input("ball_vx")

    target = ball_x + 0.2 * ball_vx
    pol.default_action("STAY", bias=1.0)
    pol.add_rule((target - paddle_x) >= 0.05, action="RIGHT", score=5.0)
    pol.add_rule((paddle_x - target) >= 0.05, action="LEFT", score=5.0)
    return pol, pol.compile(dtype=torch.float32)


def main():
    pol, mlp = build_pong_mlp()
    n_params = sum(p.numel() for p in mlp.parameters())

    torch.manual_seed(0)
    X = torch.empty(1000, 3).uniform_(-1.0, 1.0)
    diff = (X[:, 0] + 0.2 * X[:, 2]) - X[:, 1]
    mask = ((diff - 0.05).abs() > 0.005) & ((diff + 0.05).abs() > 0.005)
    X, diff = X[mask], diff[mask]
    expected = torch.where(diff >= 0.05, 2, torch.where(diff <= -0.05, 0, 1))
    acc = (mlp(X).argmax(dim=-1) == expected).float().mean().item() * 100.0
    print(f"Compiled '{pol.name}' ({n_params} params) | Accuracy on {len(X)} continuous states: {acc:.2f}%")


if __name__ == "__main__":
    main()
