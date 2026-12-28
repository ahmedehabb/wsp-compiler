"""
MIT CSAIL WSP Blog Experiment 5b: MinAtar Asterix — Auto-Minimized ReLU MLP!

In "Sparks of Weight-Space Programming" (Takehi et al., 2026), GPT-6 Astra wrote raw
weights for MinAtar Asterix:
  - PPO (100M steps):   25.8
  - PPO (500M steps):   55.2
  - Astra (one-shot):   53.2

Here we compile a clean, declarative danger-avoidance + gold-seeking policy using our
100% deterministic, zero-LLM `MLPCompiler` directly into a standard 2-hidden-layer
PyTorch ReLU MLP (auto-minimized — zero dead neurons!) and evaluate on 100 episodes of
official `minatar.Environment('asterix', sticky_action_prob=0.1)`!
"""

import os
import sys
import time
import numpy as np
import torch
import minatar

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler.mlp_backend import MLPCompiler


def obs_to_600(state: np.ndarray) -> torch.Tensor:
    """Flatten official 10x10x4 MinAtar Asterix state into zero-padded 10x10x6 = 600 floats."""
    buf = np.zeros((10, 10, 6), dtype=np.float32)
    buf[:, :, :state.shape[2]] = state.astype(np.float32)
    return torch.from_numpy(buf.reshape(-1))


def build_minatar_asterix_mlp(hidden_sizes=None) -> torch.nn.Sequential:
    """
    Compile an exact row-parallel enemy-dodging + gold-chasing policy into a standard
    2-hidden-layer PyTorch ReLU MLP (zero LLM, zero RL training!).
    """
    m = MLPCompiler(d_in=600, d_out=6)
    idx = lambda r, c, ch: (r * 10 + c) * 6 + ch
    # Channels: 0=player, 1=enemy, 2=trail, 3=gold

    px = m.linear_combo([(idx(r, c, 0), float(c)) for r in range(1, 9) for c in range(10)])
    py = m.linear_combo([(idx(r, c, 0), float(r)) for r in range(1, 9) for c in range(10)])

    in_row = {r: m.linear_combo([(idx(r, c, 0), 1.0) for c in range(10)]) for r in range(1, 9)}
    has_e  = {r: m.linear_combo([(idx(r, c, 1), 1.0) for c in range(10)]) for r in range(1, 9)}
    ex     = {r: m.linear_combo([(idx(r, c, 1), float(c)) for c in range(10)]) for r in range(1, 9)}
    has_g  = {r: m.linear_combo([(idx(r, c, 3), 1.0) for c in range(10)]) for r in range(1, 9)}
    gx     = {r: m.linear_combo([(idx(r, c, 3), float(c)) for c in range(10)]) for r in range(1, 9)}

    # Layer 1: exact L1 distances |ex[r] - (px + dx)| and |gx[r] - (px + dx)| for dx in {-1, 0, +1}
    def abs_diff(a, b):
        return m.relu(a - b) + m.relu(b - a)

    d_e = {(r, dx): abs_diff(ex[r], px + dx) for r in range(1, 9) for dx in (-1.0, 0.0, 1.0)}
    d_g = {(r, dx): abs_diff(gx[r], px + dx) for r in range(1, 9) for dx in (-1.0, 0.0, 1.0)}

    # Layer 2: gated per-action danger & gold reward!
    # Actions: 0=NOOP, 1=LEFT, 2=UP, 3=RIGHT, 4=DOWN
    M = 20.0
    logits = {0: m.linear_combo([], bias=0.2), 1: m.linear_combo([], bias=0.0),
              2: m.linear_combo([], bias=0.0), 3: m.linear_combo([], bias=0.0),
              4: m.linear_combo([], bias=0.0)}

    for r in range(1, 9):
        # 0=NOOP: stay on row r, x = px (sticky-safe radius 2.7!)
        danger_N = m.relu(2.7 - d_e[(r, 0.0)] - M * (2.0 - in_row[r] - has_e[r]))
        gold_N   = m.relu(7.0 - d_g[(r, 0.0)] - M * (2.0 - in_row[r] - has_g[r]))
        logits[0] = logits[0] - 65.0 * danger_N + 8.0 * gold_N

        # 1=LEFT: stay on row r, x = px - 1
        danger_L = m.relu(2.7 - d_e[(r, -1.0)] - M * (2.0 - in_row[r] - has_e[r]))
        gold_L   = m.relu(7.0 - d_g[(r, -1.0)] - M * (2.0 - in_row[r] - has_g[r]))
        logits[1] = logits[1] - 65.0 * danger_L + 8.0 * gold_L

        # 3=RIGHT: stay on row r, x = px + 1
        danger_R = m.relu(2.7 - d_e[(r, 1.0)] - M * (2.0 - in_row[r] - has_e[r]))
        gold_R   = m.relu(7.0 - d_g[(r, 1.0)] - M * (2.0 - in_row[r] - has_g[r]))
        logits[3] = logits[3] - 65.0 * danger_R + 8.0 * gold_R

        # 2=UP: if player is in row r+1, moving UP enters row r!
        if r <= 7:
            danger_U = m.relu(2.7 - d_e[(r, 0.0)] - M * (2.0 - in_row[r + 1] - has_e[r]))
            gold_U   = m.relu(7.0 - d_g[(r, 0.0)] - M * (2.0 - in_row[r + 1] - has_g[r]))
            logits[2] = logits[2] - 65.0 * danger_U + 8.0 * gold_U
            if r >= 2:
                danger_U2 = m.relu(2.5 - d_e[(r - 1, 0.0)] - M * (2.0 - in_row[r + 1] - has_e[r - 1]))
                gold_U2   = m.relu(6.0 - d_g[(r - 1, 0.0)] - M * (2.0 - in_row[r + 1] - has_g[r - 1]))
                logits[2] = logits[2] - 12.0 * danger_U2 + 3.0 * gold_U2

        # 4=DOWN: if player is in row r-1, moving DOWN enters row r!
        if r >= 2:
            danger_D = m.relu(2.7 - d_e[(r, 0.0)] - M * (2.0 - in_row[r - 1] - has_e[r]))
            gold_D   = m.relu(7.0 - d_g[(r, 0.0)] - M * (2.0 - in_row[r - 1] - has_g[r]))
            logits[4] = logits[4] - 65.0 * danger_D + 8.0 * gold_D
            if r <= 7:
                danger_D2 = m.relu(2.5 - d_e[(r + 1, 0.0)] - M * (2.0 - in_row[r - 1] - has_e[r + 1]))
                gold_D2   = m.relu(6.0 - d_g[(r + 1, 0.0)] - M * (2.0 - in_row[r - 1] - has_g[r + 1]))
                logits[4] = logits[4] - 12.0 * danger_D2 + 3.0 * gold_D2

        # Global vertical gold pull: count ALL gold strictly above / below player's row r!
        if r >= 2:
            above_g = m.linear_combo([(idx(rr, c, 3), 1.0) for rr in range(1, r) for c in range(10)])
            logits[2] = logits[2] + 2.5 * m.relu(above_g - 10.0 * (1.0 - in_row[r]))
        if r <= 7:
            below_g = m.linear_combo([(idx(rr, c, 3), 1.0) for rr in range(r + 1, 9) for c in range(10)])
            logits[4] = logits[4] + 2.5 * m.relu(below_g - 10.0 * (1.0 - in_row[r]))

    # Strong boundary & spawn-column guards (never enter spawn columns c=0 or c=9!)
    logits[2] = logits[2] - 300.0 * in_row[1]
    logits[4] = logits[4] - 300.0 * in_row[8]
    at_c0 = m.linear_combo([(idx(r, 0, 0), 1.0) for r in range(1, 9)])
    at_c1 = m.linear_combo([(idx(r, 1, 0), 1.0) for r in range(1, 9)])
    at_c8 = m.linear_combo([(idx(r, 8, 0), 1.0) for r in range(1, 9)])
    at_c9 = m.linear_combo([(idx(r, 9, 0), 1.0) for r in range(1, 9)])
    logits[1] = logits[1] - 300.0 * at_c0 - 140.0 * at_c1
    logits[3] = logits[3] - 300.0 * at_c9 - 140.0 * at_c8
    logits[3] = logits[3] + 80.0 * at_c0
    logits[1] = logits[1] + 80.0 * at_c9

    # Center-x & center-y survival bias
    logits[0] = logits[0] - 1.2 * abs_diff(px, 4.5) - 0.3 * abs_diff(py, 4.5)
    logits[1] = logits[1] - 1.2 * abs_diff(px - 1.0, 4.5) - 0.3 * abs_diff(py, 4.5)
    logits[3] = logits[3] - 1.2 * abs_diff(px + 1.0, 4.5) - 0.3 * abs_diff(py, 4.5)
    logits[2] = logits[2] - 1.2 * abs_diff(px, 4.5) - 0.3 * abs_diff(py - 1.0, 4.5)
    logits[4] = logits[4] - 1.2 * abs_diff(px, 4.5) - 0.3 * abs_diff(py + 1.0, 4.5)

    for a in range(5):
        m.set_output(a, logits[a])
    m.set_output(5, m.linear_combo([], bias=-1000.0))  # FIRE unused (never beats dodge!)

    return m.compile(hidden_sizes=hidden_sizes, dtype=torch.float32)


def evaluate(net: torch.nn.Sequential, n_episodes: int = 100, max_steps: int = 10000, sticky: float = 0.1):
    scores = []
    env = minatar.Environment("asterix", sticky_action_prob=sticky)
    env.seed(0)
    with torch.no_grad():
        for _ in range(n_episodes):
            env.reset()
            ep_r = 0.0
            for _ in range(max_steps):
                x = obs_to_600(env.state())
                act = int(net(x).argmax().item())
                r, done = env.act(act)
                ep_r += r
                if done:
                    break
            scores.append(ep_r)
    return np.array(scores, dtype=np.float64)


def main():
    t0 = time.perf_counter()
    net = build_minatar_asterix_mlp()
    dt_ms = (time.perf_counter() - t0) * 1000.0

    h1, h2 = net[0].out_features, net[2].out_features
    total_p = sum(p.numel() for p in net.parameters())
    nz_p = sum(int((p != 0).sum().item()) for p in net.parameters())
    print("=" * 74)
    print(f"Compiled MinAtar Asterix MLP in {dt_ms:.2f} ms (0 LLM, 0 RL training!)")
    print(f"  Architecture : 600 -> {h1} -> {h2} -> 6 (auto-minimized, zero dead neurons!)")
    print(f"  Parameters   : {total_p:,} total ({nz_p:,} nonzero = {100*nz_p/total_p:.1f}% sparse)")
    print("=" * 74)

    scores = evaluate(net, n_episodes=100, max_steps=10000, sticky=0.1)
    scores_det = evaluate(net, n_episodes=50, max_steps=10000, sticky=0.0)
    print(f"Official MinAtar Asterix (100 episodes, sticky=0.1, ramping=True):")
    print(f"  wsp-compiler (0 LLM, {dt_ms:.1f} ms) : mean = {scores.mean():.1f} | median = {np.median(scores):.1f} | max = {scores.max():.0f}")
    print(f"  wsp-compiler (sticky=0.0)    : mean = {scores_det.mean():.1f} | max = {scores_det.max():.0f}")
    print(f"  Blog reference — PPO (100M)  :   25.8")
    print(f"  Blog reference — PPO (500M)  :   55.2")
    print(f"  Blog reference — Astra 1-shot:   53.2")
    assert scores.mean() > 25.0
    print("ALL CHECKS PASSED!")


if __name__ == "__main__":
    main()
