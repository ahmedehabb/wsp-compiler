"""
MIT CSAIL WSP Blog Experiment 5c: MinAtar Seaquest — Auto-Minimized ReLU MLP!

In "Sparks of Weight-Space Programming" (Takehi et al., 2026), GPT-6 Astra wrote raw
weights for MinAtar Seaquest:
  - PPO (100M steps):    5.6
  - Astra (one-shot):   53.1
  - PPO (500M steps):   88.9

Here we compile a clean, declarative Seaquest policy (enemy/bullet dodging + spawn-wall
buffer + sticky-safe vertical-neighbor margin + torpedo firing + diver rescue + oxygen
surfacing) using our 100% deterministic, zero-LLM `MLPCompiler` into an auto-minimized
standard PyTorch ReLU MLP, and evaluate on 100 episodes of official
`minatar.Environment('seaquest', sticky_action_prob=0.1)`!
"""

import os
import sys
import time
import numpy as np
import torch
import minatar

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler.mlp_backend import MLPCompiler


def obs_to_1000(state: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(state.astype(np.float32).reshape(-1))


def build_minatar_seaquest_mlp(hidden_sizes=None) -> torch.nn.Sequential:
    """
    Compile a complete Seaquest policy (dodge + spawn-column buffer + shoot + rescue divers
    + oxygen surfacing) into an auto-minimized standard PyTorch ReLU MLP (0 LLM, 0 RL!).
    """
    m = MLPCompiler(d_in=1000, d_out=6)
    idx = lambda r, c, ch: (r * 10 + c) * 10 + ch
    # Channels: 0=sub_front, 1=sub_back, 2=f_bullet, 3=trail, 4=e_bullet,
    #           5=e_fish, 6=e_sub, 7=oxygen_gauge, 8=diver_gauge, 9=diver

    px = m.linear_combo([(idx(r, c, 0), float(c)) for r in range(9) for c in range(10)])
    bx = m.linear_combo([(idx(r, c, 1), float(c)) for r in range(9) for c in range(10)])
    facing_r = m.step(px - bx, sharpness=5.0)
    facing_l = 1.0 - facing_r

    oxy = m.linear_combo([(idx(9, c, 7), 1.0) for c in range(10)])
    div_cnt = m.linear_combo([(idx(9, c, 8), 1.0) for c in range(10)])
    has_div = m.step(div_cnt - 0.5, sharpness=5.0)
    full_div = m.step(div_cnt - 5.5, sharpness=5.0)
    low_oxy = m.step(3.5 - oxy, sharpness=5.0)
    need_surface = m.relu(low_oxy + has_div - 1.0) + full_div

    in_row = {r: m.linear_combo([(idx(r, c, 0), 1.0) for c in range(10)]) for r in range(9)}

    def abs_diff(a, b):
        return m.relu(a - b) + m.relu(b - a)

    # Actions: 0=NOOP, 1=LEFT, 2=UP, 3=RIGHT, 4=DOWN, 5=FIRE
    logits = {a: m.linear_combo([], bias=0.0) for a in range(6)}
    logits[0] = m.linear_combo([], bias=2.5)
    logits[5] = m.linear_combo([], bias=3.0)

    M = 20.0
    for r in range(1, 9):
        if r <= 7:
            e_up = m.linear_combo([(idx(r, c, ch), 1.0) for c in range(10) for ch in (5, 6)])
            d_up = m.linear_combo([(idx(r, c, 9), 1.0) for c in range(2, 8)])
            logits[2] = logits[2] + 5.5 * m.relu(e_up - M * (1.0 - in_row[r + 1]))
            logits[2] = logits[2] + 15.0 * m.relu(d_up - M * (1.0 - in_row[r + 1]))
        if r >= 2:
            e_dn = m.linear_combo([(idx(r, c, ch), 1.0) for c in range(10) for ch in (5, 6)])
            d_dn = m.linear_combo([(idx(r, c, 9), 1.0) for c in range(2, 8)])
            logits[4] = logits[4] + 5.5 * m.relu(e_dn - M * (1.0 - in_row[r - 1]))
            logits[4] = logits[4] + 15.0 * m.relu(d_dn - M * (1.0 - in_row[r - 1]))
        if r >= 2:
            d_above = m.linear_combo([(idx(rr, c, 9), 1.0) for rr in range(1, r) for c in range(2, 8)])
            logits[2] = logits[2] + 5.0 * m.relu(d_above - M * (1.0 - in_row[r]))
        if r <= 7:
            d_below = m.linear_combo([(idx(rr, c, 9), 1.0) for rr in range(r + 1, 9) for c in range(2, 8)])
            logits[4] = logits[4] + 5.0 * m.relu(d_below - M * (1.0 - in_row[r]))

    for r in range(1, 9):
        for c in range(10):
            at_rc = m.input_var(idx(r, c, 0))

            def haz_at(nr, nc):
                terms = []
                if 1 <= nr <= 8:
                    for dc in (-2, -1, 0, 1, 2):
                        cc = nc + dc
                        if 0 <= cc <= 9:
                            ad = abs(dc)
                            bw = 6.0 if ad == 0 else (4.2 if ad == 1 else 1.8)
                            terms.append((idx(nr, cc, 4), bw))  # enemy bullet (fast, unshootable)
                            ew = 5.0 if ad == 0 else (3.2 if ad == 1 else 0.9)
                            terms.append((idx(nr, cc, 5), ew))  # enemy fish
                            terms.append((idx(nr, cc, 6), ew))  # enemy sub
                    # Sticky-safe vertical-neighbor margin (avoid sitting right above/below enemy!)
                    for dr in (-1, 1):
                        rr = nr + dr
                        if 1 <= rr <= 8:
                            for dc in (-1, 0, 1):
                                cc = nc + dc
                                if 0 <= cc <= 9:
                                    vw = 1.1 if dc == 0 else 0.35
                                    terms.append((idx(rr, cc, 4), vw * 1.4))
                                    terms.append((idx(rr, cc, 5), vw))
                                    terms.append((idx(rr, cc, 6), vw))
                return m.linear_combo(terms)

            h_N = haz_at(r, c)
            h_L = haz_at(r, max(0, c - 1))
            h_R = haz_at(r, min(9, c + 1))
            h_U = haz_at(r - 1, c) if r >= 2 else m.linear_combo([])
            h_D = haz_at(r + 1, c) if r <= 7 else m.linear_combo([])

            logits[0] = logits[0] - 48.0 * m.relu(h_N - M * (1.0 - at_rc))
            logits[5] = logits[5] - 48.0 * m.relu(h_N - M * (1.0 - at_rc))
            logits[1] = logits[1] - 48.0 * m.relu(h_L - M * (1.0 - at_rc))
            logits[3] = logits[3] - 48.0 * m.relu(h_R - M * (1.0 - at_rc))
            if r >= 2:
                logits[2] = logits[2] - 48.0 * m.relu(h_U - M * (1.0 - at_rc))
            if r <= 7:
                logits[4] = logits[4] - 48.0 * m.relu(h_D - M * (1.0 - at_rc))

            e_right = m.linear_combo([(idx(r, cc, ch), 1.0) for cc in range(c + 1, 10) for ch in (5, 6)])
            e_left  = m.linear_combo([(idx(r, cc, ch), 1.0) for cc in range(0, c) for ch in (5, 6)])
            if c < 9:
                logits[5] = logits[5] + 36.0 * m.relu(e_right - M * (2.0 - at_rc - facing_r))
                logits[3] = logits[3] + 22.0 * m.relu(e_right - M * (2.0 - at_rc - facing_l))
            if c > 0:
                logits[5] = logits[5] + 36.0 * m.relu(e_left  - M * (2.0 - at_rc - facing_l))
                logits[1] = logits[1] + 22.0 * m.relu(e_left  - M * (2.0 - at_rc - facing_r))

            d_right = m.linear_combo([(idx(r, cc, 9), 1.0) for cc in range(c + 1, 8)])
            d_left  = m.linear_combo([(idx(r, cc, 9), 1.0) for cc in range(2, c)])
            if c < 7:
                logits[3] = logits[3] + 18.0 * m.relu(d_right - M * (1.0 - at_rc))
            if c > 2:
                logits[1] = logits[1] + 18.0 * m.relu(d_left  - M * (1.0 - at_rc))

    # 2-column sticky-safe buffer from spawn walls c=0 and c=9!
    at_c0 = m.linear_combo([(idx(r, 0, 0), 1.0) for r in range(9)])
    at_c1 = m.linear_combo([(idx(r, 1, 0), 1.0) for r in range(9)])
    at_c2 = m.linear_combo([(idx(r, 2, 0), 1.0) for r in range(9)])
    at_c7 = m.linear_combo([(idx(r, 7, 0), 1.0) for r in range(9)])
    at_c8 = m.linear_combo([(idx(r, 8, 0), 1.0) for r in range(9)])
    at_c9 = m.linear_combo([(idx(r, 9, 0), 1.0) for r in range(9)])
    logits[1] = logits[1] - 300.0 * at_c0 - 200.0 * at_c1 - 45.0 * at_c2
    logits[3] = logits[3] - 300.0 * at_c9 - 200.0 * at_c8 - 45.0 * at_c7
    logits[3] = logits[3] + 120.0 * at_c0 + 35.0 * at_c1
    logits[1] = logits[1] + 120.0 * at_c9 + 35.0 * at_c8

    # Oxygen & Surfacing control (never linger on row 1 without divers!)
    logits[2] = logits[2] - 350.0 * m.relu(in_row[1] - need_surface)
    logits[4] = logits[4] + 40.0 * m.relu(in_row[1] - need_surface)
    logits[2] = logits[2] - 50.0 * m.relu(in_row[2] - need_surface)
    logits[2] = logits[2] + 60.0 * need_surface
    logits[4] = logits[4] + 95.0 * in_row[0]
    logits[2] = logits[2] - 250.0 * in_row[0]
    logits[4] = logits[4] - 250.0 * in_row[8]
    for c in range(10):
        at_0c = m.input_var(idx(0, c, 0))
        h_below = m.linear_combo([(idx(1, cc, ch), 2.5) for cc in range(max(0, c - 1), min(10, c + 2)) for ch in (4, 5, 6)])
        logits[4] = logits[4] - 85.0 * m.relu(h_below - M * (1.0 - at_0c))

    logits[0] = logits[0] - 1.2 * abs_diff(px, 4.5)
    logits[1] = logits[1] - 1.2 * abs_diff(px - 1.0, 4.5)
    logits[3] = logits[3] - 1.2 * abs_diff(px + 1.0, 4.5)

    for a in range(6):
        m.set_output(a, logits[a])

    return m.compile(hidden_sizes=hidden_sizes, dtype=torch.float32)


def evaluate(net: torch.nn.Sequential, n_episodes: int = 100, max_steps: int = 10000, sticky: float = 0.1):
    scores = []
    env = minatar.Environment("seaquest", sticky_action_prob=sticky)
    env.seed(0)
    with torch.no_grad():
        for _ in range(n_episodes):
            env.reset()
            ep_r = 0.0
            for _ in range(max_steps):
                x = obs_to_1000(env.state())
                act = int(net(x).argmax().item())
                r, done = env.act(act)
                ep_r += r
                if done:
                    break
            scores.append(ep_r)
    return np.array(scores, dtype=np.float64)


def main():
    t0 = time.perf_counter()
    net = build_minatar_seaquest_mlp()
    dt_ms = (time.perf_counter() - t0) * 1000.0

    dims = [m.in_features for m in net if isinstance(m, torch.nn.Linear)] + [net[-1].out_features]
    total_p = sum(p.numel() for p in net.parameters())
    nz_p = sum(int((p != 0).sum().item()) for p in net.parameters())
    print("=" * 74)
    print(f"Compiled MinAtar Seaquest MLP in {dt_ms:.2f} ms (0 LLM, 0 RL training!)")
    print(f"  Architecture : {' -> '.join(map(str, dims))} (auto-minimized!)")
    print(f"  Parameters   : {total_p:,} total ({nz_p:,} nonzero = {100*nz_p/total_p:.1f}% sparse)")
    print("=" * 74)

    scores = evaluate(net, n_episodes=100, max_steps=10000, sticky=0.1)
    scores_det = evaluate(net, n_episodes=30, max_steps=10000, sticky=0.0)
    print(f"Official MinAtar Seaquest (100 episodes, sticky=0.1, ramping=True):")
    print(f"  wsp-compiler (0 LLM, {dt_ms:.0f} ms) : mean = {scores.mean():.1f} | median = {np.median(scores):.1f} | max = {scores.max():.0f}")
    print(f"  wsp-compiler (sticky=0.0)    : mean = {scores_det.mean():.1f} | max = {scores_det.max():.0f}")
    print(f"  Blog reference — PPO (100M)  :    5.6")
    print(f"  Blog reference — Astra 1-shot:   53.1")
    print(f"  Blog reference — PPO (500M)  :   88.9")
    assert scores.mean() > 53.1
    print("ALL CHECKS PASSED!")


if __name__ == "__main__":
    main()
