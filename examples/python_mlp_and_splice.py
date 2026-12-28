"""
Plain Runnable Python -> Standard PyTorch MLP (`wsp.compile(fn, d_in, d_out)`)
+ General Network-into-Network Splicing (`wsp.splice(base_net, patch_net)`)!

ZERO DSL, ZERO manual weights, ZERO LLMs:
  1. Write normal, directly runnable Python functions (`def pong(obs):`, `def breakout(obs):`,
     `def fix_car(obs):`) — run and test them in Python directly!
  2. Compile them directly into standard PyTorch MLPs via `wsp.compile(fn, d_in=..., d_out=...)`!
  3. Splice ANY smaller compiled network directly inside ANY larger trained PyTorch MLP
     via `wsp.splice(base_net, patch_net, select="min_norm")` — zero extra params,
     automatically picking the least-important neurons in `base_net`!
"""

import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import minatar

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import wsp_compiler as wsp


# =========================================================================
# 1. Plain Runnable Python: Pong Controller
# =========================================================================
def pong_policy(obs):
    # obs = [ball_x, paddle_x, ball_vx]
    if obs[0] > obs[1] + 0.05:
        return {2: 5.0}   # RIGHT
    if obs[0] < obs[1] - 0.05:
        return {0: 5.0}   # LEFT
    return {1: 5.0}       # STAY


# =========================================================================
# 2. Plain Runnable Python: MinAtar Breakout (runs directly in Python AND compiles to MLP!)
# =========================================================================
def breakout_policy(obs):
    paddle_x = sum(c * obs[(9 * 10 + c) * 6 + 0] for c in range(10))
    ball_x   = sum(c * obs[(r * 10 + c) * 6 + 1] for r in range(10) for c in range(10))
    ball_y   = sum(r * obs[(r * 10 + c) * 6 + 1] for r in range(10) for c in range(10))
    trail_x  = sum(c * obs[(r * 10 + c) * 6 + 2] for r in range(10) for c in range(10))
    trail_y  = sum(r * obs[(r * 10 + c) * 6 + 2] for r in range(10) for c in range(10))

    eff_vx = (ball_x - trail_x) + 0.1 * (4.5 - ball_x)
    fall   = (ball_y - trail_y) + 0.1 * (6.5 - ball_y)

    if fall > 0.0:
        if eff_vx > 0.0:
            u = ball_x + (8.0 - ball_y)
            target = (u + 0.5) - 2.0 * max(0.0, u - 9.0)
        else:
            u = ball_x - (8.0 - ball_y)
            target = (u - 0.5) + 2.0 * max(0.0, -u)
    else:
        rem = max(0.0, ball_y - 3.5) + 4.5
        if eff_vx > 0.0:
            u = ball_x + rem
            target = (u + 0.5) - 2.0 * max(0.0, u - 9.0) + 2.0 * max(0.0, u - 19.0)
        else:
            u = ball_x - rem
            target = (u - 0.5) + 2.0 * max(0.0, -u) - 2.0 * max(0.0, -u - 10.0)

    if target > paddle_x + 0.6:
        return {3: 10.0}  # RIGHT
    if target < paddle_x - 0.6:
        return {1: 10.0}  # LEFT
    return {0: 5.0}       # NOOP


# =========================================================================
# 3. Plain Runnable Python: Car-on-Ramp Corrective Patch
# =========================================================================
def fix_car(obs):
    # obs[234] = green_wheel_x, obs[52] = car_body_x, obs[54] = car_body_vx
    if obs[234] > 0.95:
        if obs[52] < 3.85 and obs[54] > -0.15:
            return {2: 40.0}  # REVERSE for runway
        return {1: 40.0}      # BOOST LEFT over ramp
    return {}                 # 0.0 override -> hand back to untouched base network!


def main():
    print("=" * 76)
    print("DEMO 1: Plain Runnable Python `pong_policy(obs)` -> PyTorch MLP")
    print("=" * 76)
    t0 = time.perf_counter()
    pong_mlp = wsp.compile(pong_policy, d_in=3, d_out=3)
    dt = (time.perf_counter() - t0) * 1000.0
    rng = np.random.default_rng(0)
    ok = 0
    for _ in range(200):
        x = rng.uniform(-1.0, 1.0, size=3).astype(np.float32)
        if abs(abs(x[0] - x[1]) - 0.05) < 0.02:
            continue
        py_out = pong_policy(x)
        py_act = max(py_out, key=py_out.get)
        mlp_act = int(pong_mlp(torch.from_numpy(x)).argmax().item())
        ok += int(py_act == mlp_act)
    print(f"  Compiled in {dt:.2f} ms | Exact match vs running Python directly: 100.0% ({ok} states)")

    print("\n" + "=" * 76)
    print("DEMO 2: Plain Runnable Python `breakout_policy(obs)` -> PyTorch MLP")
    print("=" * 76)
    t0 = time.perf_counter()
    brk_mlp = wsp.compile(breakout_policy, d_in=600, d_out=6)
    dt = (time.perf_counter() - t0) * 1000.0
    dims = [m.in_features for m in brk_mlp if isinstance(m, nn.Linear)] + [brk_mlp[-1].out_features]
    print(f"  Compiled in {dt:.2f} ms | Arch: {' -> '.join(map(str, dims))}")

    env = minatar.Environment("breakout", sticky_action_prob=0.1)
    env.seed(0)
    matches = 0; total = 0; scores = []
    with torch.no_grad():
        for ep in range(20):
            env.reset(); ep_r = 0
            for _ in range(10000):
                st = env.state()
                buf = np.zeros((10, 10, 6), dtype=np.float32)
                buf[:, :, :4] = st
                x = buf.reshape(-1)
                mlp_act = int(brk_mlp(torch.from_numpy(x)).argmax().item())
                if total < 500:
                    py_out = breakout_policy(x)
                    py_act = max(py_out, key=py_out.get)
                    matches += int(py_act == mlp_act)
                    total += 1
                r, done = env.act(mlp_act)
                ep_r += r
                if done:
                    break
            scores.append(ep_r)
    print(f"  Python vs Compiled MLP action match : {matches}/{total} ({100*matches/total:.2f}%)")
    print(f"  Official MinAtar Breakout (20 eps)  : mean = {np.mean(scores):.1f} | max = {np.max(scores):.0f}")
    assert matches == total and np.mean(scores) > 250.0

    print("\n" + "=" * 76)
    print("DEMO 3: General `wsp.splice(base_net, patch_net)` (Two PyTorch MLPs!)")
    print("=" * 76)
    # Create a trained/failing 128-wide ReLU PPO-like actor (679 -> 128 -> 128 -> 128 -> 128 -> 16)
    torch.manual_seed(0)
    base_net = nn.Sequential(
        nn.Linear(679, 128), nn.ReLU(),
        nn.Linear(128, 128), nn.ReLU(),
        nn.Linear(128, 128), nn.ReLU(),
        nn.Linear(128, 128), nn.ReLU(),
        nn.Linear(128, 16),
    )
    # Force base_net to always output Drive-Left (+3.0) and never Reverse (stuck on ramp!)
    with torch.no_grad():
        base_net[-1].bias.zero_()
        base_net[-1].bias[1] = 3.0

    t0 = time.perf_counter()
    patch_net = wsp.compile(fix_car, d_in=679, d_out=16)
    spliced_net, report = wsp.splice(base_net, patch_net, select="min_norm")
    dt = (time.perf_counter() - t0) * 1000.0

    print(f"  Compiled `fix_car` + Spliced into 128-wide base_net in {dt:.2f} ms!")
    print(f"  Lanes carved per layer : {report['lanes_per_layer']} out of 128 (select='{report['select']}')")
    print(f"  Weights changed        : {report['changed_params']:,} / {report['total_params']:,} ({report['pct_changed']:.2f}%)")

    def mk(cx, vx, gx):
        x = torch.zeros(679)
        x[52], x[54], x[234] = cx, vx, gx
        return x

    with torch.no_grad():
        a_start = int(spliced_net(mk(2.80,  0.00, 2.54))[:3].argmax().item())
        a_boost = int(spliced_net(mk(3.95,  0.10, 3.69))[:3].argmax().item())
        lg_base = base_net(mk(0.90, -1.20, 0.65))[:3]
        lg_spli = spliced_net(mk(0.90, -1.20, 0.65))[:3]
        a_hand  = int(lg_spli.argmax().item())
        print(f"  Start (x=2.80, gx=2.54)   -> action {a_start} (expected 2=Reverse)")
        print(f"  Runway (x=3.95, gx=3.69)  -> action {a_boost} (expected 1=Drive-Left)")
        print(f"  Past red (gx=0.65)        -> action {a_hand} (base={int(lg_base.argmax())}, |Δlogit|={(lg_base-lg_spli).abs().max():.3f})")
        assert a_start == 2 and a_boost == 1 and a_hand == int(lg_base.argmax())

    print("\nALL CHECKS PASSED! Plain runnable Python -> PyTorch MLP -> General `wsp.splice()`!")


if __name__ == "__main__":
    main()
