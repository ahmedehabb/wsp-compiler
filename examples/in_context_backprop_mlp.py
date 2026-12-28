"""
Continuous / Analog Looped Transformer: In-Context BACKPROPAGATION for a 2-Layer ReLU MLP!
==========================================================================================
A FROZEN Looped Transformer (100% auto-compiled via `AnalogProgram`, ZERO training!)
whose forward pass literally executes **Full-Batch Backpropagation + SGD** to train a
2-Layer Nonlinear ReLU MLP (`2 -> 4 -> 1`, 17 weights) stored inside Token 0's activations —
solving **XOR** and **non-linearly separable 2D datasets** completely in-context!

Inner MLP architecture (17 weights living in Token 0's hidden state):
    z_k = u_{k,1} * x1 + u_{k,2} * x2 + c_k   (k = 0..3)
    a_k = ReLU(z_k)
    y_hat = sum_k v_k * a_k + d

1 Transformer Loop = 1 Full-Batch Epoch of Forward + Chain-Rule Backprop + SGD:
  - Layer 1: Attention broadcasts all 17 MLP weights from Token 0 -> all N data tokens;
             MLP computes hidden pre-activations `z_0..z_3`.
  - Layer 2: MLP computes forward `a_k = ReLU(z_k)` AND ReLU derivative mask `m_k = I[z_k > 0]`.
  - Layer 3: MLP computes output error `e = (sum_k v_k * a_k + d) - y`.
  - Layer 4: MLP computes output grads `g_vk = e * a_k`, `g_d = e`, and `ev_k = e * v_k`.
  - Layer 5: MLP applies ReLU chain-rule gate `delta_k = m_k * ev_k` (2 ReLUs each!).
  - Layer 6: MLP computes hidden grads `g_uk1 = delta_k * x1`, `g_uk2 = delta_k * x2`.
  - Layer 7: Attention averages all 17 gradients (`1/N` softmax) back to Token 0;
             MLP applies exact SGD: `theta <- theta - lr * mean(g_theta)`!
"""
from __future__ import annotations
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import wsp_compiler as wsp
from wsp_compiler import AnalogProgram, relu, clamp01, gate, run_analog_compiled


def build_in_context_backprop_mlp(H_inner: int = 4, lr: float = 0.25, bound: float = 10.0, n_knots: int = 24) -> dict:
    """Compile a 7-Layer, 2-Head Continuous Looped Transformer that runs exact Backprop+SGD for a 2->H->1 MLP!"""
    prog = AnalogProgram(name="in_context_backprop_mlp", bound=bound, n_knots=n_knots)

    c1 = prog.const_one()
    is_param = prog.input_float("is_param")
    is_data = prog.input_float("is_data")
    x1 = prog.input_float("x1")
    x2 = prog.input_float("x2")
    y = prog.input_float("y")

    # 17 Inner MLP weights (stored on Token 0, broadcast to data tokens each loop)
    u1 = [prog.float_state(f"u1_{k}") for k in range(H_inner)]
    u2 = [prog.float_state(f"u2_{k}") for k in range(H_inner)]
    c  = [prog.float_state(f"c_{k}")  for k in range(H_inner)]
    v  = [prog.float_state(f"v_{k}")  for k in range(H_inner)]
    d  = prog.float_state("d")

    # Per-data-token forward & backward activation scratch states
    z     = [prog.float_state(f"z_{k}")     for k in range(H_inner)]
    a     = [prog.float_state(f"a_{k}")     for k in range(H_inner)]
    mask  = [prog.float_state(f"m_{k}")     for k in range(H_inner)]
    err   = prog.float_state("err")
    ev    = [prog.float_state(f"ev_{k}")    for k in range(H_inner)]
    delta = [prog.float_state(f"del_{k}")   for k in range(H_inner)]

    # Per-data-token parameter gradients (17 total)
    g_u1 = [prog.float_state(f"gu1_{k}") for k in range(H_inner)]
    g_u2 = [prog.float_state(f"gu2_{k}") for k in range(H_inner)]
    g_c  = [prog.float_state(f"gc_{k}")  for k in range(H_inner)]
    g_v  = [prog.float_state(f"gv_{k}")  for k in range(H_inner)]
    g_d  = prog.float_state("gd")

    # =========================================================================
    # LAYER 1: Broadcast all 17 MLP weights -> Data Tokens + compute z_k = u1_k*x1 + u2_k*x2 + c_k
    # =========================================================================
    all_params = [*u1, *u2, *c, *v, d]
    bcast = prog.read_mean("bcast", query_mask=c1, key_mask=is_param, fields=all_params)
    bu1 = bcast[0:H_inner]
    bu2 = bcast[H_inner:2 * H_inner]
    bc  = bcast[2 * H_inner:3 * H_inner]
    bv  = bcast[3 * H_inner:4 * H_inner]
    bd  = bcast[4 * H_inner]

    # Latch broadcasted v_k and d on data tokens? Even simpler: keep a small copy or just latch v_k on Layer 1!
    v_loc = [prog.float_state(f"vloc_{k}") for k in range(H_inner)]
    d_loc = prog.float_state("dloc")
    for k in range(H_inner):
        prog.update(z[k], bu1[k] * x1 + bu2[k] * x2 + bc[k])
        prog.update(v_loc[k], bv[k])
    prog.update(d_loc, bd)

    # =========================================================================
    # LAYER 2: Hidden ReLU `a_k = ReLU(z_k)` + ReLU derivative `m_k = I[z_k > 0]`
    # =========================================================================
    prog.next_layer()
    for k in range(H_inner):
        prog.update(a[k], relu(z[k]))
        prog.update(mask[k], clamp01(20.0 * z[k] - 100.0 * is_param))

    # =========================================================================
    # LAYER 3: Output error `err = (sum_k v_k * a_k + d) - y`
    # =========================================================================
    prog.next_layer()
    yhat = d_loc
    for k in range(H_inner):
        yhat = yhat + v_loc[k] * a[k]
    prog.update(err, yhat - y)

    # =========================================================================
    # LAYER 4: Output gradients `g_vk = err * a_k`, `g_d = err`, and `ev_k = err * v_k`
    # =========================================================================
    prog.next_layer()
    for k in range(H_inner):
        prog.update(g_v[k], err * a[k])
        prog.update(ev[k], err * v_loc[k])
    prog.update(g_d, err)

    # =========================================================================
    # LAYER 5: Backprop through ReLU: `delta_k = m_k * ev_k` (exact 2-ReLU gate!)
    # =========================================================================
    prog.next_layer()
    for k in range(H_inner):
        prog.update(delta[k], gate(mask[k], ev[k]))

    # =========================================================================
    # LAYER 6: Hidden weight gradients `g_u1k = delta_k * x1`, `g_u2k = delta_k * x2`, `g_ck = delta_k`
    # =========================================================================
    prog.next_layer()
    for k in range(H_inner):
        prog.update(g_u1[k], delta[k] * x1)
        prog.update(g_u2[k], delta[k] * x2)
        prog.update(g_c[k], delta[k])

    # =========================================================================
    # LAYER 7: Uniform 1/N Softmax averages all 17 gradients -> Token 0 + SGD Update!
    # =========================================================================
    prog.next_layer()
    all_grads = [*g_u1, *g_u2, *g_c, *g_v, g_d]
    avg_g = prog.read_mean(
        "avg_g", query_mask=is_param, key_mask=is_data,
        fields=all_grads,
        other_query_mask=is_data, other_key_mask=is_param,
    )
    for p_reg, g_avg in zip(all_params, avg_g):
        prog.update(p_reg, p_reg - lr * g_avg)

    return wsp.compile(prog)


def init_inner_mlp_state(spec: dict, pts_xyy: np.ndarray, seed: int = 0, H_inner: int = 4) -> np.ndarray:
    """Create initial hidden state h0 with random-init inner MLP weights on Token 0 + data on Tokens 1..N."""
    rng = np.random.default_rng(seed)
    sl = spec["slots"]
    N, D = len(pts_xyy), spec["D"]
    h0 = np.zeros((N + 1, D), dtype=np.float64)
    h0[:, sl["const_1"]] = 1.0
    h0[0, sl["is_param"]] = 1.0
    # Random init for 2 -> 4 -> 1 ReLU MLP inside Token 0!
    for k in range(H_inner):
        h0[0, sl[f"u1_{k}"]] = rng.uniform(-1.0, 1.0)
        h0[0, sl[f"u2_{k}"]] = rng.uniform(-1.0, 1.0)
        h0[0, sl[f"c_{k}"]]  = rng.uniform(-0.3, 0.3)
        h0[0, sl[f"v_{k}"]]  = rng.uniform(-1.0, 1.0)
    h0[0, sl["d"]] = 0.0
    for i, (x1, x2, y) in enumerate(pts_xyy):
        h0[i + 1, sl["is_data"]] = 1.0
        h0[i + 1, sl["x1"]] = x1
        h0[i + 1, sl["x2"]] = x2
        h0[i + 1, sl["y"]] = y
    return h0


def eval_inner_mlp(spec: dict, h: np.ndarray, pts_xy: np.ndarray, H_inner: int = 4) -> np.ndarray:
    sl = spec["slots"]
    out = np.full(len(pts_xy), h[0, sl["d"]], dtype=np.float64)
    for k in range(H_inner):
        z = h[0, sl[f"u1_{k}"]] * pts_xy[:, 0] + h[0, sl[f"u2_{k}"]] * pts_xy[:, 1] + h[0, sl[f"c_{k}"]]
        out += h[0, sl[f"v_{k}"]] * np.maximum(0.0, z)
    return out


def main():
    t0 = time.perf_counter()
    spec = build_in_context_backprop_mlp(H_inner=4, lr=0.25, bound=10.0, n_knots=24)
    dt = (time.perf_counter() - t0) * 1000
    print(f"Auto-compiled In-Context Backprop Transformer (trains a 2->4->1 ReLU MLP!) in {dt:.2f} ms")
    print(f"  D={spec['D']}, Layers={len(spec['layers'])}, Heads=2 | params={spec['params']:,} ({spec['nonzero']:,} nz)")

    # Test 1: Classic XOR (impossible for ANY linear classifier!)
    xor_pts = np.array([
        [-1.0, -1.0, -1.0],
        [ 1.0,  1.0, -1.0],
        [-1.0,  1.0, +1.0],
        [ 1.0, -1.0, +1.0],
    ], dtype=np.float64)
    h0 = init_inner_mlp_state(spec, xor_pts, seed=2)
    h_fin = run_analog_compiled(spec, h0, num_loops=80)
    preds = eval_inner_mlp(spec, h_fin, xor_pts[:, :2])
    mse_xor = float(np.mean((preds - xor_pts[:, 2]) ** 2))
    acc_xor = float(np.mean(np.sign(preds) == xor_pts[:, 2])) * 100
    print(f"  [1] Classic XOR (80 loops): preds={preds.round(3).tolist()} | MSE={mse_xor:.4f} | Acc={acc_xor:.0f}%")

    # Test 2: Noisy 4-quadrant XOR cloud (16 points)
    rng = np.random.default_rng(7)
    cloud = []
    for sx, sy, lbl in [(-1,-1,-1), (1,1,-1), (-1,1,1), (1,-1,1)]:
        for _ in range(4):
            cloud.append([sx * 0.9 + rng.normal(0, 0.18), sy * 0.9 + rng.normal(0, 0.18), float(lbl)])
    cloud = np.array(cloud, dtype=np.float64)
    h0_c = init_inner_mlp_state(spec, cloud, seed=2)
    h_c = run_analog_compiled(spec, h0_c, num_loops=100)
    preds_c = eval_inner_mlp(spec, h_c, cloud[:, :2])
    acc_c = float(np.mean(np.sign(preds_c) == cloud[:, 2])) * 100
    mse_c = float(np.mean((preds_c - cloud[:, 2]) ** 2))
    print(f"  [2] 16-pt Noisy XOR Cloud (100 loops): MSE={mse_c:.4f} | Acc={acc_c:.1f}%")

    assert acc_xor == 100.0 and mse_xor < 0.05 and acc_c == 100.0
    print("\nMIC DROP! A FROZEN LOOPED TRANSFORMER JUST TRAINED A 2-LAYER NONLINEAR ReLU MLP ON XOR VIA IN-CONTEXT BACKPROP!")


if __name__ == "__main__":
    main()
