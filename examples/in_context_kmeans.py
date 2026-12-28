"""
Continuous / Analog Looped Transformer: Exact In-Context 2D K-Means EM!
=======================================================================
100% auto-compiled through `AnalogProgram` + `compile_analog_program()` —
ZERO manual matrix indexing!
"""
from __future__ import annotations
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import AnalogProgram, compile_analog_program, run_analog_compiled, square, clamp01, gate


def build_in_context_kmeans_transformer(K: int = 3, bound: float = 4.0, n_knots: int = 48) -> dict:
    prog = AnalogProgram(name="in_context_kmeans", bound=bound, n_knots=n_knots)

    is_cent = prog.input_float("is_cent")
    is_data = prog.input_float("is_data")
    cids = [prog.input_float(f"cid_{k}") for k in range(K)]

    px = prog.float_state("px")
    py = prog.float_state("py")
    norm2 = prog.float_state("norm2")
    assigns = [prog.float_state(f"a_{k}") for k in range(K)]

    # Layer 1 (E-Step): Nearest-centroid softmax attention -> snap cluster assignments a_0..a_{K-1}!
    near_ids = prog.read_nearest(
        "estep",
        query_mask=is_data, query_xy=(px, py),
        key_mask=is_cent, key_xy=(px, py), key_norm2=norm2,
        fields=cids, sharpness=500.0,
    )
    for k in range(K):
        prog.update(assigns[k], clamp01(10.0 * (near_ids[k] - 0.45) - 100.0 * is_cent))

    # Layer 2 (M-Step): Uniform cluster-mean softmax attention -> update centroid (px, py, norm2)!
    prog.next_layer()
    mx, my = prog.read_group_mean("mstep", query_ids=cids, key_ids=assigns, fields=[px, py], fallback_self=True)
    prog.update(px, px + gate(is_cent, mx - px))
    prog.update(py, py + gate(is_cent, my - py))
    prog.update(norm2, square(mx) + square(my))

    return compile_analog_program(prog)


def run_kmeans_transformer(spec: dict, pts_xy: np.ndarray, init_cents: np.ndarray, num_loops: int = 15):
    sl = spec["slots"]
    K, N, D = len(init_cents), len(pts_xy), spec["D"]
    h0 = np.zeros((K + N, D), dtype=np.float64)
    h0[:, sl["const_1"]] = 1.0
    for k in range(K):
        h0[k, sl["is_cent"]] = 1.0
        h0[k, sl["px"]] = init_cents[k, 0]
        h0[k, sl["py"]] = init_cents[k, 1]
        h0[k, sl["norm2"]] = init_cents[k, 0] ** 2 + init_cents[k, 1] ** 2
        h0[k, sl[f"cid_{k}"]] = 1.0
    for i in range(N):
        h0[K + i, sl["is_data"]] = 1.0
        h0[K + i, sl["px"]] = pts_xy[i, 0]
        h0[K + i, sl["py"]] = pts_xy[i, 1]
    h = run_analog_compiled(spec, h0, num_loops=num_loops)
    cents = np.stack([h[:K, sl["px"]], h[:K, sl["py"]]], axis=1)
    assign = np.stack([h[K:, sl[f"a_{k}"]] for k in range(K)], axis=1).argmax(axis=-1)
    return cents, assign


def ref_lloyd_kmeans(pts_xy: np.ndarray, init_cents: np.ndarray, num_loops: int = 15):
    cents = init_cents.copy()
    for _ in range(num_loops):
        assign = ((pts_xy[:, None, :] - cents[None, :, :]) ** 2).sum(axis=-1).argmin(axis=-1)
        for k in range(len(cents)):
            if (assign == k).any():
                cents[k] = pts_xy[assign == k].mean(axis=0)
    return cents, assign


def main():
    t0 = time.perf_counter()
    spec = build_in_context_kmeans_transformer(K=3, bound=4.0, n_knots=48)
    dt = (time.perf_counter() - t0) * 1000
    print(f"Auto-compiled Continuous In-Context 2D K-Means EM via AnalogProgram in {dt:.2f} ms")
    print(f"  D={spec['D']}, L={len(spec['layers'])}, params={spec['params']:,} ({spec['nonzero']:,} nz)")

    rng = np.random.default_rng(42)
    exact_match = 0
    max_err = 0.0
    for _ in range(20):
        means = rng.uniform(-1.3, 1.3, size=(3, 2))
        pts = np.vstack([means[k] + rng.normal(0, 0.25, size=(rng.integers(5, 12), 2)) for k in range(3)])
        init_c = pts[rng.choice(len(pts), size=3, replace=False)]
        tc, ta = run_kmeans_transformer(spec, pts, init_c, num_loops=15)
        rc, ra = ref_lloyd_kmeans(pts, init_c, num_loops=15)
        err = float(np.abs(tc - rc).max())
        max_err = max(max_err, err)
        if np.array_equal(ta, ra) and err < 1e-4:
            exact_match += 1

    print(f"  20 random 3-cluster datasets: {exact_match}/20 EXACT match vs Lloyd's K-Means (max err = {max_err:.2e})!")
    assert exact_match == 20
    print("AUTO-COMPILED IN-CONTEXT 2D K-MEANS EM 100% VERIFIED!")


if __name__ == "__main__":
    main()
