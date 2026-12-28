"""
Continuous / Analog Looped Transformer: Exact In-Context Gradient Descent!
==========================================================================
100% auto-compiled through `AnalogProgram` + `compile_analog_program()` —
ZERO manual matrix indexing!

High-level specification (literally 6 lines of math!):
    mx, my, mx2, mxy = prog.read_mean("avg", is_param, is_data, [x, y, x2, xy], ...)
    prog.update(w, w - lr * (w * mx2 + b * mx - mxy))
    prog.update(b, b - lr * (w * mx + b - my))
"""
from __future__ import annotations
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import AnalogProgram, compile_analog_program, run_analog_compiled


def build_in_context_gd_transformer(lr: float = 0.25, bound: float = 6.0, n_knots: int = 24) -> dict:
    prog = AnalogProgram(name="in_context_gradient_descent", bound=bound, n_knots=n_knots)

    is_param = prog.input_float("is_param")
    is_data = prog.input_float("is_data")
    x = prog.input_float("x")
    y = prog.input_float("y")
    x2 = prog.input_float("x2")
    xy = prog.input_float("xy")

    w = prog.float_state("w")
    b = prog.float_state("b")

    # 1 uniform softmax head averages (x, y, x^2, x*y) over all N data tokens!
    mx, my, mx2, mxy = prog.read_mean(
        "avg", query_mask=is_param, key_mask=is_data,
        fields=[x, y, x2, xy],
        other_query_mask=is_data, other_key_mask=is_param,
    )

    # Exact batch Gradient Descent update (products auto-lowered via ReLU polarization splines!)
    prog.update(w, w - lr * (w * mx2 + b * mx - mxy))
    prog.update(b, b - lr * (w * mx + b - my))

    return compile_analog_program(prog)


def run_analog_transformer(spec: dict, pts_xy: np.ndarray, num_loops: int = 80, w0: float = 0.0, b0: float = 0.0):
    sl = spec["slots"]
    N, D = len(pts_xy), spec["D"]
    h0 = np.zeros((N + 1, D), dtype=np.float64)
    h0[:, sl["const_1"]] = 1.0
    h0[0, sl["is_param"]] = 1.0
    h0[0, sl["w"]] = w0
    h0[0, sl["b"]] = b0
    for i, (x, y) in enumerate(pts_xy):
        h0[i + 1, sl["is_data"]] = 1.0
        h0[i + 1, sl["x"]] = x
        h0[i + 1, sl["y"]] = y
        h0[i + 1, sl["x2"]] = x * x
        h0[i + 1, sl["xy"]] = x * y
    h = run_analog_compiled(spec, h0, num_loops=num_loops)
    return float(h[0, sl["w"]]), float(h[0, sl["b"]])


def main():
    t0 = time.perf_counter()
    spec = build_in_context_gd_transformer(lr=0.25, bound=6.0, n_knots=24)
    dt = (time.perf_counter() - t0) * 1000
    print(f"Auto-compiled Continuous In-Context GD via AnalogProgram in {dt:.2f} ms")
    print(f"  D={spec['D']}, L={len(spec['layers'])}, params={spec['params']:,} ({spec['nonzero']:,} nz)")

    rng = np.random.default_rng(42)
    max_w_err = max_b_err = 0.0
    for trial in range(20):
        N = int(rng.integers(5, 50))
        x = rng.uniform(-1.5, 1.5, size=N)
        y = rng.uniform(-1.8, 1.8) * x + rng.uniform(-1.5, 1.5) + rng.normal(0.0, 0.25, size=N)
        pts = np.stack([x, y], axis=1)
        ols_w, ols_b = np.linalg.lstsq(np.stack([x, np.ones_like(x)], axis=1), y, rcond=None)[0]
        tf_w, tf_b = run_analog_transformer(spec, pts, num_loops=80)
        max_w_err = max(max_w_err, abs(tf_w - ols_w))
        max_b_err = max(max_b_err, abs(tf_b - ols_b))

    print(f"  20 random datasets (N=5..50): max |w - w*| = {max_w_err:.5f}, max |b - b*| = {max_b_err:.5f}")
    assert max_w_err < 0.02 and max_b_err < 0.02
    print("AUTO-COMPILED IN-CONTEXT GD 100% VERIFIED!")


if __name__ == "__main__":
    main()
