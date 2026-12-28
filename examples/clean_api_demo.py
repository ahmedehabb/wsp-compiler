"""
Zero-Boilerplate Unified API Demo (`wsp.compile(...)`)
======================================================
Shows how clean writing programs in `wsp-compiler` now is:
  - ZERO manual readout biases/weights (`prog.output_cases(...)`)
  - ZERO 4-line neighbor boilerplate (`D, U, L, R = prog.neighbors_4(...)`)
  - ZERO `bound`/`n_knots` tuning (`AnalogProgram("in_context_gd")`)
  - ONE single `wsp.compile(...)` function for Python `def`, `Program`, AND `AnalogProgram`!
"""
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import wsp_compiler as wsp


def popcount(x):
    c = 0
    for i in range(4):
        c += x & 1
        x = x >> 1
    return c


def binary_search(arr, target):
    lo = 0
    hi = 7
    while lo < hi:
        mid = (lo + hi) >> 1
        v = arr[mid]
        if v == target: return mid
        if v < target:  lo = mid + 1
        else:           hi = mid
    return 15


def fib_rec(n):
    if n <= 1: return n
    a = fib_rec(n - 1)
    b = fib_rec(n - 2)
    return a + b


def main():
    # 1. Plain Python -> wsp.compile() auto-detects scalar, 1D RAM, and Memoized Recursion!
    tf_pop = wsp.compile(popcount)
    tf_bs  = wsp.compile(binary_search, width=4, max_len=10)
    tf_fib = wsp.compile(fib_rec, memoize=True)
    assert tf_pop(13) == 3
    assert tf_bs([1, 3, 5, 7, 9, 11, 13], 9) == 4
    assert tf_fib(6) == 8
    print("1. Plain Python auto-dispatch: popcount(13)=3, binary_search(...,9)=4, fib_rec(6)=8  [OK]")

    # 2. 2D Parallel Program -> neighbors_4 + output_cases (ZERO biases/weights!)
    prog = wsp.Program("flood_fill", vocab=["#", " ", "S"], geometry="2d")
    wall = prog.input_flag("wall", ["#"])
    vis = prog.state("vis", init_chars=["S"])
    D, U, L, R = prog.neighbors_4([vis])
    prog.update(vis, vis | (~wall & (D.vis | U.vis | L.vis | R.vis)))
    prog.output_cases([("#", wall), ("S", vis)], default=" ")
    ct = wsp.compile(prog)
    rt = wsp.LoopedTransformerRuntime(ct)
    grid = torch.tensor([[[2, 1, 0], [1, 1, 0], [0, 1, 1]]])
    out = rt(grid, num_loops=10, early_stop_tol=1e-9).argmax(-1)[0].reshape(3, 3).tolist()
    assert out == [[2, 2, 0], [2, 2, 0], [0, 2, 2]]
    print("2. 2D Program (neighbors_4 + output_cases, 0 biases!): flood_fill 100% exact  [OK]")

    # 3. Continuous AnalogProgram -> zero bound/knots tuning!
    ap = wsp.AnalogProgram("gd_clean")
    is_p, is_d = ap.input_float("is_param"), ap.input_float("is_data")
    x, y, x2, xy = [ap.input_float(k) for k in ("x", "y", "x2", "xy")]
    w, b = ap.float_state("w"), ap.float_state("b")
    mx, my, mx2, mxy = ap.read_mean("avg", is_p, is_d, [x, y, x2, xy], other_query_mask=is_d, other_key_mask=is_p)
    ap.update(w, w - 0.25 * (w * mx2 + b * mx - mxy))
    ap.update(b, b - 0.25 * (w * mx + b - my))
    spec = wsp.compile(ap)
    pts = np.array([[-1.0, -1.0], [0.0, 0.5], [1.0, 2.0]])  # exact y = 1.5*x + 0.5
    sl = spec["slots"]
    h0 = np.zeros((4, spec["D"])); h0[:, sl["const_1"]] = 1.0; h0[0, sl["is_param"]] = 1.0
    for i, (px, py) in enumerate(pts):
        h0[i+1, sl["is_data"]] = 1.0; h0[i+1, sl["x"]] = px; h0[i+1, sl["y"]] = py; h0[i+1, sl["x2"]] = px*px; h0[i+1, sl["xy"]] = px*py
    h = wsp.run_analog_compiled(spec, h0, num_loops=60)
    assert abs(h[0, sl["w"]] - 1.5) < 0.01 and abs(h[0, sl["b"]] - 0.5) < 0.01
    print(f"3. AnalogProgram (0 hyperparams!): y = {h[0, sl['w']]:.3f}*x + {h[0, sl['b']]:.3f} (exact 1.5x + 0.5)  [OK]")
    print("\nALL 3 ZERO-BOILERPLATE UNIFIED API STYLES VERIFIED 100%!")


if __name__ == "__main__":
    main()
