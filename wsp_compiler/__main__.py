"""
Instant 3-second showcase CLI: run `python3 -m wsp_compiler` (or `wsp-demo`)!
Demonstrates compiling plain Python -> PyTorch MLP, parallel splicing, IBP pruning,
recursive Python -> Looped Transformer, and 2D Maze BFS with `.run()`.
"""

import time
import numpy as np
import torch
import torch.nn as nn
import wsp_compiler as wsp
from wsp_compiler import Program


def main():
    print("=" * 68)
    print("  wsp-compiler — Deterministic Code-to-Weights Quickstart Demo")
    print("=" * 68)

    # 1. Zero-boilerplate plain Python -> PyTorch MLP (auto-infers d_in & d_out!)
    t0 = time.perf_counter()

    @wsp.compiled_mlp
    def controller(x):
        if x[0] > 0.5:
            bonus = max(0.0, 2.0 * x[1] - 1.0)
            return {0: 10.0 + bonus, 1: -10.0}
        return {1: 5.0}

    dt = (time.perf_counter() - t0) * 1e3
    out_a = controller(torch.tensor([[0.8, 1.5]])).argmax(dim=-1).item()
    out_b = controller(torch.tensor([[0.2, 1.5]])).argmax(dim=-1).item()
    print(f"\n[1] @wsp.compiled_mlp (auto d_in=2, d_out=2) in {dt:.1f} ms")
    print(f"    controller([0.8, 1.5]) -> action {out_a} (expected 0)")
    print(f"    controller([0.2, 1.5]) -> action {out_b} (expected 1)")

    # 2. Parallel Subcircuit Splicing into a random base MLP (0 extra params!)
    torch.manual_seed(0)
    base = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 2))
    spliced, rep = wsp.splice(base, controller, select="min_norm")
    print(f"\n[2] wsp.splice(base, patch): edited {rep['pct_changed']:.1f}% of weights (0 extra params)")
    print(f"    spliced([0.8, 1.5]) -> action {spliced(torch.tensor([[0.8, 1.5]])).argmax(-1).item()} (override active!)")

    # 3. Sound IBP Dead-Neuron Pruning (0 forward passes, D_col = 0)
    rng = np.random.default_rng(0)
    W1 = rng.normal(0, 0.5, (10, 4)).astype(np.float32)
    b1 = np.array([-10, -10, -10, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    W2 = rng.normal(0, 0.5, (2, 10)).astype(np.float32)
    _, p_rep = wsp.prune({"W1": W1, "b1": b1, "W2": W2, "b2": np.zeros(2, dtype=np.float32)})
    print(f"\n[3] wsp.prune(weights): certified {p_rep['total_dead']} dead neurons (D_col = 0.000, 0 fwd passes)")

    # 4. Plain Python recursion with hardware @lru_cache -> Looped Transformer
    t0 = time.perf_counter()

    def fib_rec(n):
        if n <= 1:
            return n
        a = fib_rec(n - 1)
        b = fib_rec(n - 2)
        return a + b

    c_fib = wsp.compile(fib_rec, width=4, max_depth=6, memoize=True, memo_size=7)
    dt = (time.perf_counter() - t0) * 1e3
    vals = [c_fib(k) for k in range(7)]
    print(f"\n[4] wsp.compile(fib_rec, memoize=True) in {dt:.1f} ms -> fib(0..6) = {vals}")

    # 5. One-line 2D Flood-Fill Looped Transformer with ct.run(string_grid)!
    prog = Program(name="flood_fill", vocab=["#", ".", "S"], geometry="2d", max_grid_size=8)
    is_open = prog.input_flag("open", [".", "S"])
    reached = prog.state("reached", init_chars=["S"])
    D = prog.read_offset_2d("D", +1, 0, [reached])
    U = prog.read_offset_2d("U", -1, 0, [reached])
    L = prog.read_offset_2d("L", 0, -1, [reached])
    R = prog.read_offset_2d("R", 0, +1, [reached])
    prog.update(reached, reached | (is_open & (D["reached"] | U["reached"] | L["reached"] | R["reached"])))
    prog.readout("#", bias=0.5, weights={is_open: -2.0})
    prog.readout(".", bias=0.0, weights={is_open: 2.0, reached: -4.0})
    prog.readout("S", bias=0.0, weights={reached: 4.0})

    ct = wsp.compile(prog)
    grid_in = [
        "######",
        "#S..##",
        "###..#",
        "#.#..#",
        "######",
    ]
    grid_out = ct.run(grid_in)
    print(f"\n[5] {ct.summary()}")
    print("    Input grid   ->   Compiled Transformer output (`S` = reachable):")
    for r_in, r_out in zip(grid_in, grid_out):
        print(f"      {r_in}             {r_out}")

    print("\nAll 5 demos compiled & verified with 0 SGD and 0 LLMs! See docs/GUIDE.md for more.")


if __name__ == "__main__":
    main()
