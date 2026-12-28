"""
2D Paint-Bucket Flood Fill compiled from Plain Python (`@apply_python_step`)
into a 1-Layer Looped Transformer!

Vocab: "#" (boundary), "." (open region), "S" (seed cell to flood-fill from), "F" (filled output).
"""

import os
import sys
import time
from collections import deque
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import Program, compile_program, LoopedTransformerRuntime, apply_python_step


def build_flood_fill_program() -> Program:
    prog = Program(name="flood_fill_2d", vocab=["#", ".", "S", "F"], geometry="2d", max_grid_size=32)

    wall = prog.input_flag("wall", ["#"])
    filled = prog.state("filled", init_chars=["S"])

    D = prog.read_offset_2d("D", +1, 0, [filled])
    U = prog.read_offset_2d("U", -1, 0, [filled])
    L = prog.read_offset_2d("L", 0, -1, [filled])
    R = prog.read_offset_2d("R", 0, +1, [filled])

    @apply_python_step(prog, {"wall": wall, "D": D, "U": U, "L": L, "R": R})
    def step():
        if not wall and not filled:
            if D.filled or U.filled or L.filled or R.filled:
                filled = 1

    prog.readout("#", bias=0.0, weights={wall: 10.0})
    prog.readout("F", bias=0.5, weights={filled: 5.0, wall: -10.0})
    prog.readout(".", bias=2.0, weights={wall: -10.0})
    prog.readout("S", bias=-10.0)
    return prog


def flood_fill_gt(grid: np.ndarray) -> np.ndarray:
    H, W = grid.shape
    out = grid.copy()
    q = deque()
    for r in range(H):
        for c in range(W):
            if grid[r, c] == 2:
                out[r, c] = 3
                q.append((r, c))
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and out[nr, nc] == 1:
                out[nr, nc] = 3
                q.append((nr, nc))
    return out


def main():
    t0 = time.time()
    compiled = compile_program(build_flood_fill_program())
    ms = (time.time() - t0) * 1000.0
    print("=" * 72)
    print(f"Compiled '{compiled.name}' in {ms:.2f} ms (Plain-Python AST -> 1-Layer Transformer!)")
    print(f"  d_model={compiled.d_model}, n_heads={compiled.n_heads}, d_mlp={compiled.d_mlp} | "
          f"total={compiled.total_params():,}, block={compiled.block_params():,}")
    print("=" * 72)

    rt = LoopedTransformerRuntime(compiled, dtype=torch.float64)
    rng = np.random.default_rng(11)
    xs, ys = [], []
    for _ in range(25):
        g = np.where(rng.random((12, 12)) < 0.35, 0, 1).astype(np.int64)
        sr, sc = int(rng.integers(0, 12)), int(rng.integers(0, 12))
        g[sr, sc] = 2
        xs.append(g)
        ys.append(flood_fill_gt(g).reshape(-1))

    X = torch.tensor(np.stack(xs))
    Y = torch.tensor(np.stack(ys))
    preds = rt(X, num_loops=50, early_stop_tol=1e-9).argmax(dim=-1)
    exact = (preds == Y).all(dim=-1).float().mean().item() * 100.0
    print(f"  25 random 12x12 grids: exact flood-fill = {exact:.1f}%")
    assert exact == 100.0
    print(rt.verify(X[:4], R=45, check_4R=True).summary())


if __name__ == "__main__":
    main()
