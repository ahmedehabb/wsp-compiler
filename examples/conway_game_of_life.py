"""
2D Conway's Game of Life (8-neighbor exact Threshold counting) compiled into a
1-Layer Looped Transformer.
"""

import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import Program, Threshold, compile_program, LoopedTransformerRuntime


def build_game_of_life_program() -> Program:
    prog = Program(name="conway_life_2d", vocab=[".", "#"], geometry="2d", max_grid_size=64)
    alive = prog.state("alive", init_chars=["#"])

    offsets = [
        ("NW", -1, -1), ("N", -1, 0), ("NE", -1, +1),
        ("W",   0, -1),               ("E",   0, +1),
        ("SW", +1, -1), ("S", +1, 0), ("SE", +1, +1),
    ]
    nbs = [prog.read_offset_2d(name, dr, dc, [alive]).alive for name, dr, dc in offsets]

    eq3 = Threshold.exact(nbs, 3)
    eq2 = Threshold.exact(nbs, 2)
    prog.update(alive, eq3 | (alive & eq2))

    prog.readout(".", bias=0.5, weights={alive: -1.0})
    prog.readout("#", bias=-0.5, weights={alive: 1.0})
    return prog


def life_step_numpy(grid: np.ndarray) -> np.ndarray:
    H, W = grid.shape
    out = np.zeros_like(grid)
    for r in range(H):
        for c in range(W):
            s = sum(
                grid[r + dr, c + dc]
                for dr in (-1, 0, 1)
                for dc in (-1, 0, 1)
                if not (dr == 0 and dc == 0) and 0 <= r + dr < H and 0 <= c + dc < W
            )
            out[r, c] = 1 if (s == 3 or (grid[r, c] == 1 and s == 2)) else 0
    return out


def main():
    t0 = time.time()
    compiled = compile_program(build_game_of_life_program())
    ms = (time.time() - t0) * 1000.0
    print(f"Compiled '{compiled.name}' in {ms:.2f} ms | "
          f"d_model={compiled.d_model}, n_heads={compiled.n_heads}, d_mlp={compiled.d_mlp} | "
          f"total={compiled.total_params():,}, block={compiled.block_params():,}")

    rt = LoopedTransformerRuntime(compiled, dtype=torch.float64)
    grid = np.zeros((10, 10), dtype=np.int64)
    for r, c in [(1, 2), (2, 3), (3, 1), (3, 2), (3, 3)]:
        grid[r, c] = 1

    gt = grid.copy()
    for step in range(1, 16):
        gt = life_step_numpy(gt)
        pred = rt(torch.tensor(grid).unsqueeze(0), num_loops=step).argmax(dim=-1).view(10, 10).numpy()
        assert np.array_equal(pred, gt), f"Mismatch at step {step}"
    print("  15-step Glider simulation (10x10): 100% exact!")


if __name__ == "__main__":
    main()
