"""
Level 2A: Weighted Terrain Shortest Path (Bellman-Ford / Dijkstra Relaxation)
compiled into a 3-Layer Looped Transformer using `IntExpr`, `sat_add`, and `IntMin`!

Vocab:
  "#" = impassable wall
  "G" = goal (distance 0)
  "1" = road (cost 1)
  "2" = grass (cost 2)
  "3" = mud (cost 3)
Readout outputs the exact minimum-cost shortest-path distance (0..14, or 15 = INF) at every cell!
"""

import heapq
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import Program, IntExpr, IntMux, IntMin, compile_program, LoopedTransformerRuntime


def build_weighted_sp_program(width: int = 4) -> Program:
    INF = (1 << width) - 1  # 15
    # Vocab: input terrain tokens ("#", "G", "1", "2", "3") + readout distance tokens ("d0".."d15")
    vocab = ["#", "G", "1", "2", "3"] + [f"d{k}" for k in range(INF + 1)]
    prog = Program(name="weighted_shortest_path", vocab=vocab, geometry="2d", max_grid_size=16)

    exists = prog.input_flag("exists", vocab)
    wall = prog.input_flag("wall", ["#"])
    is_goal = prog.input_flag("is_goal", ["G"])
    # 2-bit terrain entry cost: "1" -> 1, "2" -> 2, "3" -> 3, else 0
    c0 = prog.input_flag("c0", ["1", "3"])
    c1 = prog.input_flag("c1", ["2", "3"])
    cost = IntExpr([c0, c1] + [0] * (width - 2))

    # Mutable 4-bit distance register (0 on "G", INF=15 everywhere else)
    dist = prog.int_state("dist", width=width, init_fn=lambda tok: 0 if tok == "G" else INF)
    m_DU = prog.int_state("m_DU", width=width, init_fn=lambda _: INF)
    m_LR = prog.int_state("m_LR", width=width, init_fn=lambda _: INF)
    best_nb = prog.int_state("best_nb", width=width, init_fn=lambda _: INF)
    cand = prog.int_state("cand", width=width, init_fn=lambda _: INF)

    inf_const = IntExpr.const(INF, width)

    # Layer 0: Read 4 neighbors' distances; OOB (NULL -> exists=0) maps cleanly to INF!
    D = prog.read_offset_2d("D", +1, 0, [exists, *dist.bits])
    U = prog.read_offset_2d("U", -1, 0, [exists, *dist.bits])
    L = prog.read_offset_2d("L", 0, -1, [exists, *dist.bits])
    R = prog.read_offset_2d("R", 0, +1, [exists, *dist.bits])

    dD = IntExpr([D[f"dist_b{b}"] for b in range(width)])
    dU = IntExpr([U[f"dist_b{b}"] for b in range(width)])
    dL = IntExpr([L[f"dist_b{b}"] for b in range(width)])
    dR = IntExpr([R[f"dist_b{b}"] for b in range(width)])

    # Fast 1-gate comparisons on pure BitRef IntExprs!
    pick_D = D.exists & (~U.exists | (dD < dU))
    pick_U = U.exists & ~pick_D
    prog.update_int(m_DU, IntMux(pick_D, dD, IntMux(pick_U, dU, inf_const)))

    pick_L = L.exists & (~R.exists | (dL < dR))
    pick_R = R.exists & ~pick_L
    prog.update_int(m_LR, IntMux(pick_L, dL, IntMux(pick_R, dR, inf_const)))

    # Layer 1: best_nb = min(m_DU, m_LR)
    prog.next_layer()
    prog.update_int(best_nb, IntMin(m_DU, m_LR))

    # Layer 2: cand = best_nb.sat_add(cost)  (clamps at INF=15!)
    prog.next_layer()
    prog.update_int(cand, best_nb.sat_add(cost))

    # Layer 3: relax dist = min(dist, cand) on non-wall, non-goal cells
    prog.next_layer()
    prog.update_int(dist, IntMux(wall | is_goal, dist, IntMin(dist, cand)))

    # Readout: exact bit-matching score for "d0" .. "d15"
    for v in range(INF + 1):
        w = {}
        bias = 0.0
        for b in range(width):
            if (v >> b) & 1:
                w[dist.bits[b]] = 2.0
                bias -= 1.0
            else:
                w[dist.bits[b]] = -2.0
                bias += 1.0
        prog.readout(f"d{v}", bias=bias, weights=w)
    for tok in ["#", "G", "1", "2", "3"]:
        prog.readout(tok, bias=-100.0)
    return prog


def dijkstra_gt(grid_str: np.ndarray, INF: int = 15) -> np.ndarray:
    """Exact Python Dijkstra ground truth for weighted terrain grid."""
    H, W = grid_str.shape
    dist = np.full((H, W), INF, dtype=np.int64)
    pq = []
    for r in range(H):
        for c in range(W):
            if grid_str[r, c] == 1:  # "G"
                dist[r, c] = 0
                heapq.heappush(pq, (0, r, c))
    cost_map = {0: INF, 1: 0, 2: 1, 3: 2, 4: 3}
    while pq:
        d, r, c = heapq.heappop(pq)
        if d > dist[r, c]:
            continue
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and grid_str[nr, nc] != 0:
                nd = min(INF, d + cost_map[int(grid_str[nr, nc])])
                if nd < dist[nr, nc]:
                    dist[nr, nc] = nd
                    heapq.heappush(pq, (nd, nr, nc))
    return dist


def main():
    t0 = time.time()
    compiled = compile_program(build_weighted_sp_program(width=4))
    ms = (time.time() - t0) * 1000.0
    print("=" * 72)
    print(f"Compiled '{compiled.name}' in {ms:.2f} ms (4-Layer Weighted Bellman-Ford/Dijkstra!)")
    print(f"  n_layers={len(compiled.layers)}, d_model={compiled.d_model}, d_mlp={compiled.d_mlp}")
    print(f"  Params: total={compiled.total_params():,} | block={compiled.block_params():,} | "
          f"nonzero={compiled.nonzero_params():,}")
    print("=" * 72)

    rt = LoopedTransformerRuntime(compiled, dtype=torch.float64)
    rng = np.random.default_rng(2026)

    xs, ys = [], []
    for _ in range(20):
        # 8x8 random weighted terrain: 25% wall (0), 25% cost-1 (2), 25% cost-2 (3), 25% cost-3 (4)
        g = rng.choice([0, 2, 3, 4], size=(8, 8), p=[0.25, 0.25, 0.25, 0.25]).astype(np.int64)
        gr, gc = int(rng.integers(0, 8)), int(rng.integers(0, 8))
        g[gr, gc] = 1  # Goal
        xs.append(g)
        ys.append(dijkstra_gt(g, INF=15).reshape(-1) + 5)  # +5 because "d0" starts at vocab idx 5

    X = torch.tensor(np.stack(xs))
    Y = torch.tensor(np.stack(ys))
    preds = rt(X, num_loops=25, early_stop_tol=1e-9).argmax(dim=-1)
    exact = (preds == Y).all(dim=-1).float().mean().item() * 100.0
    cell_acc = (preds == Y).float().mean().item() * 100.0
    print(f"  20 random 8x8 weighted terrain grids vs exact Dijkstra: exact={exact:.1f}% | cell={cell_acc:.2f}%")
    assert exact == 100.0
    print(rt.verify(X[:4], R=22, check_4R=True).summary())


if __name__ == "__main__":
    main()
