"""
Weighted-Terrain Shortest Path with Full Path Reconstruction compiled into a
4-Layer Looped Transformer!

Vocab:
  "#" = wall (impassable)
  "S" = start (cost 1)
  "G" = goal (distance 0)
  "1" = road (cost 1)
  "3" = mud  (cost 3 — expensive!)
  "o" = readout: cell on the minimum-cost shortest path!

Visibly routes AROUND expensive mud ("3") onto cheap roads ("1") to minimize total path cost!
"""

import heapq
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import Program, Mux, IntExpr, IntMux, compile_program, LoopedTransformerRuntime


def build_weighted_path_program(width: int = 4) -> Program:
    INF = (1 << width) - 1  # 15
    vocab = ["#", "1", "3", "S", "G", "o"]
    prog = Program(name="weighted_terrain_path", vocab=vocab, geometry="2d", max_grid_size=12)

    exists = prog.input_flag("exists", vocab)
    wall = prog.input_flag("wall", ["#"])
    is_start = prog.input_flag("is_start", ["S"])
    is_goal = prog.input_flag("is_goal", ["G"])
    # Terrain cost: "1"/"S" -> 1, "3" (mud) -> 3, "G" -> 0
    c0 = prog.input_flag("c0", ["1", "3", "S"])
    c1 = prog.input_flag("c1", ["3"])
    cost = IntExpr([c0, c1] + [0] * (width - 2))

    # Mutable state: 4-bit dist, best neighbor info, parent pointers, and self-correcting `on_path`
    dist = prog.int_state("dist", width=width, init_fn=lambda t: 0 if t == "G" else INF)
    m_DU = prog.int_state("m_DU", width=width, init_fn=lambda _: INF)
    m_LR = prog.int_state("m_LR", width=width, init_fn=lambda _: INF)
    best_nb = prog.int_state("best_nb", width=width, init_fn=lambda _: INF)
    cand = prog.int_state("cand", width=width, init_fn=lambda _: INF)

    # Which neighbor achieved `m_DU`, `m_LR`, and `best_nb` (tracks parent pointer cleanly!)
    du_is_D = prog.state("du_is_D")
    lr_is_L = prog.state("lr_is_L")
    best_is_DU = prog.state("best_is_DU")

    pD = prog.state("pD")
    pU = prog.state("pU")
    pL = prog.state("pL")
    pR = prog.state("pR")
    on_path = prog.state("on_path", init_chars=["S"])

    inf_const = IntExpr.const(INF, width)

    # Layer 0: Read 4 neighbors' distances & path flags
    D = prog.read_offset_2d("D", +1, 0, [exists, *dist.bits, on_path, pU])
    U = prog.read_offset_2d("U", -1, 0, [exists, *dist.bits, on_path, pD])
    L = prog.read_offset_2d("L", 0, -1, [exists, *dist.bits, on_path, pR])
    R = prog.read_offset_2d("R", 0, +1, [exists, *dist.bits, on_path, pL])

    dD = IntExpr([D[f"dist_b{b}"] for b in range(width)])
    dU = IntExpr([U[f"dist_b{b}"] for b in range(width)])
    dL = IntExpr([L[f"dist_b{b}"] for b in range(width)])
    dR = IntExpr([R[f"dist_b{b}"] for b in range(width)])

    pick_D = D.exists & (~U.exists | (dD < dU))
    pick_U = U.exists & ~pick_D
    prog.update_int(m_DU, IntMux(pick_D, dD, IntMux(pick_U, dU, inf_const)))
    prog.update(du_is_D, pick_D)

    pick_L = L.exists & (~R.exists | (dL < dR))
    pick_R = R.exists & ~pick_L
    prog.update_int(m_LR, IntMux(pick_L, dL, IntMux(pick_R, dR, inf_const)))
    prog.update(lr_is_L, pick_L)

    # Self-correcting path trace (overwrite, not latch, so transient pointers auto-clean!)
    from_D = D.on_path & D.pU
    from_U = U.on_path & U.pD
    from_L = L.on_path & L.pR
    from_R = R.on_path & R.pL
    prog.update(on_path, is_start | (~wall & (from_D | from_U | from_L | from_R)))

    # Layer 1: best_nb = min(m_DU, m_LR)
    prog.next_layer()
    du_wins = m_DU <= m_LR
    prog.update_int(best_nb, IntMux(du_wins, m_DU, m_LR))
    prog.update(best_is_DU, du_wins)

    # Layer 2: cand = best_nb.sat_add(cost)
    prog.next_layer()
    prog.update_int(cand, best_nb.sat_add(cost))

    # Layer 3: compute 1-bit `improved` = ~wall & ~is_goal & (cand < dist)
    prog.next_layer()
    improved = prog.state("improved")
    prog.update(improved, ~wall & ~is_goal & (cand < dist))

    # Layer 4: relax dist & update parent pointers using 1-bit `improved`!
    prog.next_layer()
    prog.update_int(dist, IntMux(improved, cand, dist))
    prog.update(pD, Mux(improved, best_is_DU & du_is_D, pD))
    prog.update(pU, Mux(improved, best_is_DU & ~du_is_D, pU))
    prog.update(pL, Mux(improved, ~best_is_DU & lr_is_L, pL))
    prog.update(pR, Mux(improved, ~best_is_DU & ~lr_is_L, pR))

    # Readout: #, S, G fixed; open road/mud on shortest path -> 'o', else keep '1'/'3'
    prog.readout("#", bias=0.0, weights={wall: 10.0})
    prog.readout("S", bias=0.0, weights={is_start: 10.0})
    prog.readout("G", bias=0.0, weights={is_goal: 10.0})
    prog.readout("o", bias=0.5, weights={on_path: 5.0, wall: -10.0, is_start: -10.0, is_goal: -10.0})
    prog.readout("3", bias=1.5, weights={c1: 2.0, wall: -10.0, is_start: -10.0, is_goal: -10.0})
    prog.readout("1", bias=2.0, weights={wall: -10.0, is_start: -10.0, is_goal: -10.0})
    return prog


def dijkstra_cost_gt(grid: np.ndarray) -> int:
    H, W = grid.shape
    cost_map = {0: 999, 1: 1, 2: 3, 3: 1, 4: 0}
    sr = sc = gr = gc = -1
    for r in range(H):
        for c in range(W):
            if grid[r, c] == 3: sr, sc = r, c
            if grid[r, c] == 4: gr, gc = r, c
    dist = np.full((H, W), 999)
    dist[gr, gc] = 0
    pq = [(0, gr, gc)]
    while pq:
        d, r, c = heapq.heappop(pq)
        if d > dist[r, c]: continue
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and grid[nr, nc] != 0:
                nd = d + cost_map[int(grid[nr, nc])]
                if nd < dist[nr, nc]:
                    dist[nr, nc] = nd
                    heapq.heappush(pq, (nd, nr, nc))
    return int(dist[sr, sc])


def main():
    t0 = time.time()
    compiled = compile_program(build_weighted_path_program(width=4))
    ms = (time.time() - t0) * 1000.0
    print("=" * 72)
    print(f"Compiled '{compiled.name}' in {ms:.2f} ms (4-Layer Weighted Dijkstra + Path Trace!)")
    print(f"  d_model={compiled.d_model}, d_mlp={compiled.d_mlp} | "
          f"total={compiled.total_params():,}, block={compiled.block_params():,}, nz={compiled.nonzero_params():,}")
    print("=" * 72)

    # Classic Mud-Detour Test (8x8):
    # Direct path across row 2 is MUD ("3", cost 3 each -> total 11),
    # whereas detouring around the mud via road ("1", cost 1 each) costs only 9!
    grid = np.ones((8, 8), dtype=np.int64)  # 1 = road
    grid[2, 2:6] = 2   # 2 = mud ("3") blocking straight line!
    grid[3, 2:6] = 2   # more mud
    grid[2, 1] = 3     # S
    grid[2, 6] = 4     # G

    rt = LoopedTransformerRuntime(compiled, dtype=torch.float64)
    X = torch.tensor(grid).unsqueeze(0)
    preds = rt(X, num_loops=30, early_stop_tol=1e-9).argmax(dim=-1)[0].view(8, 8).numpy()

    # Compute actual cost of predicted path!
    cost_map = {1: 1, 2: 3, 3: 1, 4: 0}
    pred_cost = sum(cost_map[int(grid[r, c])] for r in range(8) for c in range(8) if preds[r, c] in (3, 5))
    gt_cost = dijkstra_cost_gt(grid)
    print(f"  Mud-Detour Test: predicted path cost = {pred_cost} | exact Dijkstra optimal = {gt_cost}")
    assert pred_cost == gt_cost, f"Suboptimal path: {pred_cost} vs {gt_cost}"
    sym = ["#", ".", "M", "S", "G", "o"]
    for r in range(8):
        print("    " + " ".join(sym[int(preds[r, c])] for c in range(8)))


if __name__ == "__main__":
    main()
