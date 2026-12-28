"""
Compiled A* Heuristic Search (f = g + Manhattan h) vs. Compiled BFS — Side-by-Side Race!

100% deterministic, zero-LLM compilation via `wsp_compiler`:
  - ZERO external heuristic precomputation: a single Global Attention head reads Goal G's
    exact coordinates (r_G, c_G) directly from the input tokens!
  - ZERO integer priority queues or multi-bit adders: uses the exact 1-bit Detour-Bucket
    equivalence (on 4-connected grids, f(u) = h(S) + 2 * detours(u), so every neighbor of
    an expanded cell has either Δf = 0 [expand immediately!] or Δf = +2 [wait = 1]).
  - Layer 1 (5 heads): 4 neighbor heads + 1 global Goal head -> computes exact Manhattan
    direction signs (r_G <= r, c_G >= c, c_G <= c, r_G >= r), zero-detour frontier, and
    optimal path trace once G is reached.
  - Layer 2 (1 head): 1 global `any_zero_hit` head -> keeps expanding Δf = 0 cells like a
    laser toward G; only when the current f-bucket drains does it promote `wait` cells (+2)!

Verified 100% exact optimal shortest-path length vs `heapq` A*, while expanding dramatically
fewer cells than Compiled BFS on the exact same mazes!
"""

import heapq
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import wsp_compiler as wsp
from wsp_compiler import Program, BitRef, Threshold, LoopedTransformerRuntime
from examples.maze_bfs import build_maze_bfs_program


def build_astar_program() -> Program:
    """
    2-Layer Looped Transformer implementing exact Manhattan A* Search (f = g + h).
    """
    prog = Program(
        name="maze_astar",
        vocab=["#", " ", "S", "G", "o"],
        geometry="2d",
        max_grid_size=64,
    )

    # Fixed input flags
    wall  = prog.input_flag("wall", ["#"])
    start = prog.input_flag("start", ["S"])
    goal  = prog.input_flag("goal", ["G"])

    # Mutable state registers
    closed  = prog.state("closed", init_chars=["S"])
    wait    = prog.state("wait")
    pD      = prog.state("pD")
    pL      = prog.state("pL")
    pR      = prog.state("pR")
    pU      = prog.state("pU")
    on_path = prog.state("on_path", init_chars=["G"])

    # 1-bit Manhattan heuristic direction flags (computed by Layer 1 from Goal G's coords!)
    cD     = prog.state("cD")
    cL     = prog.state("cL")
    cR     = prog.state("cR")
    cU     = prog.state("cU")
    g_done = prog.state("g_done")

    # Scratch registers passed from Layer 2 -> Layer 3
    zero_hit = prog.state("zero_hit")
    one_hit  = prog.state("one_hit")
    c_pD     = prog.state("c_pD")
    c_pL     = prog.state("c_pL")
    c_pR     = prog.state("c_pR")
    c_pU     = prog.state("c_pU")

    # =========================================================================
    # LAYER 1: 1 Global Goal Head -> Exact Manhattan Heuristic Signs (8 ReLUs!)
    # =========================================================================
    g_info = prog.read_global_any("g", flag=goal, fields=[BitRef("__pos_r"), BitRef("__pos_c"), closed])
    g_r = g_info["__pos_r"]
    g_c = g_info["__pos_c"]

    # Exact Manhattan heuristic direction signs (2 ReLUs each, valid for ANY grid size!):
    prog.update(cD, Threshold(((BitRef("__pos_r"), 1), (g_r, -1)), 0))
    prog.update(cL, Threshold(((g_c, 1), (BitRef("__pos_c"), -1)), 0))
    prog.update(cR, Threshold(((BitRef("__pos_c"), 1), (g_c, -1)), 0))
    prog.update(cU, Threshold(((g_r, 1), (BitRef("__pos_r"), -1)), 0))
    prog.update(g_done, g_info["closed"])

    # =========================================================================
    # LAYER 2: 4 Neighbor Heads -> Δf=0 vs Δf=+2 Frontier + Path Backtrace
    # =========================================================================
    prog.next_layer()
    nb_D = prog.read_offset_2d("D", +1, 0, [closed, on_path, pU])
    nb_L = prog.read_offset_2d("L", 0, -1, [closed, on_path, pR])
    nb_R = prog.read_offset_2d("R", 0, +1, [closed, on_path, pL])
    nb_U = prog.read_offset_2d("U", -1, 0, [closed, on_path, pD])

    # Active search cells: walkable, not yet closed, and Goal not yet reached
    active = ~wall & ~closed & ~g_done

    # Zero-detour (Δf = 0) neighbor hits vs +1-detour (Δf = +2) neighbor hits
    zD = active & nb_D.closed & cD
    zL = active & nb_L.closed & cL
    zR = active & nb_R.closed & cR
    zU = active & nb_U.closed & cU
    any_z_loc = zD | zL | zR | zU

    oD = active & ~wait & ~any_z_loc & nb_D.closed & ~cD
    oL = active & ~wait & ~any_z_loc & nb_L.closed & ~cL
    oR = active & ~wait & ~any_z_loc & nb_R.closed & ~cR
    oU = active & ~wait & ~any_z_loc & nb_U.closed & ~cU
    any_o_loc = oD | oL | oR | oU

    prog.update(zero_hit, any_z_loc)
    prog.update(one_hit, any_o_loc)

    # Candidate parent pointer (D < L < R < U tie-breaking; zero-detour always beats one-detour)
    prog.update(c_pD, zD | oD)
    prog.update(c_pL, (zL & ~zD) | (oL & ~oD))
    prog.update(c_pR, (zR & ~zD & ~zL) | (oR & ~oD & ~oL))
    prog.update(c_pU, (zU & ~zD & ~zL & ~zR) | (oU & ~oD & ~oL & ~oR))

    # Once G is reached (g_done = 1), trace exact optimal path backwards from G -> S!
    from_D = nb_D.on_path & nb_D.pU
    from_L = nb_L.on_path & nb_L.pR
    from_R = nb_R.on_path & nb_R.pL
    from_U = nb_U.on_path & nb_U.pD
    prog.update(on_path, on_path | (g_done & closed & (from_D | from_L | from_R | from_U)))

    # =========================================================================
    # LAYER 3: 1 Global Head (`any_zero_hit`) -> Exact A* f-Bucket Commit!
    # =========================================================================
    prog.next_layer()
    glob_z = prog.read_global_any("anyz", flag=zero_hit, fields=[zero_hit])
    has_z = glob_z.zero_hit

    # If ANY cell in the grid has a Δf=0 move (has_z=1):
    #   - zero_hit cells expand immediately (closed=1, wait=0, latch c_p*)
    #   - one_hit cells enter the wait queue (wait=1, latch c_p*)
    # If NO cell has a Δf=0 move (has_z=0, current f-bucket drained!):
    #   - ALL wait cells AND one_hit cells promote to closed=1 (wait=0)!
    promote_now = zero_hit | (~has_z & (wait | one_hit))
    latch_now   = zero_hit | one_hit

    prog.update(closed, closed | promote_now)
    prog.update(wait, (wait & has_z & ~zero_hit) | (one_hit & has_z))
    prog.update(pD, (pD & ~latch_now) | (c_pD & latch_now))
    prog.update(pL, (pL & ~latch_now) | (c_pL & latch_now))
    prog.update(pR, (pR & ~latch_now) | (c_pR & latch_now))
    prog.update(pU, (pU & ~latch_now) | (c_pU & latch_now))

    # Clear Layer 1 scratch bits cleanly
    prog.update(zero_hit, 0)
    prog.update(one_hit, 0)
    prog.update(c_pD, 0)
    prog.update(c_pL, 0)
    prog.update(c_pR, 0)
    prog.update(c_pU, 0)

    # Readout
    prog.readout("#", bias=0.0, weights={wall: 10.0})
    prog.readout("S", bias=0.0, weights={start: 10.0})
    prog.readout("G", bias=0.0, weights={goal: 10.0})
    prog.readout("o", bias=0.5, weights={on_path: 4.0, wall: -10.0, start: -10.0, goal: -10.0})
    prog.readout(" ", bias=2.0, weights={wall: -10.0, start: -10.0, goal: -10.0})
    return prog


def heapq_astar_len(grid: np.ndarray):
    H, W = grid.shape
    sr, sc = map(int, np.argwhere(grid == "S")[0])
    gr, gc = map(int, np.argwhere(grid == "G")[0])
    h = lambda r, c: abs(r - gr) + abs(c - gc)
    pq = [(h(sr, sc), 0, sr, sc)]
    dist = {(sr, sc): 0}
    while pq:
        _, g, r, c = heapq.heappop(pq)
        if g > dist[(r, c)]:
            continue
        if (r, c) == (gr, gc):
            return g
        for dr, dc in [(1, 0), (0, -1), (0, 1), (-1, 0)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and grid[nr, nc] != "#":
                if g + 1 < dist.get((nr, nc), 10**9):
                    dist[(nr, nc)] = g + 1
                    heapq.heappush(pq, (g + 1 + h(nr, nc), g + 1, nr, nc))
    return None


def main():
    t0 = time.perf_counter()
    prog_astar = build_astar_program()
    comp_astar = wsp.compile(prog_astar)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    comp_bfs = wsp.compile(build_maze_bfs_program())
    rt_astar = LoopedTransformerRuntime(comp_astar)
    rt_bfs   = LoopedTransformerRuntime(comp_bfs)

    print("=" * 74)
    print(f"Compiled A* Search Transformer in {dt_ms:.2f} ms (100% deterministic, zero LLM!)")
    print(f"  D={comp_astar.d_model}, Layers={len(comp_astar.layers)} | params={comp_astar.total_params():,} ({comp_astar.nonzero_params():,} nz)")
    print("=" * 74)

    char_to_id = {"#": 0, " ": 1, "S": 2, "G": 3, "o": 4}
    rng = np.random.default_rng(42)

    exact_opt = 0
    total = 0
    astar_cells = []
    bfs_cells = []

    def run_hidden(rt, inp, num_loops):
        h = rt.embed_2d(inp)
        for _ in range(num_loops):
            h = rt.step(h)
        return h

    for trial in range(60):
        H, W = 12, 12
        grid = np.full((H, W), " ")
        grid[rng.random((H, W)) < 0.22] = "#"
        # Place S near top-left and G near bottom-right (classic A* vs BFS arena)
        grid[2, 2] = "S"
        grid[9, 9] = "G"
        opt = heapq_astar_len(grid)
        if opt is None:
            continue
        total += 1
        x = torch.tensor([[char_to_id[c] for c in row] for row in grid], dtype=torch.long).unsqueeze(0)

        # Run Compiled A*
        h_a = run_hidden(rt_astar, x, 80)
        pred_a = rt_astar.readout(h_a)[0].argmax(-1).reshape(H, W).numpy()
        path_len_a = int((pred_a == 4).sum()) + 1
        exp_a = int((h_a[0, :-1, comp_astar.slot_to_idx["closed"]] > 0.5).sum().item())

        # Run Compiled BFS
        h_b = run_hidden(rt_bfs, x, 80)
        exp_b = int((h_b[0, :-1, comp_bfs.slot_to_idx["vis"]] > 0.5).sum().item())

        if path_len_a == opt:
            exact_opt += 1
        else:
            print(f"  MISMATCH trial {trial}: heapq={opt}, compiled_astar={path_len_a}")

        astar_cells.append(exp_a)
        bfs_cells.append(exp_b)

    # Fixed-point stability check on last maze
    h1 = run_hidden(rt_astar, x, 80)
    h2 = run_hidden(rt_astar, x, 160)
    drift = float((h1 - h2).abs().max().item())

    avg_a = float(np.mean(astar_cells))
    avg_b = float(np.mean(bfs_cells))
    print(f"Verified on {total} random 12x12 mazes:")
    print(f"  Exact Optimal Shortest Path vs heapq A*: {exact_opt}/{total} ({100*exact_opt/total:.1f}%)")
    print(f"  Avg cells expanded — Compiled A*: {avg_a:.1f} vs Compiled BFS: {avg_b:.1f} ({avg_b/avg_a:.2f}x fewer cells!)")
    print(f"  Fixed-point stability |h(80) - h(160)|: {drift:.2e}")
    assert exact_opt == total and drift < 1e-6
    print("ALL CHECKS PASSED!")


if __name__ == "__main__":
    main()
