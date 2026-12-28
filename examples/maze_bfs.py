"""
Demo 1: Declarative Maze-Hard BFS compiled deterministically into a standard Looped Transformer.

Zero manual matrix weights, zero manual index tracking, zero manual ReLU biases.
Compiles a ~25-line Python specification into exact PyTorch weights and evaluates on
all 1,000 official 30x30 Maze-Hard test mazes (sapientinc/maze-30x30-hard-1k).
"""

import csv
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import Program, compile_program, LoopedTransformerRuntime


def build_maze_bfs_program() -> Program:
    """
    25-line declarative shortest-path BFS with exact D < L < R < U tie-breaking.
    Notice: no dist-mod-3 needed! Latching pointers on the exact wave-arrival loop
    guarantees shortest-path parents with exact D < L < R < U priority.
    """
    prog = Program(name="maze_bfs", vocab=["#", " ", "S", "G", "o"], geometry="2d", max_grid_size=128)

    # Fixed input flags
    wall = prog.input_flag("wall", ["#"])
    start = prog.input_flag("start", ["S"])
    goal = prog.input_flag("goal", ["G"])

    # Mutable state registers (6 bits per cell)
    vis = prog.state("vis", init_chars=["G"])
    pD = prog.state("pD")
    pL = prog.state("pL")
    pR = prog.state("pR")
    pU = prog.state("pU")
    on_path = prog.state("on_path", init_chars=["S"])

    # 4 attention heads: each reads only (vis, on_path, opposite_pointer) from its neighbor!
    nb_D = prog.read_offset_2d("D", +1, 0, [vis, on_path, pU])
    nb_L = prog.read_offset_2d("L", 0, -1, [vis, on_path, pR])
    nb_R = prog.read_offset_2d("R", 0, +1, [vis, on_path, pL])
    nb_U = prog.read_offset_2d("U", -1, 0, [vis, on_path, pD])

    # Phase 1: BFS wave from G + deterministic D < L < R < U parent pointer latch
    open_unvis = ~wall & ~vis
    prog.update(vis, vis | (open_unvis & (nb_D.vis | nb_L.vis | nb_R.vis | nb_U.vis)))
    prog.update(pD, pD | (open_unvis & nb_D.vis))
    prog.update(pL, pL | (open_unvis & ~nb_D.vis & nb_L.vis))
    prog.update(pR, pR | (open_unvis & ~nb_D.vis & ~nb_L.vis & nb_R.vis))
    prog.update(pU, pU | (open_unvis & ~nb_D.vis & ~nb_L.vis & ~nb_R.vis & nb_U.vis))

    # Phase 2: Trace path from S -> G by following parent pointers
    from_D = nb_D.on_path & nb_D.pU
    from_L = nb_L.on_path & nb_L.pR
    from_R = nb_R.on_path & nb_R.pL
    from_U = nb_U.on_path & nb_U.pD
    prog.update(on_path, on_path | (~wall & (from_D | from_L | from_R | from_U)))

    # Readout: keep #, S, G fixed; mark open cells with on_path=1 as 'o', else ' '
    prog.readout("#", bias=0.0, weights={wall: 10.0})
    prog.readout("S", bias=0.0, weights={start: 10.0})
    prog.readout("G", bias=0.0, weights={goal: 10.0})
    prog.readout("o", bias=0.5, weights={on_path: 4.0, wall: -10.0, start: -10.0, goal: -10.0})
    prog.readout(" ", bias=2.0, weights={wall: -10.0, start: -10.0, goal: -10.0})
    return prog


def load_maze_hard_csv(path: str):
    char_to_id = {"#": 0, " ": 1, "S": 2, "G": 3, "o": 4}
    xs, ys = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            q = [char_to_id[c] for c in row["question"]]
            a = [char_to_id[c] for c in row["answer"]]
            xs.append(np.array(q, dtype=np.int64).reshape(30, 30))
            ys.append(np.array(a, dtype=np.int64).reshape(900))
    return torch.tensor(np.stack(xs)), torch.tensor(np.stack(ys))


def main():
    t0 = time.time()
    prog = build_maze_bfs_program()
    compiled = compile_program(prog)
    compile_ms = (time.time() - t0) * 1000.0

    print("=" * 72)
    print(f"Compiled '{compiled.name}' in {compile_ms:.2f} ms (100% deterministic, zero LLM!)")
    print(f"  d_model={compiled.d_model}, n_heads={compiled.n_heads}, d_k={compiled.d_k}, "
          f"d_v={compiled.d_v}, d_mlp={compiled.d_mlp}")
    print(f"  Stats: {compiled.stats}")
    print(f"  Params: total={compiled.total_params():,} | block={compiled.block_params():,} | "
          f"nonzero={compiled.nonzero_params():,}  (Claude hand-written: 19,936)")
    print("=" * 72)

    test_csv = "/Users/ahmedehab/Desktop/SideProjects/LoopedWSP/data/maze-hard/test.csv"
    X_test, Y_test = load_maze_hard_csv(test_csv)
    print(f"Loaded {len(X_test)} official 30x30 Maze-Hard test mazes.")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    # Note: MPS uses float32; CPU supports float64. Let's test float32 on MPS for speed AND verify float64 on CPU!
    rt_cpu = LoopedTransformerRuntime(compiled, dtype=torch.float64)
    print("\n--- Formal Margin & Fixed-Point Verification (float64, first 4 test mazes) ---")
    report = rt_cpu.verify(X_test[:4], R=320, check_4R=True)
    print(report.summary())

    # Evaluate ALL 1,000 official test mazes in standard PyTorch float32 on MPS/CPU!
    rt = LoopedTransformerRuntime(compiled, dtype=torch.float32).to(device)
    print(f"\n--- Evaluating ALL 1,000 Official Maze-Hard Test Mazes on {device} (float32) ---")
    t1 = time.time()
    bs = 25
    exact_matches = 0
    cell_correct = 0
    cell_total = 0
    for i in range(0, len(X_test), bs):
        xb = X_test[i : i + bs].to(device)
        yb = Y_test[i : i + bs].to(device)
        logits = rt(xb, num_loops=400, early_stop_tol=1e-5)
        preds = logits.argmax(dim=-1)
        exact_matches += int((preds == yb).all(dim=-1).sum().item())
        cell_correct += int((preds == yb).sum().item())
        cell_total += int(yb.numel())
        if (i // bs + 1) % 10 == 0 or i + bs >= len(X_test):
            print(f"  [{i+len(xb):4d}/{len(X_test)}] exact={exact_matches}/{i+len(xb)} ({time.time()-t1:.1f}s)", flush=True)
    dt = time.time() - t1
    print(f"Official 1,000 Maze-Hard Test Results ({dt:.1f}s):")
    print(f"  Exact match (including D<L<R<U tie-break): {exact_matches}/{len(X_test)} ({100.0*exact_matches/len(X_test):.2f}%)")
    print(f"  Cell accuracy:                             {100.0*cell_correct/cell_total:.4f}%")


if __name__ == "__main__":
    main()
