"""
Export real step-by-step execution rollouts & live MLP weights from ALL 10 compiled
PyTorch models to a compact JSON file for the interactive web playground.
"""

import json
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import compile_program, LoopedTransformerRuntime, FeedforwardPolicy, patch_mlp_add_rule
from examples.maze_bfs import build_maze_bfs_program, load_maze_hard_csv
from examples.sudoku_solver import build_sudoku_propagator, SAMPLE_PUZZLE
from examples.tower_of_hanoi import build_hanoi_program
from examples.conway_game_of_life import build_game_of_life_program
from examples.pong_controller import build_pong_mlp
from examples.parallel_sort import build_parallel_sort_program
from examples.sat_unit_prop import build_horn_sat_program
from examples.running_parity import build_parity_program
from examples.pointer_graph import build_pointer_chase_program


def record_maze():
    compiled = compile_program(build_maze_bfs_program())
    rt = LoopedTransformerRuntime(compiled, dtype=torch.float64)
    X, _ = load_maze_hard_csv("/Users/ahmedehab/Desktop/SideProjects/LoopedWSP/data/maze-hard/test.csv")
    x0 = X[:1]
    base_grid = x0[0].reshape(900).tolist()
    i_vis = compiled.slot_to_idx["vis"]
    i_path = compiled.slot_to_idx["on_path"]

    h = rt.embed_2d(x0)
    prev_vis = (h[0, 1:, i_vis] > 0.5).numpy()
    prev_path = (h[0, 1:, i_path] > 0.5).numpy()
    frames = [{"t": 0, "new_vis": np.where(prev_vis)[0].tolist(), "new_path": np.where(prev_path)[0].tolist(), "dh": 0.0}]

    for t in range(1, 240):
        h_next = rt.step(h)
        dh = float((h_next - h).abs().max().item())
        cur_vis = (h_next[0, 1:, i_vis] > 0.5).numpy()
        cur_path = (h_next[0, 1:, i_path] > 0.5).numpy()
        frames.append({
            "t": t,
            "new_vis": np.where(cur_vis & ~prev_vis)[0].tolist(),
            "new_path": np.where(cur_path & ~prev_path)[0].tolist(),
            "dh": round(dh, 6),
        })
        prev_vis, prev_path, h = cur_vis, cur_path, h_next
        if dh < 1e-9:
            break

    return {
        "name": "Maze-Hard BFS (30×30 Test #0)",
        "params": compiled.total_params(),
        "arch": f"1L, 4H, d={compiled.d_model}, mlp={compiled.d_mlp}",
        "base_grid": base_grid,
        "frames": frames,
    }


def record_sudoku():
    compiled = compile_program(build_sudoku_propagator())
    rt = LoopedTransformerRuntime(compiled, dtype=torch.float64)
    c2i = {c: i for i, c in enumerate(compiled.vocab)}
    X = torch.tensor([[c2i[c] for c in SAMPLE_PUZZLE]], dtype=torch.long).view(1, 9, 9)

    h = rt.embed_2d(X)
    frames = [{"t": 0, "grid": [compiled.vocab[i] for i in X[0].reshape(81).tolist()], "dh": 0.0}]
    for t in range(1, 30):
        h_next = rt.step(h)
        dh = float((h_next - h).abs().max().item())
        preds = rt.readout(h_next).argmax(dim=-1)[0].tolist()
        frames.append({"t": t, "grid": [compiled.vocab[i] for i in preds], "dh": round(dh, 6)})
        h = h_next
        if dh < 1e-9:
            break

    return {
        "name": "9×9 Sudoku Constraint Solver",
        "params": compiled.total_params(),
        "arch": f"1L, 27H (row/col/box3), d={compiled.d_model}, mlp={compiled.d_mlp}",
        "initial": list(SAMPLE_PUZZLE),
        "frames": frames,
    }


def record_hanoi(N: int = 5):
    compiled = compile_program(build_hanoi_program(max_disks=16))
    rt = LoopedTransformerRuntime(compiled, dtype=torch.float64)
    c2i = {c: i for i, c in enumerate(compiled.vocab)}
    toks = ["d0_odd" if N % 2 == 1 else "d0_even"] + [f"d{k}" for k in range(1, N)]
    X = torch.tensor([[c2i[t] for t in toks]], dtype=torch.long)

    h = rt.embed_1d(X)
    frames = [{"t": 0, "pegs": [0] * N, "dh": 0.0}]
    for t in range(1, (1 << N) + 3):
        h_next = rt.step(h)
        dh = float((h_next - h).abs().max().item())
        pegs = rt.readout(h_next).argmax(dim=-1)[0].tolist()
        frames.append({"t": t, "pegs": pegs, "dh": round(dh, 6)})
        h = h_next
        if t > (1 << N) and dh < 1e-9:
            break

    return {
        "name": f"Tower of Hanoi ({N} Disks, 2-Layer)",
        "params": compiled.total_params(),
        "arch": f"2L, argmin, d={compiled.d_model}, mlp={compiled.d_mlp}",
        "n_disks": N,
        "frames": frames,
    }


def record_sort():
    compiled = compile_program(build_parallel_sort_program(width=3))
    rt = LoopedTransformerRuntime(compiled, dtype=torch.float64)
    arr = [7, 2, 5, 0, 6, 1, 4, 3, 7, 1, 6, 2, 0, 5, 3, 4]
    X = torch.tensor([arr], dtype=torch.long)
    h = rt.embed_1d(X)
    frames = [{"t": 0, "vals": arr}]
    for t in range(1, 35):
        h = rt.step(h)
        vals = rt.readout(h).argmax(dim=-1)[0].tolist()
        frames.append({"t": t, "vals": vals})
    return {
        "name": "Parallel Integer Sort (L=16, 3-bit)",
        "params": compiled.total_params(),
        "arch": f"2L, IntExpr (<, >, IntMux), d={compiled.d_model}, mlp={compiled.d_mlp}",
        "frames": frames,
    }


def record_sat():
    compiled = compile_program(build_horn_sat_program(n_clauses=4, n_vars=4))
    rt = LoopedTransformerRuntime(compiled, dtype=torch.float64)
    c2i = {s: i for i, s in enumerate(compiled.vocab)}
    # Clean cascading implication chain:
    #   C0: () -> x0   (fact!)
    #   C1: (x0) -> x1
    #   C2: (x0 & x1) -> x2
    #   C3: (x1 & x2) -> x3
    clauses = [([], 0), ([0], 1), ([0, 1], 2), ([1, 2], 3)]
    toks, meta = [], []
    for cid, (body, head) in enumerate(clauses):
        toks.append(c2i[f"c{cid}_v{head}_pos_0"])
        meta.append({"c": cid, "v": head, "pol": "pos"})
        for bv in body:
            toks.append(c2i[f"c{cid}_v{bv}_neg_0"])
            meta.append({"c": cid, "v": bv, "pol": "neg"})

    X = torch.tensor([toks], dtype=torch.long)
    h = rt.embed_1d(X)
    frames = [{"t": 0, "truth": [0] * len(toks), "dh": 0.0}]
    for t in range(1, 8):
        h_next = rt.step(h)
        dh = float((h_next - h).abs().max().item())
        tr = rt.readout(h_next).argmax(dim=-1)[0].tolist()
        frames.append({"t": t, "truth": tr, "dh": round(dh, 6)})
        h = h_next
        if dh < 1e-9:
            break

    return {
        "name": "Horn-SAT Unit Propagation",
        "params": compiled.total_params(),
        "arch": f"2L, group_bits, d={compiled.d_model}, mlp={compiled.d_mlp}",
        "clauses": ["TRUE → x₀", "x₀ → x₁", "x₀ ∧ x₁ → x₂", "x₁ ∧ x₂ → x₃"],
        "meta": meta,
        "frames": frames,
    }


def record_parity():
    compiled = compile_program(build_parity_program())
    rt = LoopedTransformerRuntime(compiled, dtype=torch.float64)
    bits = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1]
    X = torch.tensor([bits], dtype=torch.long)
    i_done = compiled.slot_to_idx["done"]
    h = rt.embed_1d(X)
    frames = [{"t": 0, "done": [0] * len(bits), "par": [0] * len(bits), "dh": 0.0}]
    for t in range(1, len(bits) + 3):
        h_next = rt.step(h)
        dh = float((h_next - h).abs().max().item())
        dn = (h_next[0, 1:, i_done] > 0.5).int().tolist()
        pr = rt.readout(h_next).argmax(dim=-1)[0].tolist()
        frames.append({"t": t, "done": dn, "par": pr, "dh": round(dh, 6)})
        h = h_next
        if dh < 1e-9:
            break

    return {
        "name": "1D Running Parity (XOR Scan)",
        "params": compiled.total_params(),
        "arch": f"1L, 1H, d={compiled.d_model}, mlp={compiled.d_mlp}",
        "bits": bits,
        "frames": frames,
    }


def record_pointer_graph():
    compiled = compile_program(build_pointer_chase_program())
    rt = LoopedTransformerRuntime(compiled, dtype=torch.float64)
    c2i = {s: i for i, s in enumerate(compiled.vocab)}
    # 4-node graph: 0 -> 2 -> 3 (target!), and 1 -> 1 (self-loop, unreachable!)
    nxt = [2, 1, 3, 3]
    target = 3
    toks = [c2i[f"{i}_{nxt[i]}_{1 if i == target else 0}"] for i in range(4)]
    X = torch.tensor([toks], dtype=torch.long)
    h = rt.embed_1d(X)
    frames = [{"t": 0, "reach": [0, 0, 0, 1], "dh": 0.0}]
    for t in range(1, 6):
        h_next = rt.step(h)
        dh = float((h_next - h).abs().max().item())
        rc = rt.readout(h_next).argmax(dim=-1)[0].tolist()
        frames.append({"t": t, "reach": rc, "dh": round(dh, 6)})
        h = h_next
        if dh < 1e-9:
            break
    return {
        "name": "Pointer Graph Reachability (read_match)",
        "params": compiled.total_params(),
        "arch": f"1L, 1H content-match, d={compiled.d_model}, mlp={compiled.d_mlp}",
        "nxt": nxt,
        "target": target,
        "frames": frames,
    }


def record_life():
    compiled = compile_program(build_game_of_life_program())
    rt = LoopedTransformerRuntime(compiled, dtype=torch.float64)
    H, W = 12, 12
    grid = np.zeros((H, W), dtype=np.int64)
    for r, c in [(1, 2), (2, 3), (3, 1), (3, 2), (3, 3), (8, 2), (8, 3), (8, 4)]:
        grid[r, c] = 1
    h = rt.embed_2d(torch.tensor(grid).unsqueeze(0))
    frames = [{"t": 0, "grid": grid.reshape(-1).tolist()}]
    for t in range(1, 31):
        h = rt.step(h)
        frames.append({"t": t, "grid": rt.readout(h).argmax(dim=-1)[0].tolist()})
    return {
        "name": "Conway's Game of Life (12×12)",
        "params": compiled.total_params(),
        "arch": f"1L, 8H + Threshold.exact, d={compiled.d_model}, mlp={compiled.d_mlp}",
        "H": H,
        "W": W,
        "frames": frames,
    }


def record_pong_weights():
    pol, mlp = build_pong_mlp()
    return {
        "name": "Pong Paddle Controller (Live MLP!)",
        "params": sum(p.numel() for p in mlp.parameters()),
        "arch": "2-Layer ReLU MLP (3 → 4 → 3)",
        "W1": mlp[0].weight.detach().tolist(),
        "b1": mlp[0].bias.detach().tolist(),
        "W2": mlp[2].weight.detach().tolist(),
        "b2": mlp[2].bias.detach().tolist(),
    }


def record_car_weights():
    pol = FeedforwardPolicy(name="broken_car", actions=["LEFT", "STRAIGHT", "RIGHT", "BRAKE"], sharpness=500.0)
    x = pol.input("lane_offset")
    _d = pol.input("obstacle_dist")
    pol.default_action("STRAIGHT", bias=1.0)
    pol.add_rule(x >= 0.1, action="LEFT", score=5.0)
    pol.add_rule(x <= -0.1, action="RIGHT", score=5.0)
    broken = pol.compile(dtype=torch.float32)
    fixed = patch_mlp_add_rule(broken, w_cond=[0.0, -1.0], b_cond=0.2, delta_logits=[0.0, 0.0, 0.0, 20.0], sharpness=500.0)
    return {
        "name": "Car Controller + Surgical Weight Patch",
        "params": sum(p.numel() for p in fixed.parameters()),
        "arch": "2-Layer ReLU MLP (Broken 32p → Patched 46p)",
        "actions": ["LEFT", "STRAIGHT", "RIGHT", "BRAKE"],
        "broken": {
            "W1": broken[0].weight.detach().tolist(),
            "b1": broken[0].bias.detach().tolist(),
            "W2": broken[2].weight.detach().tolist(),
            "b2": broken[2].bias.detach().tolist(),
        },
        "fixed": {
            "W1": fixed[0].weight.detach().tolist(),
            "b1": fixed[0].bias.detach().tolist(),
            "W2": fixed[2].weight.detach().tolist(),
            "b2": fixed[2].bias.detach().tolist(),
        },
    }


def main():
    data = {
        "maze": record_maze(),
        "sudoku": record_sudoku(),
        "hanoi": record_hanoi(5),
        "sort": record_sort(),
        "sat": record_sat(),
        "parity": record_parity(),
        "graph": record_pointer_graph(),
        "life": record_life(),
        "pong": record_pong_weights(),
        "car": record_car_weights(),
    }
    out_path = "/Users/ahmedehab/.gemini/antigravity/brain/cdea8a48-71a6-44c1-82a0-ad737c71c6c4/scratch/wsp_rollouts.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print(f"Exported ALL 10 compiled-network rollouts to {out_path} ({os.path.getsize(out_path):,} bytes)")


if __name__ == "__main__":
    main()
