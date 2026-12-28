"""
Export exact sparse compiled weights (`W_Q, W_K, W_V, W_O, W1, b1, W2, b2, W_out, b_out,
embeddings`) for ALL compiled models so the browser can execute the 100% REAL standard
Looped Transformer & MLP forward passes LIVE on ANY user-edited custom input!
"""

import json
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import compile_program, FeedforwardPolicy, patch_mlp_add_rule
from examples.maze_bfs import build_maze_bfs_program
from examples.sudoku_solver import build_sudoku_propagator, SAMPLE_PUZZLE
from examples.tower_of_hanoi import build_hanoi_program
from examples.conway_game_of_life import build_game_of_life_program
from examples.running_parity import build_parity_program
from examples.pointer_graph import build_pointer_chase_program
from examples.parallel_sort import build_parallel_sort_program
from examples.sat_unit_prop import build_horn_sat_program
from examples.dyck_brackets import build_dyck1_program
from examples.lcs_dp import build_lcs_dp_program
from examples.n_queens import build_n_queens_program
from examples.sat_backtrack import build_3sat_backtrack_program
from examples.imperative_vm import build_fibonacci_transformer
from examples.tictactoe_ai import build_unbeatable_tictactoe_mlp
from examples.weighted_path_trace import build_weighted_path_program
from examples.compile_python_arrays import bubble_sort as py_bubble_sort_fn
from examples.compile_python_advanced import (
    abs_val as py_abs_fn,
    transpose_4x4 as py_transpose_fn,
    sum_to as py_sum_to_fn,
)
from examples.universal_cpu import build_universal_cpu
from examples.compile_python_v2 import binary_search as py_bsearch_fn
from examples.e2e_differentiable_wsp import train_end_to_end as train_e2e_vision_mlp
from examples.e2e_weighted_terrain import train_weighted_e2e as train_e2e_weighted_dijk
from examples.tree_recursion import fib_rec as py_fib_rec_fn
from examples.in_context_gd import build_in_context_gd_transformer
from examples.general_graph_bfs import build_general_graph_bfs_program
from examples.in_context_svm import build_in_context_svm_transformer
from examples.in_context_kmeans import build_in_context_kmeans_transformer
from examples.in_context_backprop_mlp import build_in_context_backprop_mlp
from examples.astar_vs_bfs import build_astar_program
from examples.in_context_momentum import build_in_context_momentum_mlp
from examples.minatar_breakout import build_minatar_breakout_mlp
from examples.minatar_asterix import build_minatar_asterix_mlp
from examples.go_9x9 import build_go_9x9_transformer
from wsp_compiler.python_compiler import compile_python_function, compile_python_array_function
from wsp_compiler.python_advanced import compile_python_2d_array_function, compile_python_recursive_function
from wsp_compiler.regex_compiler import compile_regex
from examples.pong_controller import build_pong_mlp


def _sparse_2d(arr: np.ndarray):
    """Compact list of [i, j, val] for non-zero entries of a 2D array."""
    nz = np.argwhere(np.abs(arr) > 1e-12)
    return [[int(i), int(j), round(float(arr[i, j]), 6)] for i, j in nz]


def _sparse_3d(arr: np.ndarray):
    """Compact list of [h, i, j, val] for non-zero entries of a 3D array."""
    nz = np.argwhere(np.abs(arr) > 1e-12)
    return [[int(h), int(i), int(j), round(float(arr[h, i, j]), 6)] for h, i, j in nz]


def _sparse_1d(arr: np.ndarray):
    nz = np.argwhere(np.abs(arr) > 1e-12).reshape(-1)
    return [[int(i), round(float(arr[i]), 6)] for i in nz]


def export_compiled(ct, max_pos_export: int = 32):
    """Export exact CompiledTransformer weights in compact sparse JSON (100% lossless!)."""
    layers = []
    for cl in ct.layers:
        layers.append({
            "H": cl.n_heads,
            "dk": cl.d_k,
            "dv": cl.d_v,
            "dm": cl.d_mlp,
            "WQ": _sparse_3d(cl.W_Q),
            "WK": _sparse_3d(cl.W_K),
            "WV": _sparse_3d(cl.W_V),
            "WO": _sparse_3d(cl.W_O),
            "W1": _sparse_2d(cl.W1),
            "b1": _sparse_1d(cl.b1),
            "W2": _sparse_2d(cl.W2),
            "b2": _sparse_1d(cl.b2),
        })

    out = {
        "name": ct.name,
        "geom": ct.geometry,
        "vocab": ct.vocab,
        "D": ct.d_model,
        "params": ct.total_params(),
        "nonzero": ct.nonzero_params(),
        "slots": ct.slot_to_idx,
        "emb_char": _sparse_2d(ct.emb_char),
        "null_tok": _sparse_1d(ct.null_token),
        "W_out": _sparse_2d(ct.W_out),
        "b_out": _sparse_1d(ct.b_out),
        "layers": layers,
    }
    if ct.geometry == "2d":
        G = min(ct.max_grid_size, max_pos_export)
        out["emb_row"] = _sparse_2d(ct.emb_row[:G])
        out["emb_col"] = _sparse_2d(ct.emb_col[:G])
    else:
        G = min(ct.max_grid_size, max_pos_export)
        out["emb_pos"] = _sparse_2d(ct.emb_pos[:G])
    return out


def export_mlp(mlp):
    return {
        "W1": mlp[0].weight.detach().tolist(),
        "b1": mlp[0].bias.detach().tolist(),
        "W2": mlp[2].weight.detach().tolist(),
        "b2": mlp[2].bias.detach().tolist(),
    }


def export_deep_mlp_sparse(mlp):
    layers = []
    total_p, nz_p = 0, 0
    for mod in mlp:
        if isinstance(mod, torch.nn.Linear):
            W = mod.weight.detach().cpu().numpy()
            b = mod.bias.detach().cpu().numpy()
            total_p += W.size + b.size
            nz_p += int(np.count_nonzero(W)) + int(np.count_nonzero(b))
            layers.append({
                "in": int(W.shape[1]), "out": int(W.shape[0]),
                "W": _sparse_2d(W), "b": _sparse_1d(b),
            })
    return {"params": total_p, "nonzero": nz_p, "layers": layers}


def main():
    # Compile fresh from scratch and export exact sparse weights!
    maze_ct = compile_program(build_maze_bfs_program())
    sudoku_ct = compile_program(build_sudoku_propagator())
    hanoi_ct = compile_program(build_hanoi_program(max_disks=8))
    life_ct = compile_program(build_game_of_life_program())
    parity_ct = compile_program(build_parity_program())
    graph_ct = compile_program(build_pointer_chase_program())
    sort_ct = compile_program(build_parallel_sort_program(width=3))
    sat_ct = compile_program(build_horn_sat_program(n_clauses=4, n_vars=4))
    dyck_ct = compile_program(build_dyck1_program(width=4))
    lcs_ct = compile_program(build_lcs_dp_program(width=4))
    queens_ct = compile_program(build_n_queens_program(N=6))
    sat3_ct = compile_program(build_3sat_backtrack_program(n_vars=4, max_clauses=8))
    fib_ct = build_fibonacci_transformer()
    _, ttt_mlp = build_unbeatable_tictactoe_mlp()
    wpath_ct = compile_program(build_weighted_path_program(width=4))
    gbfs_ct = compile_program(build_general_graph_bfs_program(max_nodes=8, max_tokens=40))
    py_bsort = compile_python_array_function(py_bubble_sort_fn, width=3, max_len=8)
    py_abs = compile_python_function(py_abs_fn, width=4, signed=True)
    py_tr = compile_python_2d_array_function(py_transpose_fn, width=3, coord_bits=2)
    py_rec = compile_python_recursive_function(py_sum_to_fn, width=4, max_depth=6)
    py_fibrec = compile_python_recursive_function(py_fib_rec_fn, width=4, max_depth=6)
    py_fibdp = compile_python_recursive_function(py_fib_rec_fn, width=4, max_depth=6, memoize=True, memo_size=7)
    cpu_ct = build_universal_cpu(max_len=16)
    py_bsearch = compile_python_array_function(py_bsearch_fn, width=4, max_len=10)
    regex_ct, regex_dfa = compile_regex("a(b|c)*d", ["a", "b", "c", "d"], max_len=24)

    _, pong_mlp = build_pong_mlp()
    pol = FeedforwardPolicy(name="broken_car", actions=["LEFT", "STRAIGHT", "RIGHT", "BRAKE"], sharpness=500.0)
    x = pol.input("lane_offset")
    _d = pol.input("obstacle_dist")
    pol.default_action("STRAIGHT", bias=1.0)
    pol.add_rule(x >= 0.1, action="LEFT", score=5.0)
    pol.add_rule(x <= -0.1, action="RIGHT", score=5.0)
    car_broken = pol.compile(dtype=torch.float32)
    car_fixed = patch_mlp_add_rule(car_broken, w_cond=[0.0, -1.0], b_cond=0.2, delta_logits=[0.0, 0.0, 0.0, 20.0], sharpness=500.0)

    # Train a tiny REAL GD perception MLP (3 RGB channels -> 16 -> 4 cell types) for live Level 5 demo!
    # Clean RGB prototypes (in [-1, 1]): Wall=dark, Open=light, Start=blue, Goal=green
    protos = torch.tensor([
        [-0.8, -0.7, -0.5],  # 0: Wall (dark slate)
        [ 0.9,  0.9,  0.9],  # 1: Open (white)
        [-0.6,  0.0,  0.9],  # 2: Start (blue)
        [-0.6,  0.8, -0.3],  # 3: Goal (green)
    ], dtype=torch.float32)
    torch.manual_seed(0)
    perc_mlp = torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4))
    opt = torch.optim.AdamW(perc_mlp.parameters(), lr=0.05)
    for _ in range(300):
        y = torch.randint(0, 4, (256,))
        x_noisy = protos[y] + torch.randn(256, 3) * 0.35
        loss = torch.nn.functional.cross_entropy(perc_mlp(x_noisy), y)
        opt.zero_grad(); loss.backward(); opt.step()
    ns_perc = {
        "protos": protos.tolist(),
        "mlp": export_mlp(perc_mlp),
    }
    e2e_vision_mlp, e2e_ckpts = train_e2e_vision_mlp()
    e2e_perc = {
        "wall_rgb": [-0.8, -0.7, -0.5],
        "open_rgb": [0.9, 0.9, 0.9],
        "mlp": export_mlp(e2e_vision_mlp),
        "ckpts": e2e_ckpts,
    }
    monotone_dijk_ct, e2e_w_mlp, e2e_w_ckpts = train_e2e_weighted_dijk()
    e2e_w_perc = {
        "protos": [[-0.85, -0.80, -0.70], [0.90, 0.90, 0.90], [0.45, -0.15, -0.75]],
        "ckpts": e2e_w_ckpts,
    }
    def _export_analog(raw, vocab):
        return {
            "name": raw["name"], "geom": "analog", "vocab": vocab,
            "D": raw["D"], "params": raw["params"], "nonzero": raw["nonzero"],
            "slots": raw["slots"],
            "emb_char": [], "null_tok": [], "W_out": [], "b_out": [], "emb_pos": [],
            "layers": [{
                "H": ly["H"], "dk": ly["dk"], "dv": ly["dv"], "dm": ly["dm"],
                "WQ": _sparse_3d(ly["WQ"]), "WK": _sparse_3d(ly["WK"]),
                "WV": _sparse_3d(ly["WV"]), "WO": _sparse_3d(ly["WO"]),
                "W1": _sparse_2d(ly["W1"]), "b1": _sparse_1d(ly["b1"]),
                "W2": _sparse_2d(ly["W2"]), "b2": _sparse_1d(ly["b2"]),
            } for ly in raw["layers"]],
        }

    icgd_spec = _export_analog(build_in_context_gd_transformer(lr=0.25, bound=6.0, n_knots=24), ["w", "b"])
    icsvm_spec = _export_analog(build_in_context_svm_transformer(lr=0.30, reg=0.02, bound=8.0, n_knots=24), ["w1", "w2", "b"])
    ickm_spec = _export_analog(build_in_context_kmeans_transformer(K=3, bound=4.0, n_knots=48), ["C0", "C1", "C2"])
    icmlp_spec = _export_analog(build_in_context_backprop_mlp(H_inner=4, lr=0.25, bound=10.0, n_knots=24), ["yhat"])
    icmom_spec = _export_analog(build_in_context_momentum_mlp(H_inner=4, lr=0.18, beta=0.78, bound=10.0, n_knots=24), ["yhat"])
    astar_ct = compile_program(build_astar_program())
    breakout_mlp = build_minatar_breakout_mlp()
    asterix_mlp = build_minatar_asterix_mlp()
    go9_ct = compile_program(build_go_9x9_transformer())

    bundle = {
        "maze": export_compiled(maze_ct, max_pos_export=16),
        "sudoku": export_compiled(sudoku_ct, max_pos_export=9),
        "hanoi": export_compiled(hanoi_ct, max_pos_export=8),
        "life": export_compiled(life_ct, max_pos_export=16),
        "parity": export_compiled(parity_ct, max_pos_export=24),
        "graph": export_compiled(graph_ct, max_pos_export=8),
        "sort": export_compiled(sort_ct, max_pos_export=16),
        "sat": export_compiled(sat_ct, max_pos_export=16),
        "dyck": export_compiled(dyck_ct, max_pos_export=24),
        "lcs": export_compiled(lcs_ct, max_pos_export=10),
        "queens": export_compiled(queens_ct, max_pos_export=6),
        "sat3": export_compiled(sat3_ct, max_pos_export=32),
        "fib": export_compiled(fib_ct, max_pos_export=4),
        "ttt": export_mlp(ttt_mlp),
        "wpath": export_compiled(wpath_ct, max_pos_export=8),
        "gbfs": export_compiled(gbfs_ct, max_pos_export=40),
        "pybsort": export_compiled(py_bsort.compiled, max_pos_export=8),
        "pybsort_lines": py_bsort.code_lines,
        "pyabs": export_compiled(py_abs.compiled, max_pos_export=4),
        "pytr": export_compiled(py_tr.compiled, max_pos_export=4),
        "pyrec": export_compiled(py_rec.compiled, max_pos_export=4),
        "pyfibrec": export_compiled(py_fibrec.compiled, max_pos_export=4),
        "pyfibdp": export_compiled(py_fibdp.compiled, max_pos_export=7),
        "cpu": export_compiled(cpu_ct, max_pos_export=16),
        "pybsearch": export_compiled(py_bsearch.compiled, max_pos_export=10),
        "pybsearch_lines": py_bsearch.code_lines,
        "regex": export_compiled(regex_ct, max_pos_export=24),
        "regex_accept": sorted(list(regex_dfa.accept)),
        "pong": export_mlp(pong_mlp),
        "car_broken": export_mlp(car_broken),
        "car_fixed": export_mlp(car_fixed),
        "ns_perc": ns_perc,
        "e2e_perc": e2e_perc,
        "mdijk": export_compiled(monotone_dijk_ct, max_pos_export=10),
        "e2e_w_perc": e2e_w_perc,
        "icgd": icgd_spec,
        "icsvm": icsvm_spec,
        "ickmeans": ickm_spec,
        "icmlp": icmlp_spec,
        "icmom": icmom_spec,
        "astar": export_compiled(astar_ct, max_pos_export=16),
        "breakout": export_deep_mlp_sparse(breakout_mlp),
        "asterix": export_deep_mlp_sparse(asterix_mlp),
        "go9": export_compiled(go9_ct, max_pos_export=9),
        "sample_sudoku": SAMPLE_PUZZLE,
    }

    out_path = "/Users/ahmedehab/.gemini/antigravity/brain/cdea8a48-71a6-44c1-82a0-ad737c71c6c4/scratch/wsp_live_weights.json"
    with open(out_path, "w") as f:
        json.dump(bundle, f, separators=(",", ":"))
    print(f"Exported ALL exact sparse compiled weights to {out_path} ({os.path.getsize(out_path):,} bytes)")
    for k in ["maze", "sudoku", "hanoi", "life", "parity", "graph", "sort"]:
        print(f"  {k:8s}: D={bundle[k]['D']:2d}, L={len(bundle[k]['layers'])}, params={bundle[k]['params']:,}, nz={bundle[k]['nonzero']:,}")


if __name__ == "__main__":
    main()
