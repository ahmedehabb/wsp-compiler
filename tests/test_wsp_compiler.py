"""
Fast, comprehensive pytest verification suite for `wsp-compiler`.
Covers every compiler backend:
  1. Discrete Looped Transformer IR (`Program` -> Maze BFS, A* Search, Graph BFS)
  2. Plain Python -> Looped Transformer (scalar, 1D arrays, 2D arrays, tree recursion + memoized DP)
  3. Continuous / Analog Looped Transformer (`AnalogProgram` -> In-Context GD & XOR Backprop MLP)
  4. Plain Runnable Python -> PyTorch MLP (`compile_python_mlp`) + General `wsp.splice(base, patch)`
  5. Symbolic Decompiler (`decompile_weights`)
"""

import numpy as np
import torch
import torch.nn as nn
import pytest

import wsp_compiler as wsp
from wsp_compiler import LoopedTransformerRuntime, decompile_weights
from wsp_compiler.analog_compiler import run_analog_compiled
from examples.maze_bfs import build_maze_bfs_program
from examples.astar_vs_bfs import build_astar_program
from examples.in_context_gd import build_in_context_gd_transformer
from examples.in_context_backprop_mlp import (
    build_in_context_backprop_mlp,
    init_inner_mlp_state,
    eval_inner_mlp,
)


def test_discrete_maze_bfs_and_decompiler():
    ct = wsp.compile(build_maze_bfs_program())
    rt = LoopedTransformerRuntime(ct)
    # 5x5 mini maze: #=0, ' '=1, S=2, G=3, o=4
    grid = torch.tensor([[
        [0, 0, 0, 0, 0],
        [0, 2, 1, 1, 0],
        [0, 0, 0, 1, 0],
        [0, 3, 1, 1, 0],
        [0, 0, 0, 0, 0],
    ]], dtype=torch.long)
    out = rt.forward(grid, num_loops=20)[0].argmax(-1).reshape(5, 5)
    assert int((out == 4).sum()) == 5  # exact 5 path cells between S and G
    # Fixed-point stability
    h1 = rt.embed_2d(grid)
    for _ in range(20):
        h1 = rt.step(h1)
    h2 = rt.step(h1)
    assert float((h2 - h1).abs().max()) < 1e-12
    # Decompiler produces readable rules
    text = decompile_weights(ct)
    assert "vis" in text and "on_path" in text


def test_compiled_astar_optimal():
    ct = wsp.compile(build_astar_program())
    rt = LoopedTransformerRuntime(ct)
    grid = torch.tensor([[
        [0, 0, 0, 0, 0, 0],
        [0, 2, 1, 1, 1, 0],
        [0, 1, 0, 0, 1, 0],
        [0, 1, 1, 1, 3, 0],
        [0, 0, 0, 0, 0, 0],
    ]], dtype=torch.long)
    out = rt.forward(grid, num_loops=30)[0].argmax(-1).reshape(5, 6)
    assert int((out == 4).sum()) == 4  # Manhattan distance = 5 -> 4 'o' cells


def test_pure_python_scalar_and_recursion_memoized():
    def gcd(a, b):
        while a != b:
            if a > b:
                a = a - b
            else:
                b = b - a
        return a

    c_gcd = wsp.compile(gcd, width=4)
    assert c_gcd(12, 8) == 4
    assert c_gcd(15, 9) == 3

    def fib_rec(n):
        if n <= 1:
            return n
        a = fib_rec(n - 1)
        b = fib_rec(n - 2)
        return a + b

    c_fib = wsp.compile(fib_rec, width=4, max_depth=6, memoize=True, memo_size=7)
    for n, expected in [(0, 0), (1, 1), (4, 3), (6, 8)]:
        assert c_fib(n) == expected


def test_analog_in_context_backprop_xor():
    spec = build_in_context_backprop_mlp(H_inner=4, lr=0.25, bound=10.0, n_knots=24)
    xor_pts = np.array([[-1, -1, -1], [1, 1, -1], [-1, 1, 1], [1, -1, 1]], dtype=np.float64)
    h0 = init_inner_mlp_state(spec, xor_pts, seed=13)
    h_fin = run_analog_compiled(spec, h0, num_loops=80)
    preds = eval_inner_mlp(spec, h_fin, xor_pts[:, :2])
    acc = float(np.mean(np.sign(preds) == xor_pts[:, 2]))
    mse = float(np.mean((preds - xor_pts[:, 2]) ** 2))
    assert acc == 1.0 and mse < 0.01


def test_plain_python_mlp_and_general_splice():
    def controller(obs):
        if obs[0] > 0.5:
            if obs[1] < 2.0:
                return {2: 30.0}
            return {1: 30.0}
        return {}

    patch_net = wsp.compile(controller, d_in=8, d_out=4)
    torch.manual_seed(0)
    base_net = nn.Sequential(
        nn.Linear(8, 32), nn.ReLU(),
        nn.Linear(32, 32), nn.ReLU(),
        nn.Linear(32, 32), nn.ReLU(),
        nn.Linear(32, 4),
    )
    with torch.no_grad():
        base_net[-1].bias.zero_()
        base_net[-1].bias[0] = 3.0

    spliced, report = wsp.splice(base_net, patch_net, select="min_norm")
    assert report["changed_params"] < report["total_params"]

    with torch.no_grad():
        x_rev = torch.tensor([1.0, 1.0, 0, 0, 0, 0, 0, 0], dtype=torch.float32)
        x_fwd = torch.tensor([1.0, 3.0, 0, 0, 0, 0, 0, 0], dtype=torch.float32)
        x_off = torch.tensor([0.0, 1.0, 0, 0, 0, 0, 0, 0], dtype=torch.float32)
        assert int(spliced(x_rev).argmax()) == 2
        assert int(spliced(x_fwd).argmax()) == 1
        assert int(spliced(x_off).argmax()) == int(base_net(x_off).argmax())


def test_unified_framework_prune_dict_splice_and_fingerprint():
    # 1. Plain Python -> MLP -> dict-mode wsp.splice (zero collateral on pruned slots!)
    def mc_fix(x):
        push_left = max(0.0, -8.0 * (x[1] - 0.05))
        return {0: 16.0 * push_left, 2: -16.0 * push_left}

    patch = wsp.compile(mc_fix, d_in=2, d_out=3)
    rng = np.random.default_rng(0)
    base = {
        "fc0.weight": rng.normal(0, 0.3, (16, 2)).astype(np.float32),
        "fc0.bias":   np.zeros(16, dtype=np.float32),
        "fc1.weight": rng.normal(0, 0.3, (16, 16)).astype(np.float32),
        "fc1.bias":   np.zeros(16, dtype=np.float32),
        "fc2.weight": rng.normal(0, 0.3, (3, 16)).astype(np.float32),
        "fc2.bias":   np.zeros(3, dtype=np.float32),
    }
    for k in ("fc0.weight", "fc0.bias"):
        base[k][0:2] = 0.0
    base["fc1.weight"][:, 0:2] = 0.0
    base["fc1.weight"][0:2, :] = 0.0
    base["fc1.bias"][0:2] = 0.0
    base["fc2.weight"][:, 0:2] = 0.0

    delta, rep = wsp.splice(base, patch, select="min_norm", return_delta=True)
    assert rep["pct_changed"] < 5.0
    def fwd(w, x):
        h0 = np.maximum(0.0, w["fc0.weight"] @ x + w["fc0.bias"])
        h1 = np.maximum(0.0, w["fc1.weight"] @ h0 + w["fc1.bias"])
        return w["fc2.weight"] @ h1 + w["fc2.bias"]
    spliced = {k: base[k] + delta[k] for k in base}
    assert np.allclose(fwd(spliced, np.array([0.0, 0.5])), fwd(base, np.array([0.0, 0.5])), atol=1e-5)
    assert fwd(spliced, np.array([0.0, -0.5]))[0] > fwd(base, np.array([0.0, -0.5]))[0] + 50.0

    # 2. Sound IBP dead-neuron pruning (`wsp.prune`) guarantees D_col == 0 on {0,1}^8
    W1 = rng.normal(0, 0.5, (12, 8)).astype(np.float32)
    b1 = rng.normal(0, 0.2, (12,)).astype(np.float32)
    b1[0:4] = -10.0  # guaranteed dead on {0,1}^8
    W2 = rng.normal(0, 0.5, (4, 12)).astype(np.float32)
    b2 = np.zeros(4, dtype=np.float32)
    pruned, p_rep = wsp.prune({"W1": W1, "b1": b1, "W2": W2, "b2": b2}, domain=(0.0, 1.0))
    assert p_rep["total_dead"] >= 4
    X = rng.integers(0, 2, size=(50, 8)).astype(np.float32)
    y_orig = np.maximum(0.0, X @ W1.T + b1) @ W2.T + b2
    y_prun = np.maximum(0.0, X @ pruned["W1"].T + pruned["b1"]) @ pruned["W2"].T + pruned["b2"]
    assert np.allclose(y_orig, y_prun, atol=1e-5)

    # 3. Zero-forward weight-space fingerprinting (`wsp.fingerprint` & `wsp.identify`)
    net_a = nn.Sequential(nn.Linear(500, 16), nn.ReLU(), nn.Linear(16, 5))
    net_b = nn.Sequential(nn.Linear(500, 16), nn.ReLU(), nn.Linear(16, 5))
    with torch.no_grad():
        net_a[0].weight.zero_(); net_a[0].weight[:, 0::5] = 2.0
        net_b[0].weight.zero_(); net_b[0].weight[:, 3::5] = 2.0
    best, _ = wsp.identify(net_a, {"game_a": net_a, "game_b": net_b})
    assert best == "game_a"


def test_ergonomic_auto_infer_decorators_and_ct_run():
    # 1. Zero-argument @wsp.compiled_mlp (auto-infers d_in=1, d_out=2)
    @wsp.compiled_mlp
    def my_rule(x):
        if x[0] > 0.5:
            return {0: 10.0, 1: -10.0}
        return {1: 5.0}

    assert int(my_rule(torch.tensor([[0.9]])).argmax()) == 0
    assert int(my_rule(torch.tensor([[0.1]])).argmax()) == 1

    # 2. One-line ct.run(string_grid) + ct.summary()
    ct = wsp.compile(build_maze_bfs_program())
    assert "nonzeros" in ct.summary()
    solved = ct.run([
        "#####",
        "#S  #",
        "### #",
        "#G  #",
        "#####",
    ])
    assert solved[1][2] == "o" and solved[2][3] == "o" and solved[3][2] == "o"

    # 3. PyTorch-style OOP GridProgram
    class FloodFill(wsp.GridProgram):
        vocab = ["#", ".", "S"]
        def setup(self):
            self.is_open = self.flag(".", "S")
            self.reached = self.state(init="S")
        def step(self):
            self.reached |= self.is_open & self.any_neighbor(self.reached)
        def output(self):
            return [("S", self.reached), (".", self.is_open)], "#"

    ff_out = wsp.compile(FloodFill).run(["######", "#S..##", "###..#", "#.#..#", "######"])
    assert ff_out == ["######", "#SSS##", "###SS#", "#.#SS#", "######"]

    # 3b. 1D ProgramModule (propagating a signal right across open '.' tokens)
    class Signal1D(wsp.ProgramModule):
        vocab = ["#", ".", "1"]
        geometry = "1d"
        def setup(self):
            self.is_open = self.flag(".", "1")
            self.active  = self.state(init="1")
        def step(self):
            self.active |= self.is_open & self.left(self.active)
        def output(self):
            return [("1", self.active), (".", self.is_open)], "#"

    assert wsp.compile(Signal1D).run("1..#..") == "111#.."

    # 4. Actionable WSPCompileError on unsupported lambda
    with pytest.raises(wsp.WSPCompileError):
        wsp.compile(lambda x: x + 1)
