"""
Arbitrary-Topology Graph Shortest-Path BFS -> 2-Layer Looped Transformer!
=========================================================================
NO 2D grid! NO hardcoded geometry!
Solves exact shortest-path BFS with full path reconstruction on ANY arbitrary
directed or undirected graph passed as Node tokens + Edge tokens `(u -> v)`:
  - Node tokens: `N_{u}` (normal), `S_{u}` (Start), `G_{u}` (Goal) for u ∈ 0..7
  - Edge tokens: `E_{u}_{v}` for any directed edge u -> v

How the 2-Layer Looped Transformer works (pure relational attention!):
  - Layer 1 (Nodes -> Edges via `read_match`):
      * Every Edge `(u -> v)` looks up Node `v`'s `vis` flag -> sets `edge_vis = 1`
      * Every Edge `(u -> v)` looks up Node `u`'s `(on_path, parent_id)` -> sets
        `edge_path = 1` iff Node `u` is `on_path` AND `u.parent_id == v`!
  - Layer 2 (Edges -> Nodes via `read_any_in_group_bits`):
      * Node `u` checks which neighbors `v ∈ 0..7` have an active `edge_vis` edge `(u -> v)`.
      * If unvisited and any neighbor is visited, Node `u` flips `vis: 0 -> 1` and saves
        the smallest visited neighbor `v` as `parent_id` (exact deterministic tie-break!).
      * Node `v` checks if any incoming edge `(u -> v)` has `edge_path == 1` -> flips `on_path: 0 -> 1`!

Exact fixed point `|dh| = 0.0`, `min_snap_margin = 0.500`, `R / 2R / 4R` invariant!
"""
from __future__ import annotations
import os, sys, time, random
from collections import deque
from typing import List, Tuple
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import Program, compile_program, LoopedTransformerRuntime, IntExpr, Const
from wsp_compiler.ir import DisjointOr


def build_general_graph_bfs_program(max_nodes: int = 8, max_tokens: int = 40) -> Program:
    assert max_nodes == 8, "3-bit node IDs support up to 8 nodes (0..7)"
    vocab = []
    # Node tokens: N_0..N_7, S_0..S_7, G_0..G_7, P_0..P_7 (P_u = output readout: node u on shortest path!)
    for pfx in ("N", "S", "G", "P"):
        for u in range(max_nodes):
            vocab.append(f"{pfx}_{u}")
    # Edge tokens: E_u_v (directed edge u -> v)
    for u in range(max_nodes):
        for v in range(max_nodes):
            vocab.append(f"E_{u}_{v}")

    prog = Program(name="general_graph_bfs", vocab=vocab, geometry="1d", max_grid_size=max_tokens)

    is_node = prog.input_flag("is_node", [t for t in vocab if t[0] in ("N", "S", "G", "P")])
    is_edge = prog.input_flag("is_edge", [t for t in vocab if t.startswith("E_")])
    is_start = prog.input_flag("is_start", [t for t in vocab if t.startswith("S_")])
    is_goal = prog.input_flag("is_goal", [t for t in vocab if t.startswith("G_")])

    # Fixed 3-bit endpoint IDs:
    #   Node u: u_id = u, v_id = u
    #   Edge (u -> v): u_id = u, v_id = v
    def _u_of(t: str) -> int:
        return int(t.split("_")[1])
    def _v_of(t: str) -> int:
        parts = t.split("_")
        return int(parts[2]) if parts[0] == "E" else int(parts[1])

    u_bits = [prog.input_flag(f"u_b{b}", [t for t in vocab if (_u_of(t) >> b) & 1]) for b in range(3)]
    v_bits = [prog.input_flag(f"v_b{b}", [t for t in vocab if (_v_of(t) >> b) & 1]) for b in range(3)]
    u_id = IntExpr(u_bits)
    v_id = IntExpr(v_bits)

    # Constant 1 flag for matching `is_node == 1` in `read_match`!
    always_1 = prog.input_flag("always_1", vocab)

    # Mutable state on Nodes:
    vis = prog.state("vis", init_chars=[f"G_{u}" for u in range(max_nodes)])
    on_path = prog.state("on_path", init_chars=[f"S_{u}" for u in range(max_nodes)])
    # One-hot parent pointer `par_0..par_7` on Nodes (clean, zero bit-mux overhead!)
    par = [prog.state(f"par_{v}") for v in range(max_nodes)]

    # Mutable state on Edges (relayed from Layer 1 -> Layer 2):
    edge_vis = [prog.state(f"ev_{v}") for v in range(max_nodes)]  # 1 on Edge(u->v) iff v is visited
    edge_path = prog.state("edge_path")                           # 1 on Edge(u->v) iff u is on_path & u.par_v == 1

    # =========================================================================
    # LAYER 1 (Nodes -> Edges): Edge(u->v) reads Node v's `vis` & Node u's `(on_path, par)`
    # =========================================================================
    rd_v = prog.read_match(
        "rd_v",
        query_bits=[always_1, *v_bits],
        key_bits=[is_node, *u_bits],
        fields=[vis],
    )
    rd_u = prog.read_match(
        "rd_u",
        query_bits=[always_1, *u_bits],
        key_bits=[is_node, *u_bits],
        fields=[on_path, *par],
    )

    for v in range(max_nodes):
        v_eq = v_id.eq(v)
        prog.update(edge_vis[v], is_edge & v_eq & rd_v.vis)

    # Edge (u -> v) is on_path iff u is on_path AND u's parent is v!
    u_points_to_v = DisjointOr(*[v_id.eq(v) & rd_u[f"par_{v}"] for v in range(max_nodes)])
    prog.update(edge_path, is_edge & rd_u.on_path & u_points_to_v)

    # =========================================================================
    # LAYER 2 (Edges -> Nodes): Node u aggregates active outgoing edges `(u -> v)`
    # =========================================================================
    prog.next_layer()
    via = [
        prog.read_any_in_group_bits(f"via_{v}", group_bits=u_bits, flag=edge_vis[v])[f"ev_{v}"]
        for v in range(max_nodes)
    ]
    in_path = prog.read_any_in_group_bits("in_path", group_bits=v_bits, flag=edge_path).edge_path

    # Node u becomes visited if ANY outgoing neighbor v is visited
    any_via = via[0]
    for v in range(1, max_nodes):
        any_via = any_via | via[v]
    prog.update(vis, vis | (is_node & any_via))

    # Deterministic lexicographic tie-break: first time Node u becomes visited, lock `par_v` to smallest v!
    for v in range(max_nodes):
        no_smaller = via[v]
        for k in range(v):
            no_smaller = no_smaller & ~via[k]
        prog.update(par[v], par[v] | (is_node & ~vis & no_smaller))

    # Path trace: Node v flips `on_path` if pointed to by an `on_path` incoming edge!
    prog.update(on_path, on_path | (is_node & in_path))

    # Readout: on Node tokens, output "S_u" / "G_u" / "P_u" (if on_path) / "N_u"
    for u in range(max_nodes):
        # Match u_id == u with binary weights
        uw = {u_bits[b]: (4.0 if ((u >> b) & 1) else -4.0) for b in range(3)}
        ub = -2.0 * sum((u >> b) & 1 for b in range(3))
        prog.readout(f"N_{u}", bias=ub + 1.0, weights={**uw, is_node: 6.0, is_start: -10.0, is_goal: -10.0, on_path: -5.0})
        prog.readout(f"S_{u}", bias=ub + 0.0, weights={**uw, is_start: 14.0})
        prog.readout(f"G_{u}", bias=ub + 0.0, weights={**uw, is_goal: 14.0})
        prog.readout(f"P_{u}", bias=ub + 0.5, weights={**uw, is_node: 6.0, on_path: 5.0, is_start: -10.0, is_goal: -10.0})

    return prog


def ref_graph_bfs(n_nodes: int, edges: List[Tuple[int, int]], start: int, goal: int):
    """Exact reference BFS from goal -> start with lexicographic smallest-neighbor tie-break."""
    adj = [[] for _ in range(n_nodes)]
    rev = [[] for _ in range(n_nodes)]
    for u, v in edges:
        adj[u].append(v)
        rev[v].append(u)
    vis = [False] * n_nodes
    par = [-1] * n_nodes
    vis[goal] = True
    frontier = [goal]
    while frontier:
        # Parallel wave (matches Transformer!)
        nxt = []
        for u in range(n_nodes):
            if not vis[u]:
                cands = [v for v in adj[u] if vis[v]]
                if cands:
                    nxt.append((u, min(cands)))
        if not nxt:
            break
        for u, best_v in nxt:
            vis[u] = True
            par[u] = best_v
        frontier = [u for u, _ in nxt]
    on_path = {start}
    cur = start
    while cur != goal and par[cur] != -1:
        cur = par[cur]
        on_path.add(cur)
    return vis, on_path


def encode_graph(vocab, n_nodes: int, edges: List[Tuple[int, int]], start: int, goal: int):
    c2i = {c: i for i, c in enumerate(vocab)}
    toks = []
    for u in range(n_nodes):
        if u == start: toks.append(c2i[f"S_{u}"])
        elif u == goal: toks.append(c2i[f"G_{u}"])
        else: toks.append(c2i[f"N_{u}"])
    for u, v in edges:
        toks.append(c2i[f"E_{u}_{v}"])
    return torch.tensor([toks], dtype=torch.long)


def main():
    t0 = time.perf_counter()
    ct = compile_program(build_general_graph_bfs_program(max_nodes=8, max_tokens=40))
    dt = (time.perf_counter() - t0) * 1000
    rt = LoopedTransformerRuntime(ct, dtype=torch.float64)
    print(f"Compiled General Arbitrary-Graph BFS Transformer in {dt:.1f} ms")
    print(f"  D={ct.d_model}, L={len(ct.layers)}, params={ct.total_params():,} ({ct.nonzero_params():,} nz)")

    rng = random.Random(42)
    ok = 0
    for trial in range(50):
        n = rng.randint(4, 8)
        edges = []
        for u in range(n):
            for v in range(n):
                if u != v and rng.random() < 0.28 and len(edges) < 28:
                    edges.append((u, v))
        s, g = rng.sample(range(n), 2)
        X = encode_graph(ct.vocab, n, edges, s, g)
        out = rt(X, num_loops=20, early_stop_tol=1e-9).argmax(dim=-1)[0][:n].tolist()
        pred_path = {u for u in range(n) if ct.vocab[out[u]][0] in ("S", "P") or (ct.vocab[out[u]][0] == "G" and False)}
        # Read exact `on_path` from readout: S_s, P_u, and G_g (if reachable)
        vis_ref, path_ref = ref_graph_bfs(n, edges, s, g)
        # Check every node's readout token matches expected!
        exp_toks = [
            f"S_{u}" if u == s else (f"G_{u}" if u == g else (f"P_{u}" if u in path_ref else f"N_{u}"))
            for u in range(n)
        ]
        got_toks = [ct.vocab[out[u]] for u in range(n)]
        if got_toks == exp_toks:
            ok += 1
        else:
            print(f"  FAIL trial {trial}: got={got_toks}, exp={exp_toks}")

    print(f"  50 random arbitrary graphs (4..8 nodes, cycles/disconnected/multi-path): {ok}/50 ({100*ok/50:.0f}%)")
    X_sample = encode_graph(ct.vocab, 7, [(0,1),(1,2),(2,6),(0,3),(3,4),(4,5),(5,6),(1,4)], 0, 6)
    rep = rt.verify(X_sample, R=16)
    print(f"  Formal verify: {rep}")
    assert ok == 50 and rep.fixed_point_reached_all and rep.invariant_R_2R_4R
    print("\nALL 50 ARBITRARY-TOPOLOGY GRAPHS SOLVED 100.0% EXACTLY BY A 2-LAYER TRANSFORMER!")


if __name__ == "__main__":
    main()
