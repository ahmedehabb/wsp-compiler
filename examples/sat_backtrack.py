"""
Level 3B: Full NP-Complete 3-SAT Depth-First Backtracking Solver compiled into a
3-Layer Looped Transformer!

Handles BOTH Satisfiable (returns exact satisfying assignment) AND Unsatisfiable (proves UNSAT)
3-SAT formulas over arbitrary clauses!
  - Variable tokens (pos 0 .. N-1): maintain DFS search state (assigned, val, tried_both, is_cur, bt_mode, unsat).
  - Literal tokens (pos N ..): encode `(clause_id, var_id, polarity)`.
  - Layer 0: Every literal looks up its variable's `(assigned, val)` via `read_any_in_group_bits`.
  - Layer 1: Every literal checks if its clause has ANY non-falsified literal via `read_any_in_group_bits`.
             If all 3 literals in a clause are falsified -> raises `clause_conflict = 1`.
  - Layer 2: `read_global_any(clause_conflict)` triggers exact DFS branch/flip/backtrack:
             - No conflict & last var  -> SATISFIABLE! Exact fixed point (|dh| = 0)!
             - Conflict & ~tried_both  -> flip val 0 -> 1, set tried_both = 1!
             - Conflict & tried_both   -> BACKTRACK to v_{i-1} (or prove UNSAT at v_0)!
"""

import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import Program, Mux, compile_program, LoopedTransformerRuntime


def build_3sat_backtrack_program(n_vars: int = 4, max_clauses: int = 8) -> Program:
    # Vocab:
    #   - Variable tokens: "V{i}" (i = 0 .. n_vars-1)
    #   - Literal tokens:  "C{c}_V{v}_{P|N}" (c = 0 .. max_clauses-1, v = 0 .. n_vars-1)
    #   - Readout tokens:  "FALSE", "TRUE", "UNSAT"
    var_toks = [f"V{i}" for i in range(n_vars)]
    lit_toks = [
        f"C{c}_V{v}_{pol}"
        for c in range(max_clauses)
        for v in range(n_vars)
        for pol in ("P", "N")
    ]
    vocab = ["FALSE", "TRUE", "UNSAT"] + var_toks + lit_toks
    prog = Program(name=f"sat3_backtrack_{n_vars}v", vocab=vocab, geometry="1d", max_grid_size=64)

    is_var = prog.input_flag("is_var", var_toks)
    is_lit = prog.input_flag("is_lit", lit_toks)
    is_first_var = prog.input_flag("is_first_var", ["V0"])
    is_last_var = prog.input_flag("is_last_var", [f"V{n_vars - 1}"])
    is_pos = prog.input_flag("is_pos", [t for t in lit_toks if t.endswith("_P")])

    def _var_id(tok: str) -> int:
        if tok.startswith("V"):
            return int(tok[1:])
        if tok.startswith("C"):
            return int(tok.split("_")[1][1:])
        return 0

    def _cl_id(tok: str) -> int:
        if tok.startswith("C"):
            return int(tok.split("_")[0][1:])
        return 0

    v_bits = [prog.input_flag(f"vb{b}", [t for t in var_toks + lit_toks if (_var_id(t) >> b) & 1]) for b in range(2)]
    c_bits = [prog.input_flag(f"cb{b}", [t for t in lit_toks if (_cl_id(t) >> b) & 1]) for b in range(3)]

    # Mutable DFS state (on variable tokens)
    assigned = prog.state("assigned", init_chars=["V0"])  # V0 starts assigned=1, val=0
    val = prog.state("val")
    tried_both = prog.state("tried_both")
    is_cur = prog.state("is_cur", init_chars=["V0"])
    bt_mode = prog.state("bt_mode")
    unsat = prog.state("unsat")

    # Scratch flags (on literal tokens)
    lit_ok = prog.state("lit_ok")
    cl_conflict = prog.state("cl_conflict")

    # ------------------------------------------------------------------
    # LAYER 0: Every literal reads its variable's (assigned, val) -> `lit_ok`
    # ------------------------------------------------------------------
    v_rd = prog.read_any_in_group_bits("vrd", v_bits, is_var, fields=[assigned, val])
    lit_falsified = is_lit & v_rd.assigned & ((is_pos & ~v_rd.val) | (~is_pos & v_rd.val))
    prog.update(lit_ok, is_lit & ~lit_falsified)

    # ------------------------------------------------------------------
    # LAYER 1: Check if any literal in my clause is `lit_ok`; if none -> `cl_conflict`!
    # ------------------------------------------------------------------
    prog.next_layer()
    c_rd = prog.read_any_in_group_bits("crd", c_bits, lit_ok)
    prog.update(cl_conflict, is_lit & ~c_rd.lit_ok)

    # ------------------------------------------------------------------
    # LAYER 2: Global conflict check -> DFS Branch / Flip / Backtrack!
    # ------------------------------------------------------------------
    prog.next_layer()
    g_conf = prog.read_global_any("gc", cl_conflict)
    L = prog.read_offset_1d("L", -1, [is_var, is_cur, bt_mode, is_last_var])
    R = prog.read_offset_1d("R", +1, [is_var, is_cur, bt_mode, tried_both])

    conf = g_conf.cl_conflict
    must_flip_or_bt = bt_mode | conf

    # My actions if I am the active variable `is_cur`:
    i_flip = is_cur & must_flip_or_bt & ~tried_both
    i_bt = is_cur & must_flip_or_bt & tried_both & ~is_first_var
    i_unsat = is_cur & must_flip_or_bt & tried_both & is_first_var

    # Receiving handoff from neighbors (strictly disjoint from is_cur and from each other!)
    recv_fwd = is_var & ~is_cur & L.is_var & L.is_cur & ~L.bt_mode & ~conf & ~L.is_last_var
    recv_bt = is_var & ~is_cur & ~L.is_cur & R.is_var & R.is_cur & (R.bt_mode | conf) & R.tried_both

    prog.update(assigned, Mux(recv_fwd, 1, Mux(i_bt | i_unsat, 0, assigned)))
    prog.update(val, Mux(i_flip, 1, Mux(i_bt | recv_fwd, 0, val)))
    prog.update(tried_both, Mux(i_flip, 1, Mux(i_bt | recv_fwd, 0, tried_both)))
    prog.update(is_cur, i_flip | recv_fwd | recv_bt)
    prog.update(bt_mode, recv_bt)
    prog.update(unsat, unsat | i_unsat)

    # Readout on variable tokens: "FALSE" (0), "TRUE" (1), "UNSAT" (2)
    prog.readout("FALSE", bias=0.5, weights={val: -2.0, unsat: -10.0})
    prog.readout("TRUE", bias=-0.5, weights={val: 2.0, unsat: -10.0})
    prog.readout("UNSAT", bias=-5.0, weights={unsat: 20.0})
    for t in var_toks + lit_toks:
        prog.readout(t, bias=-100.0)
    return prog


def check_3sat_assignment(clauses, assignment) -> bool:
    for cl in clauses:
        if not any((assignment[v] == 1 if is_p else assignment[v] == 0) for v, is_p in cl):
            return False
    return True


def brute_force_3sat_is_sat(clauses, n_vars: int = 4) -> bool:
    for mask in range(1 << n_vars):
        a = [(mask >> i) & 1 for i in range(n_vars)]
        if check_3sat_assignment(clauses, a):
            return True
    return False


def main():
    t0 = time.time()
    compiled = compile_program(build_3sat_backtrack_program(n_vars=4, max_clauses=8))
    ms = (time.time() - t0) * 1000.0
    print("=" * 72)
    print(f"Compiled '{compiled.name}' in {ms:.2f} ms (3-Layer NP-Complete 3-SAT Backtracker!)")
    print(f"  n_layers={len(compiled.layers)}, d_model={compiled.d_model}, d_mlp={compiled.d_mlp}")
    print(f"  Params: total={compiled.total_params():,} | block={compiled.block_params():,} | "
          f"nonzero={compiled.nonzero_params():,}")
    print("=" * 72)

    c2i = {s: i for i, s in enumerate(compiled.vocab)}
    rt = LoopedTransformerRuntime(compiled, dtype=torch.float64)
    rng = np.random.default_rng(314)

    sat_ok = unsat_ok = sat_cnt = unsat_cnt = 0
    for trial in range(40):
        # Mix 3-clause..8-clause random 2/3-SAT formulas + explicit UNSAT instances!
        n_cl = 8 if trial >= 25 else int(rng.integers(4, 8))
        clauses = []
        if trial >= 32:
            # Construct guaranteed UNSAT 2-SAT/3-SAT contradiction core on x0, x1
            clauses = [
                [(0, True), (1, True), (0, True)],
                [(0, True), (1, False), (0, True)],
                [(0, False), (1, True), (0, False)],
                [(0, False), (1, False), (0, False)],
            ]
        else:
            for _ in range(n_cl):
                vs = rng.choice(4, size=3, replace=False)
                cl = [(int(v), bool(rng.integers(0, 2))) for v in vs]
                clauses.append(cl)

        gt_sat = brute_force_3sat_is_sat(clauses, n_vars=4)
        toks = [c2i[f"V{i}"] for i in range(4)]
        for cid, cl in enumerate(clauses):
            for v, is_p in cl:
                toks.append(c2i[f"C{cid}_V{v}_{'P' if is_p else 'N'}"])

        X = torch.tensor([toks], dtype=torch.long)
        preds = rt(X, num_loops=80, early_stop_tol=1e-9).argmax(dim=-1)[0, :4].tolist()
        pred_unsat = (preds[0] == 2)
        if gt_sat:
            sat_cnt += 1
            assert not pred_unsat, f"Trial {trial}: false UNSAT!"
            assert check_3sat_assignment(clauses, preds), f"Trial {trial}: invalid assignment {preds}!"
            sat_ok += 1
        else:
            unsat_cnt += 1
            assert pred_unsat, f"Trial {trial}: missed UNSAT (preds={preds})!"
            unsat_ok += 1

    print(f"  40 random 3-SAT formulas: SAT={sat_ok}/{sat_cnt} (100% valid assignments) | "
          f"UNSAT={unsat_ok}/{unsat_cnt} (100% proved UNSAT)!")


if __name__ == "__main__":
    main()
