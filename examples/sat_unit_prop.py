"""
Horn-SAT / Implication Chain Unit Propagation compiled into a 1-Layer Looped Transformer
using fully general `read_any_in_group_bits` (arbitrary binary group IDs, zero grid geometry!).

Each token is a literal occurrence `(clause_id, var_id, is_pos, init_true)` in a SAT formula:
  - A Horn clause has 1 positive literal (`head`) and >= 0 negative literals (`body`):
    e.g., `(x0 AND x1) -> x2` is represented by tokens in clause `c`:
      (c, x0, neg), (c, x1, neg), (c, x2, pos)
  - Each loop:
      1. `var_is_true`: checks `read_any_in_group_bits(var_id, val_true)` across all tokens of the same variable.
      2. `clause_has_false_body`: checks `read_any_in_group_bits(clause_id, is_neg & ~val_true)` across all tokens in the same clause!
      3. If a positive head literal's clause has NO false body literal (`~clause_has_false_body`),
         that variable is forced TRUE (`val_true |= is_pos & ~clause_has_false_body`)!
  - Converges to an exact fixed point (`|dh| = 0`) computing the exact minimal Horn-SAT model!
"""

import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import Program, compile_program, LoopedTransformerRuntime


def build_horn_sat_program(n_clauses: int = 4, n_vars: int = 4) -> Program:
    # Token format: "c{clause}_v{var}_{pos|neg}_{0|1}"
    vocab = [
        f"c{c}_v{v}_{p}_{t}"
        for c in range(n_clauses)
        for v in range(n_vars)
        for p in ("pos", "neg")
        for t in (0, 1)
    ]
    prog = Program(name="horn_sat_unit_prop", vocab=vocab, geometry="1d", max_grid_size=32)

    c_bits = [
        prog.input_flag(f"c{b}", [s for s in vocab if (int(s.split("_")[0][1:]) >> b) & 1])
        for b in range(2)
    ]
    v_bits = [
        prog.input_flag(f"v{b}", [s for s in vocab if (int(s.split("_")[1][1:]) >> b) & 1])
        for b in range(2)
    ]
    is_pos = prog.input_flag("is_pos", [s for s in vocab if "_pos_" in s])
    is_neg = prog.input_flag("is_neg", [s for s in vocab if "_neg_" in s])

    val_true = prog.state("val_true", init_chars=[s for s in vocab if s.endswith("_1")])
    unsat_body = prog.state("unsat_body")  # 1 if this token is a negative literal whose var is still False

    # Layer 0: propagate variable truth across all occurrences of the same variable + mark unsat body literals
    var_rd = prog.read_any_in_group_bits("var_t", v_bits, val_true)
    prog.update(val_true, val_true | var_rd.val_true)
    prog.update(unsat_body, is_neg & ~(val_true | var_rd.val_true))

    # Layer 1: check if ANY negative body literal in my clause is still False; if none -> fire head!
    prog.next_layer()
    cl_rd = prog.read_any_in_group_bits("cl_u", c_bits, unsat_body)
    prog.update(val_true, val_true | (is_pos & ~cl_rd.unsat_body))

    prog.readout(vocab[0], bias=0.5, weights={val_true: -1.0})   # False
    prog.readout(vocab[1], bias=-0.5, weights={val_true: 1.0})   # True
    return prog


def solve_horn_ground_truth(clauses, n_vars=4):
    """Exact minimal model of Horn clauses: list of (body_vars, head_var)."""
    vals = [0] * n_vars
    changed = True
    while changed:
        changed = False
        for body, head in clauses:
            if all(vals[v] == 1 for v in body) and vals[head] == 0:
                vals[head] = 1
                changed = True
    return vals


def main():
    t0 = time.time()
    compiled = compile_program(build_horn_sat_program(n_clauses=4, n_vars=4))
    ms = (time.time() - t0) * 1000.0
    print("=" * 72)
    print(f"Compiled '{compiled.name}' in {ms:.2f} ms (Arbitrary Binary Group IDs!)")
    print(f"  n_layers={len(compiled.layers)}, d_model={compiled.d_model}, d_mlp={compiled.d_mlp}")
    print(f"  Params: total={compiled.total_params():,} | block={compiled.block_params():,} | "
          f"nonzero={compiled.nonzero_params():,}")
    print("=" * 72)

    c2i = {s: i for i, s in enumerate(compiled.vocab)}
    rt = LoopedTransformerRuntime(compiled, dtype=torch.float64)

    rng = np.random.default_rng(99)
    n_ok = 0
    n_tests = 40
    for _ in range(n_tests):
        # Generate 4 random Horn clauses over 4 vars (at least 1 unit fact)
        clauses = []
        unit_v = int(rng.integers(0, 4))
        clauses.append(([], unit_v))
        for _c in range(3):
            head = int(rng.integers(0, 4))
            body = [int(v) for v in rng.choice(4, size=int(rng.integers(1, 3)), replace=False) if v != head]
            clauses.append((body, head))

        gt = solve_horn_ground_truth(clauses, n_vars=4)
        # Encode as shuffled sequence of literal tokens (position-independent!)
        toks, expected = [], []
        for cid, (body, head) in enumerate(clauses):
            toks.append(c2i[f"c{cid}_v{head}_pos_0"])
            expected.append(gt[head])
            for bv in body:
                toks.append(c2i[f"c{cid}_v{bv}_neg_0"])
                expected.append(gt[bv])
        perm = rng.permutation(len(toks))
        X = torch.tensor([[toks[i] for i in perm]], dtype=torch.long)
        Y = torch.tensor([[expected[i] for i in perm]], dtype=torch.long)

        preds = rt(X, num_loops=8, early_stop_tol=1e-9).argmax(dim=-1)
        if bool((preds == Y).all().item()):
            n_ok += 1

    print(f"  {n_tests} random shuffled Horn-SAT instances: {n_ok}/{n_tests} ({100.0*n_ok/n_tests:.1f}%) exact!")
    assert n_ok == n_tests


if __name__ == "__main__":
    main()
