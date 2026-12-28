"""
9x9 Sudoku Constraint Propagation Solver (Naked Singles) compiled into a
1-Layer Looped Transformer using `read_any_in_group` across rows, cols, and 3x3 boxes.
"""

import os
import sys
import time
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import Program, AllOf, compile_program, LoopedTransformerRuntime


def build_sudoku_propagator() -> Program:
    vocab = [".", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
    digits = [str(d) for d in range(1, 10)]
    prog = Program(name="sudoku_9x9_propagator", vocab=vocab, geometry="2d", max_grid_size=9)

    solved = prog.state("solved", init_chars=digits)
    is_d = {d: prog.state(f"d{d}", init_chars=[d]) for d in digits}
    elim = {d: prog.state(f"elim_{d}") for d in digits}

    for d in digits:
        r_has = prog.read_any_in_group(f"row_{d}", "row", is_d[d])[f"d{d}"]
        c_has = prog.read_any_in_group(f"col_{d}", "col", is_d[d])[f"d{d}"]
        b_has = prog.read_any_in_group(f"box_{d}", "box3", is_d[d])[f"d{d}"]
        prog.update(elim[d], elim[d] | (~solved & (r_has | c_has | b_has)))

    forced_list = []
    for d in digits:
        others_elim = AllOf(*[elim[o] for o in digits if o != d])
        forced_d = ~solved & ~elim[d] & others_elim
        forced_list.append(forced_d)
        prog.update(is_d[d], is_d[d] | forced_d)

    any_forced = forced_list[0]
    for f in forced_list[1:]:
        any_forced = any_forced | f
    prog.update(solved, solved | any_forced)

    prog.readout(".", bias=0.5, weights={solved: -2.0})
    for d in digits:
        prog.readout(d, bias=0.0, weights={is_d[d]: 5.0})
    return prog


SAMPLE_PUZZLE = (
    "53..7...."
    "6..195..."
    ".98....6."
    "8...6...3"
    "4..8.3..1"
    "7...2...6"
    ".6....28."
    "...419..5"
    "....8..79"
)

SAMPLE_ANSWER = (
    "534678912"
    "672195348"
    "198342567"
    "859761423"
    "426853791"
    "713924856"
    "961537284"
    "287419635"
    "345286179"
)


def main():
    t0 = time.time()
    compiled = compile_program(build_sudoku_propagator())
    ms = (time.time() - t0) * 1000.0
    print(f"Compiled '{compiled.name}' in {ms:.2f} ms | "
          f"d_model={compiled.d_model}, n_heads={compiled.n_heads}, d_mlp={compiled.d_mlp} | "
          f"total={compiled.total_params():,}, block={compiled.block_params():,}")

    c2i = {c: i for i, c in enumerate(compiled.vocab)}
    X = torch.tensor([[c2i[c] for c in SAMPLE_PUZZLE]], dtype=torch.long).view(1, 9, 9)
    Y = torch.tensor([[c2i[c] for c in SAMPLE_ANSWER]], dtype=torch.long).view(1, 81)

    rt = LoopedTransformerRuntime(compiled, dtype=torch.float64)
    print(rt.verify(X, R=25, check_4R=True).summary())
    pred = rt(X, num_loops=25, early_stop_tol=1e-9).argmax(dim=-1)
    assert bool((pred == Y).all().item()), "Sudoku mismatch!"
    print("  9x9 Sudoku exact solve: 100.00%!")


if __name__ == "__main__":
    main()
