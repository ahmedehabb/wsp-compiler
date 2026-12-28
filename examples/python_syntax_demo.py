"""
Plain-Python AST Frontend Demo: write normal Python `if / elif / else / and / or / not`
and compile it directly into exact Looped Transformer weights!

Compiles 1D Running Parity written in plain Python control flow (no `Mux`, no `prog.update`)
and verifies 100.0% exactness on L = 16, 64, 128!
"""

import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import Program, compile_program, LoopedTransformerRuntime
from wsp_compiler.py_frontend import apply_python_step


def build_parity_from_plain_python() -> Program:
    prog = Program(name="python_ast_parity", vocab=["0", "1"], geometry="1d", max_grid_size=256)

    bit = prog.input_flag("bit", ["1"])
    exists = prog.input_flag("exists", ["0", "1"])
    done = prog.state("done")
    par = prog.state("par")
    L = prog.read_offset_1d("L", -1, [exists, done, par])

    # Write normal Python `if / elif / else / and / or / not`!
    @apply_python_step(prog, {"bit": bit, "L": L})
    def step():
        if not done:
            if not L.exists:
                par = bit
                done = 1
            elif L.done:
                par = L.par ^ bit
                done = 1

    prog.readout("0", bias=0.5, weights={par: -1.0})
    prog.readout("1", bias=-0.5, weights={par: 1.0})
    return prog


def main():
    t0 = time.time()
    compiled = compile_program(build_parity_from_plain_python())
    ms = (time.time() - t0) * 1000.0
    print("=" * 72)
    print(f"Compiled plain-Python `@apply_python_step` -> '{compiled.name}' in {ms:.2f} ms!")
    print(f"  d_model={compiled.d_model}, n_heads={compiled.n_heads}, d_mlp={compiled.d_mlp}")
    print(f"  Params: total={compiled.total_params():,} | block={compiled.block_params():,}")
    print("=" * 72)

    rt = LoopedTransformerRuntime(compiled, dtype=torch.float64)
    rng = np.random.default_rng(7)
    for length in [16, 64, 128]:
        X_np = rng.integers(0, 2, size=(20, length), dtype=np.int64)
        Y_np = np.cumsum(X_np, axis=1) % 2
        preds = rt(torch.tensor(X_np), num_loops=length + 5, early_stop_tol=1e-9).argmax(dim=-1).numpy()
        exact = np.all(preds == Y_np, axis=1).mean() * 100.0
        print(f"  Length L={length:3d}: exact = {exact:.1f}%")
        assert exact == 100.0

    print(rt.verify(torch.tensor(rng.integers(0, 2, size=(4, 32), dtype=np.int64)), R=40, check_4R=True).summary())


if __name__ == "__main__":
    main()
