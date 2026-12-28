"""
1D Running Parity (XOR Prefix Scan) compiled into a 1-Layer Looped Transformer.
"""

import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import Program, compile_program, LoopedTransformerRuntime


def build_parity_program() -> Program:
    prog = Program(name="running_parity_1d", vocab=["0", "1"], geometry="1d", max_grid_size=256)

    bit = prog.input_flag("bit", ["1"])
    exists = prog.input_flag("exists", ["0", "1"])

    done = prog.state("done")
    par = prog.state("par")

    left = prog.read_offset_1d("L", -1, [exists, done, par])

    is_first = ~left.exists
    ready = ~done & (is_first | left.done)

    prog.update(done, done | is_first | left.done)
    val_if_first = is_first & bit
    val_if_mid = left.done & (left.par ^ bit)
    prog.update(par, par | (ready & (val_if_first | val_if_mid)))

    prog.readout("0", bias=0.5, weights={par: -1.0})
    prog.readout("1", bias=-0.5, weights={par: 1.0})
    return prog


def main():
    t0 = time.time()
    compiled = compile_program(build_parity_program())
    ms = (time.time() - t0) * 1000.0
    print(f"Compiled '{compiled.name}' in {ms:.2f} ms | "
          f"d_model={compiled.d_model}, n_heads={compiled.n_heads}, d_mlp={compiled.d_mlp} | "
          f"total={compiled.total_params():,}, block={compiled.block_params():,}")

    rt = LoopedTransformerRuntime(compiled, dtype=torch.float64)
    rng = np.random.default_rng(42)
    for L in [16, 64, 128]:
        X_np = rng.integers(0, 2, size=(20, L), dtype=np.int64)
        Y_np = np.cumsum(X_np, axis=1) % 2
        preds = rt(torch.tensor(X_np), num_loops=L + 5, early_stop_tol=1e-9).argmax(dim=-1)
        exact = (preds == torch.tensor(Y_np)).all(dim=-1).float().mean().item() * 100.0
        print(f"  L={L:3d}: prefix-exact = {exact:.1f}%")

    rep = rt.verify(torch.tensor(rng.integers(0, 2, size=(4, 32), dtype=np.int64)), R=40, check_4R=True)
    print(rep.summary())


if __name__ == "__main__":
    main()
