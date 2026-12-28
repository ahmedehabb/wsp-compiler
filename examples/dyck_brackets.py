"""
Dyck-1 Balanced Parentheses Checker (BIG-Bench Hard / LoopedWSP Table 1)
compiled into a 1-Layer Looped Transformer using `IntExpr` (+ 1, - 1, == 0).

Left-to-right running bracket depth scan:
  - '(' increments depth: left_depth + 1
  - ')' decrements depth: left_depth - 1 (or latches `invalid = 1` if left_depth == 0!)
  - Final token predicts BALANCED iff (~invalid AND depth == 0)!
"""

import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import Program, IntExpr, IntMux, compile_program, LoopedTransformerRuntime


def build_dyck1_program(width: int = 4) -> Program:
    prog = Program(name="dyck1_balanced", vocab=["(", ")"], geometry="1d", max_grid_size=64)

    is_open = prog.input_flag("is_open", ["("])
    exists = prog.input_flag("exists", ["(", ")"])

    done = prog.state("done")
    invalid = prog.state("invalid")
    depth = prog.int_state("depth", width=width)
    is_balanced = prog.state("is_balanced")

    # Layer 0: propagate left-to-right depth & invalid flag
    L = prog.read_offset_1d("L", -1, [exists, done, invalid, *depth.bits])
    L_depth = IntExpr([L[f"depth_b{b}"] for b in range(width)])

    is_first = ~L.exists
    ready = ~done & (is_first | L.done)

    # For the leftmost token, prior depth is 0; otherwise L_depth (L_depth is already 0 from NULL!)
    underflow = ~is_open & L_depth.eq(0)
    next_depth_if_ready = IntMux(is_open, L_depth + 1, IntMux(underflow, IntExpr.const(0, width), L_depth - 1))

    prog.update(done, done | is_first | L.done)
    prog.update(invalid, invalid | (ready & (L.invalid | underflow)))
    prog.update_int(depth, IntMux(ready, next_depth_if_ready, depth))

    # Layer 1: compute clean `is_balanced` bit = done & ~invalid & (depth == 0)
    prog.next_layer()
    prog.update(is_balanced, done & ~invalid & depth.eq(0))

    # Readout: token 0 ("(") = INVALID, token 1 (")") = BALANCED
    prog.readout("(", bias=0.5, weights={is_balanced: -1.0})
    prog.readout(")", bias=-0.5, weights={is_balanced: 1.0})
    return prog


def is_dyck1_gt(seq) -> int:
    d = 0
    for ch in seq:
        d += 1 if ch == 0 else -1
        if d < 0:
            return 0
    return 1 if d == 0 else 0


def main():
    t0 = time.time()
    compiled = compile_program(build_dyck1_program(width=4))
    ms = (time.time() - t0) * 1000.0
    print("=" * 72)
    print(f"Compiled '{compiled.name}' in {ms:.2f} ms (2-Layer Looped Transformer!)")
    print(f"  d_model={compiled.d_model}, d_mlp={compiled.d_mlp} | "
          f"total={compiled.total_params():,}, block={compiled.block_params():,}")
    print("=" * 72)

    rt = LoopedTransformerRuntime(compiled, dtype=torch.float64)
    rng = np.random.default_rng(77)

    for L in [8, 16, 24]:
        seqs = []
        # Half guaranteed balanced (random Dyck walk), half random (mostly unbalanced)
        for k in range(30):
            if k < 15:
                s, open_rem, cur = [], L // 2, 0
                for _ in range(L):
                    if open_rem > 0 and (cur == 0 or rng.random() < 0.5):
                        s.append(0); open_rem -= 1; cur += 1
                    else:
                        s.append(1); cur -= 1
                seqs.append(s)
            else:
                seqs.append(rng.integers(0, 2, size=L).tolist())

        X = torch.tensor(seqs, dtype=torch.long)
        Y = torch.tensor([is_dyck1_gt(s) for s in seqs], dtype=torch.long)
        preds = rt(X, num_loops=L + 3, early_stop_tol=1e-9).argmax(dim=-1)[:, -1]
        acc = (preds == Y).float().mean().item() * 100.0
        print(f"  Length L={L:2d} (30 strings, 50% balanced): accuracy = {acc:.1f}%")
        assert acc == 100.0

    print(rt.verify(X[:4], R=28, check_4R=True).summary())


if __name__ == "__main__":
    main()
