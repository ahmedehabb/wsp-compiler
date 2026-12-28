"""
Level 2B: 2D Longest Common Subsequence (LCS) Dynamic Programming (CLRS-Text / LoopedWSP Table 1!)
compiled into a 2-Layer Looped Transformer using `IntExpr`, `sat_add`, and `IntMax`!

Given two strings A (length H) and B (length W):
  - Token (r, c) has char "M" if A[r] == B[c], else ".".
  - Each loop computes the exact 2D DP recurrence:
      dp[r, c] = (dp[r-1, c-1] + 1)  if A[r] == B[c]
                 else max(dp[r-1, c], dp[r, c-1])
  - Out-of-bounds (r=0 or c=0) reads NULL -> exact 0 base case!
  - Converges in H + W loops to the exact LCS DP table at EVERY cell (r, c)!
"""

import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import Program, IntExpr, IntMux, IntMax, compile_program, LoopedTransformerRuntime


def build_lcs_dp_program(width: int = 4) -> Program:
    max_val = (1 << width) - 1
    vocab = [".", "M"] + [f"v{k}" for k in range(max_val + 1)]
    prog = Program(name="lcs_2d_dp", vocab=vocab, geometry="2d", max_grid_size=16)

    is_match = prog.input_flag("is_match", ["M"])

    dp = prog.int_state("dp", width=width)
    max_UL = prog.int_state("max_UL", width=width)
    diag_p1 = prog.int_state("diag_p1", width=width)

    # Layer 0: Read Up (r-1, c), Left (r, c-1), Diag (r-1, c-1) — OOB NULL cleanly returns 0!
    U = prog.read_offset_2d("U", -1, 0, list(dp.bits))
    L = prog.read_offset_2d("L", 0, -1, list(dp.bits))
    UL = prog.read_offset_2d("UL", -1, -1, list(dp.bits))

    dp_U = IntExpr([U[f"dp_b{b}"] for b in range(width)])
    dp_L = IntExpr([L[f"dp_b{b}"] for b in range(width)])
    dp_UL = IntExpr([UL[f"dp_b{b}"] for b in range(width)])

    prog.update_int(max_UL, IntMax(dp_U, dp_L))
    prog.update_int(diag_p1, dp_UL.sat_add(1))

    # Layer 1: Select dp[r, c] = is_match ? (dp[r-1, c-1] + 1) : max(dp[r-1, c], dp[r, c-1])
    prog.next_layer()
    prog.update_int(dp, IntMux(is_match, diag_p1, max_UL))

    for v in range(max_val + 1):
        w = {}
        bias = 0.0
        for b in range(width):
            if (v >> b) & 1:
                w[dp.bits[b]] = 2.0
                bias -= 1.0
            else:
                w[dp.bits[b]] = -2.0
                bias += 1.0
        prog.readout(f"v{v}", bias=bias, weights=w)
    prog.readout(".", bias=-100.0)
    prog.readout("M", bias=-100.0)
    return prog


def lcs_dp_gt(a: str, b: str) -> np.ndarray:
    H, W = len(a), len(b)
    dp = np.zeros((H, W), dtype=np.int64)
    for r in range(H):
        for c in range(W):
            if a[r] == b[c]:
                dp[r, c] = (dp[r - 1, c - 1] if r > 0 and c > 0 else 0) + 1
            else:
                up = dp[r - 1, c] if r > 0 else 0
                left = dp[r, c - 1] if c > 0 else 0
                dp[r, c] = max(up, left)
    return dp


def main():
    t0 = time.time()
    compiled = compile_program(build_lcs_dp_program(width=4))
    ms = (time.time() - t0) * 1000.0
    print("=" * 72)
    print(f"Compiled '{compiled.name}' in {ms:.2f} ms (2-Layer 2D LCS Dynamic Programming!)")
    print(f"  n_layers={len(compiled.layers)}, d_model={compiled.d_model}, d_mlp={compiled.d_mlp}")
    print(f"  Params: total={compiled.total_params():,} | block={compiled.block_params():,} | "
          f"nonzero={compiled.nonzero_params():,}")
    print("=" * 72)

    rt = LoopedTransformerRuntime(compiled, dtype=torch.float64)
    rng = np.random.default_rng(55)
    alphabet = list("ABCD")

    xs, ys = [], []
    for _ in range(25):
        s1 = "".join(rng.choice(alphabet, size=10))
        s2 = "".join(rng.choice(alphabet, size=10))
        match_grid = np.array([[1 if s1[r] == s2[c] else 0 for c in range(10)] for r in range(10)], dtype=np.int64)
        xs.append(match_grid)
        ys.append(lcs_dp_gt(s1, s2).reshape(-1) + 2)  # +2 because "v0" starts at vocab idx 2

    X = torch.tensor(np.stack(xs))
    Y = torch.tensor(np.stack(ys))
    preds = rt(X, num_loops=24, early_stop_tol=1e-9).argmax(dim=-1)
    exact_table = (preds == Y).all(dim=-1).float().mean().item() * 100.0
    exact_lcs_len = (preds[:, -1] == Y[:, -1]).float().mean().item() * 100.0
    print(f"  25 random 10x10 string pairs: full DP table exact={exact_table:.1f}% | final LCS len={exact_lcs_len:.1f}%")
    assert exact_table == 100.0
    print(rt.verify(X[:4], R=22, check_4R=True).summary())


if __name__ == "__main__":
    main()
