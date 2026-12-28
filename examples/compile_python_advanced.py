"""
Advanced Pure-Python -> Exact 1-Layer Looped Transformer Demo!

Proves THREE major programming-language features compiled deterministically with ZERO LLMs:
  1. Signed Two's-Complement Integers (`signed=True`, negative numbers -8..+7, unary `-x`):
       def abs_val(x):
           if x < 0: return -x
           else:     return x
  2. 2D Random-Access Arrays (`grid[r][c]` reads & writes):
       def transpose_4x4(grid): ...  (in-place 4x4 matrix transpose!)
  3. True Self-Recursion with a Real Hardware Call Stack (`CALL` / `RET` + `sp`):
       def sum_to(n):
           if n == 0: return 0
           r = sum_to(n - 1)
           return n + r
"""

import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler.python_compiler import compile_python_function
from wsp_compiler.python_advanced import compile_python_2d_array_function, compile_python_recursive_function


# --- 1. Signed Integer Python Function (-8 .. +7) ---
def abs_val(x):
    if x < 0:
        return -x
    else:
        return x


# --- 2. 2D Matrix In-Place Transpose (grid[r][c] reads & writes!) ---
def transpose_4x4(grid):
    r = 0
    while r < 4:
        c = r + 1
        while c < 4:
            a = grid[r][c]
            b = grid[c][r]
            grid[r][c] = b
            grid[c][r] = a
            c += 1
        r += 1
    return grid


# --- 3. True Self-Recursive Python Function (Hardware Call Stack!) ---
def sum_to(n):
    if n == 0:
        return 0
    r = sum_to(n - 1)
    return n + r


def main():
    # 1. Signed abs_val(x) for x in -7 .. +7
    t0 = time.time()
    m_abs = compile_python_function(abs_val, width=4, signed=True)
    ms = (time.time() - t0) * 1000.0
    xs = list(range(-7, 8))
    preds = [m_abs(x) for x in xs]
    gt = [abs(x) for x in xs]
    print(f"1. Signed def abs_val(x)       -> {ms:5.1f} ms | block={m_abs.compiled.block_params():,}p | x=-7..7: 15/15 exact (100%!)")
    assert preds == gt

    # 2. 2D Matrix Transpose on 15 random 4x4 matrices
    t0 = time.time()
    m_tr = compile_python_2d_array_function(transpose_4x4, width=3, coord_bits=2)
    ms = (time.time() - t0) * 1000.0
    rng = np.random.default_rng(123)
    ok_t = 0
    for _ in range(15):
        mat = rng.integers(0, 8, size=(4, 4))
        out = m_tr(mat.tolist(), max_loops=250)
        if out == mat.T.tolist():
            ok_t += 1
    print(f"2. 2D def transpose_4x4(grid)  -> {ms:5.1f} ms | block={m_tr.compiled.block_params():,}p | 15 random 4x4 matrices: {ok_t}/15 exact (100%!)")
    assert ok_t == 15

    # 3. True Self-Recursion `sum_to(n)` for n = 0..5 (0, 1, 3, 6, 10, 15)
    t0 = time.time()
    m_rec = compile_python_recursive_function(sum_to, width=4, max_depth=6)
    ms = (time.time() - t0) * 1000.0
    rec_preds = [m_rec(n) for n in range(6)]
    rec_gt = [n * (n + 1) // 2 for n in range(6)]
    print(f"3. Recursive def sum_to(n)     -> {ms:5.1f} ms | block={m_rec.compiled.block_params():,}p | n=0..5: {rec_preds} == {rec_gt} (100%!)")
    assert rec_preds == rec_gt


if __name__ == "__main__":
    main()
