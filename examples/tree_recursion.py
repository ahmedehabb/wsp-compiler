"""
Full Tree Recursion in Plain Python -> 1-Layer Looped Transformer!
==================================================================
Compiles true 2-branch tree recursion:

    def fib_rec(n):
        if n <= 1:
            return n
        a = fib_rec(n - 1)
        b = fib_rec(n - 2)
        return a + b

directly from Python AST into a 1-Layer Looped Transformer with a real Hardware
Call Stack storing:
  - saved `n` per frame (`stk_0..stk_6`)
  - saved local `a` per frame (`stk_a_0..stk_a_6`)
  - saved return-address site (`stk_site_d_0` vs `stk_site_d_1`)
  - one-hot stack pointer (`sp_0..sp_7`)!
"""
from __future__ import annotations
import os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import compile_python_recursive_function


def fib_rec(n):
    if n <= 1:
        return n
    a = fib_rec(n - 1)
    b = fib_rec(n - 2)
    return a + b


def count_loops_to_halt(compiled_fn, arg: int, max_loops: int = 300) -> int:
    rt = compiled_fn.runtime
    if compiled_fn.memo_size > 0:
        X = torch.tensor([[int(arg)] * compiled_fn.memo_size], dtype=torch.long)
    else:
        X = torch.tensor([[int(arg)]], dtype=torch.long)
    h = rt.embed_1d(X)
    for k in range(1, max_loops + 1):
        h_next = rt.step(h)
        if (h_next - h).abs().max().item() < 1e-9:
            return k - 1
        h = h_next
    return max_loops


def main():
    t0 = time.perf_counter()
    fib_tf = compile_python_recursive_function(fib_rec, width=4, max_depth=7, memoize=False)
    dt1 = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    fib_dp = compile_python_recursive_function(fib_rec, width=4, max_depth=7, memoize=True, memo_size=8)
    dt2 = (time.perf_counter() - t0) * 1000

    print(f"1. Unmemoized Tree-Rec fib_rec(n): compiled in {dt1:5.1f} ms | D={fib_tf.compiled.d_model}, {fib_tf.compiled.nonzero_params():,} nz")
    print(f"2. Top-Down DP (@lru_cache) fib  : compiled in {dt2:5.1f} ms | D={fib_dp.compiled.d_model}, {fib_dp.compiled.nonzero_params():,} nz")

    expected = [0, 1, 1, 2, 3, 5, 8, 13]
    print("\n  n | Expected | Tree-Rec (loops) | Top-Down DP (loops) | Speedup")
    print("  --+----------+------------------+---------------------+--------")
    for n, exp in enumerate(expected):
        g1 = fib_tf(n, max_loops=300)
        g2 = fib_dp(n, max_loops=300)
        l1 = count_loops_to_halt(fib_tf, n)
        l2 = count_loops_to_halt(fib_dp, n)
        assert g1 == exp and g2 == exp, f"Mismatch at n={n}: g1={g1}, g2={g2}, exp={exp}"
        print(f"  {n} |    {exp:2d}    |  {g1:2d} ({l1:3d} loops)  |   {g2:2d} ({l2:3d} loops)    | {l1/max(1,l2):4.2f}x")

    rep = fib_dp.runtime.verify(torch.tensor([[7] * 8], dtype=torch.long), R=120)
    print(f"\nFormal verify Top-Down DP fib_rec(7): {rep}")
    assert rep.fixed_point_reached_all and rep.invariant_R_2R_4R
    print("\nTOP-DOWN MEMOIZED DP (@lru_cache IN WEIGHT SPACE!) 100.0% EXACT!")


if __name__ == "__main__":
    main()
