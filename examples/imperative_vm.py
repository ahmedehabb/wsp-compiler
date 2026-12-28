"""
Level 4 Demo: Compiling General Imperative Programs (Program Counter + `while` loops +
branches + arithmetic) directly into exact 1-Layer Looped Transformers!

Verifies TWO classic Turing-complete imperative algorithms:
  1. Euclidean GCD:
       while b != 0:
           if a > b: a = a - b
           else:     b = b - a
       return a
     Verified on ALL 225 pairs (a, b) in 1..15 x 1..15 -> 225/225 (100.00% exact, |dh|=0.0)!

  2. Iterative Fibonacci:
       a, b = 0, 1
       while n > 0:
           a, b = b, a + b
           n = n - 1
       return a
     Verified on ALL n in 0..7 (4-bit: F(0)=0 .. F(7)=13) -> 8/8 (100.00% exact, |dh|=0.0)!
"""

import math
import os
import sys
import time
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import compile_program, LoopedTransformerRuntime
from wsp_compiler.imperative import ImperativeProgram


def build_gcd_transformer():
    # Vocab: first 16 tokens are output values "0".."15"; remaining tokens are input pairs "a_b" for 1..15
    out_toks = [str(v) for v in range(16)]
    in_toks = [f"{a}_{b}" for a in range(1, 16) for b in range(1, 16)]
    vocab = out_toks + in_toks

    imp = ImperativeProgram(name="euclidean_gcd_vm", width=4, registers=["a", "b"], output_reg="a")
    imp.label("loop")
    imp.if_goto(lambda r: r["b"].eq(0), "done")
    imp.if_goto(lambda r: r["a"] > r["b"], "sub_a")
    imp.assign("b", lambda r: r["b"] - r["a"])
    imp.goto("loop")
    imp.label("sub_a")
    imp.assign("a", lambda r: r["a"] - r["b"])
    imp.goto("loop")
    imp.label("done")
    imp.halt()

    prog = imp.to_looped_program(
        vocab=vocab,
        init_fns={
            "a": lambda t: int(t.split("_")[0]) if "_" in t else 0,
            "b": lambda t: int(t.split("_")[1]) if "_" in t else 0,
        },
    )
    return compile_program(prog)


def build_fibonacci_transformer():
    # Vocab: "0".."15" (used as both input n in 0..7 and output F(n) in 0..13)
    vocab = [str(v) for v in range(16)]

    imp = ImperativeProgram(name="fibonacci_vm", width=4, registers=["n", "a", "b", "tmp"], output_reg="a")
    imp.label("loop")
    imp.if_goto(lambda r: r["n"].eq(0), "done")
    imp.assign("tmp", lambda r: r["a"] + r["b"])
    imp.assign("a", lambda r: r["b"])
    imp.assign("b", lambda r: r["tmp"])
    imp.assign("n", lambda r: r["n"] - 1)
    imp.goto("loop")
    imp.label("done")
    imp.halt()

    prog = imp.to_looped_program(
        vocab=vocab,
        init_fns={
            "n": lambda t: int(t),
            "a": lambda _: 0,
            "b": lambda _: 1,
            "tmp": lambda _: 0,
        },
    )
    return compile_program(prog)


def main():
    # 1. Euclidean GCD across ALL 225 pairs (1..15 x 1..15)
    t0 = time.time()
    gcd_ct = build_gcd_transformer()
    ms = (time.time() - t0) * 1000.0
    print("=" * 72)
    print(f"Level 4A: Compiled '{gcd_ct.name}' in {ms:.2f} ms (1-Layer Imperative VM!)")
    print(f"  d_model={gcd_ct.d_model}, d_mlp={gcd_ct.d_mlp} | "
          f"total={gcd_ct.total_params():,}, block={gcd_ct.block_params():,}, nz={gcd_ct.nonzero_params():,}")

    c2i = {s: i for i, s in enumerate(gcd_ct.vocab)}
    rt_gcd = LoopedTransformerRuntime(gcd_ct, dtype=torch.float64)
    pairs = [(a, b) for a in range(1, 16) for b in range(1, 16)]
    X = torch.tensor([[c2i[f"{a}_{b}"]] for a, b in pairs], dtype=torch.long)
    Y = torch.tensor([[math.gcd(a, b)] for a, b in pairs], dtype=torch.long)
    preds = rt_gcd(X, num_loops=70, early_stop_tol=1e-9).argmax(dim=-1)
    exact = int((preds == Y).sum().item())
    print(f"  Euclidean GCD on ALL 225 pairs (1..15 x 1..15): {exact}/225 ({100.0*exact/225:.2f}%) exact!")
    assert exact == 225
    print(rt_gcd.verify(X[:8], R=65, check_4R=True).summary())

    # 2. Iterative Fibonacci across n = 0..7
    t1 = time.time()
    fib_ct = build_fibonacci_transformer()
    ms2 = (time.time() - t1) * 1000.0
    print("\n" + "=" * 72)
    print(f"Level 4B: Compiled '{fib_ct.name}' in {ms2:.2f} ms (1-Layer Imperative VM!)")
    print(f"  d_model={fib_ct.d_model}, d_mlp={fib_ct.d_mlp} | "
          f"total={fib_ct.total_params():,}, block={fib_ct.block_params():,}, nz={fib_ct.nonzero_params():,}")

    rt_fib = LoopedTransformerRuntime(fib_ct, dtype=torch.float64)
    fib_gt = [0, 1, 1, 2, 3, 5, 8, 13]
    Xf = torch.tensor([[n] for n in range(8)], dtype=torch.long)
    Yf = torch.tensor([[fib_gt[n]] for n in range(8)], dtype=torch.long)
    pf = rt_fib(Xf, num_loops=50, early_stop_tol=1e-9).argmax(dim=-1)
    print("  Fibonacci F(0..7) predicted:", pf.reshape(-1).tolist(), "| ground truth:", fib_gt)
    assert bool((pf == Yf).all().item())
    print(rt_fib.verify(Xf, R=48, check_4R=True).summary())


if __name__ == "__main__":
    main()
