"""
Pure-Python -> Exact Looped Transformer Compiler Demo!

Zero LLMs, zero DSL boilerplate, zero manual weight math!
Literally pass normal Python functions (`def gcd(a, b):`, `def fib(n):`, `def mul(a, b):`,
`def int_div(a, b):`, `def max3(a, b, c):`) into `compile_python_function(fn)` and execute
the compiled 1-Layer PyTorch Looped Transformers!
"""

import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler.python_compiler import compile_python_function


# --- 5 Completely Normal Python Functions (Zero WSP Syntax!) ---

def gcd(a, b):
    while b != 0:
        if a > b:
            a = a - b
        else:
            b = b - a
    return a


def fib(n):
    a = 0
    b = 1
    while n > 0:
        tmp = a + b
        a = b
        b = tmp
        n -= 1
    return a


def mul(a, b):
    res = 0
    while b > 0:
        res += a
        b -= 1
    return res


def int_div(a, b):
    q = 0
    while a >= b:
        a -= b
        q += 1
    return q


def max3(a, b, c):
    if a >= b and a >= c:
        return a
    elif b >= c:
        return b
    else:
        return c


def main():
    # 1. Euclidean GCD
    t0 = time.time()
    m_gcd = compile_python_function(gcd, width=4)
    ms = (time.time() - t0) * 1000.0
    ok = sum(1 for a in range(1, 16) for b in range(1, 16) if m_gcd(a, b) == math.gcd(a, b))
    print(f"1. def gcd(a, b)    -> compiled in {ms:6.1f} ms | block={m_gcd.compiled.block_params():,}p | 225/225 pairs: {ok}/225 (100%!)")
    assert ok == 225

    # 2. Fibonacci
    t0 = time.time()
    m_fib = compile_python_function(fib, width=4)
    ms = (time.time() - t0) * 1000.0
    preds = [m_fib(n) for n in range(8)]
    gt = [0, 1, 1, 2, 3, 5, 8, 13]
    print(f"2. def fib(n)       -> compiled in {ms:6.1f} ms | block={m_fib.compiled.block_params():,}p | F(0..7)={preds}")
    assert preds == gt

    # 3. Multiplication
    t0 = time.time()
    m_mul = compile_python_function(mul, width=4)
    ms = (time.time() - t0) * 1000.0
    pairs_mul = [(a, b) for a in range(16) for b in range(16) if a * b < 16]
    ok_mul = sum(1 for a, b in pairs_mul if m_mul(a, b) == a * b)
    print(f"3. def mul(a, b)    -> compiled in {ms:6.1f} ms | block={m_mul.compiled.block_params():,}p | {ok_mul}/{len(pairs_mul)} exact (100%!)")
    assert ok_mul == len(pairs_mul)

    # 4. Integer Division (a // b)
    t0 = time.time()
    m_div = compile_python_function(int_div, width=4)
    ms = (time.time() - t0) * 1000.0
    pairs_div = [(a, b) for a in range(16) for b in range(1, 16)]
    ok_div = sum(1 for a, b in pairs_div if m_div(a, b) == a // b)
    print(f"4. def int_div(a,b) -> compiled in {ms:6.1f} ms | block={m_div.compiled.block_params():,}p | {ok_div}/{len(pairs_div)} exact (100%!)")
    assert ok_div == len(pairs_div)

    # 5. Max of 3 numbers (elif + boolean `and`)
    dom3 = [(a, b, c) for a in range(0, 16, 3) for b in range(0, 16, 3) for c in range(0, 16, 3)]
    t0 = time.time()
    m_max = compile_python_function(max3, width=4, input_domain=dom3)
    ms = (time.time() - t0) * 1000.0
    ok_max = sum(1 for a, b, c in dom3 if m_max(a, b, c) == max(a, b, c))
    print(f"5. def max3(a,b,c)  -> compiled in {ms:6.1f} ms | block={m_max.compiled.block_params():,}p | {ok_max}/{len(dom3)} exact (100%!)")
    assert ok_max == len(dom3)


if __name__ == "__main__":
    main()
