"""
Pure-Python Compiler v2: `for`, Bitwise (`& | ^ << >>`), and `O(log n)` Binary Search!
======================================================================================
Compiles 3 idiomatic Python functions directly from Python AST -> 1-Layer Looped Transformers:
  1. `def binary_search(arr, target):` -> O(log n) search via `(lo + hi) >> 1` + `read_match` RAM!
  2. `def popcount(x):`                -> `for i in range(4):` + `(x & 1)` + `(x >> 1)`!
  3. `def xor_checksum(arr):`          -> `for i in range(6):` + `acc = acc ^ arr[i]`!
"""
from __future__ import annotations
import os, sys, time, random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import compile_python_function, compile_python_array_function


def binary_search(arr, target):
    lo = 0
    hi = 7
    while lo < hi:
        mid = (lo + hi) >> 1
        v = arr[mid]
        if v == target:
            return mid
        if v < target:
            lo = mid + 1
        else:
            hi = mid
    return 15


def popcount(x):
    c = 0
    for i in range(4):
        bit = x & 1
        c += bit
        x = x >> 1
    return c


def xor_checksum(arr):
    acc = 0
    for i in range(6):
        v = arr[i]
        acc = acc ^ v
    return acc


def main():
    # 1. Binary Search (4-bit values 0..14, sorted array of length 7, returns index 0..6 or 15=NOT FOUND)
    t0 = time.perf_counter()
    bs_tf = compile_python_array_function(binary_search, width=4, max_len=10)
    dt_bs = (time.perf_counter() - t0) * 1000
    rng = random.Random(42)
    ok_bs = 0
    for _ in range(40):
        arr = sorted(rng.sample(range(15), 7))
        target = rng.randrange(15)
        got = bs_tf(arr, target, max_loops=120)
        exp = arr.index(target) if target in arr else 15
        if got == exp:
            ok_bs += 1
        else:
            print(f"  BS FAIL arr={arr} target={target}: got={got}, exp={exp}")
    print(f"1. def binary_search(arr, target) -> compiled in {dt_bs:5.1f} ms | "
          f"D={bs_tf.compiled.d_model}, params={bs_tf.compiled.total_params():,} ({bs_tf.compiled.nonzero_params():,} nz) | "
          f"40 tests: {ok_bs}/40 ({100*ok_bs/40:.0f}%)")

    # 2. Popcount using `for i in range(4)` + `&` + `>>`
    t0 = time.perf_counter()
    pc_tf = compile_python_function(popcount, width=4)
    dt_pc = (time.perf_counter() - t0) * 1000
    ok_pc = sum(1 for x in range(16) if pc_tf(x) == bin(x).count("1"))
    print(f"2. def popcount(x)                -> compiled in {dt_pc:5.1f} ms | "
          f"D={pc_tf.compiled.d_model}, params={pc_tf.compiled.total_params():,} ({pc_tf.compiled.nonzero_params():,} nz) | "
          f"all 16 inputs: {ok_pc}/16 ({100*ok_pc/16:.0f}%)")

    # 3. XOR Checksum using `for i in range(6)` + `^` + `arr[i]`
    t0 = time.perf_counter()
    xor_tf = compile_python_array_function(xor_checksum, width=4, max_len=8)
    dt_xor = (time.perf_counter() - t0) * 1000
    ok_xor = 0
    for _ in range(30):
        arr = [rng.randrange(16) for _ in range(6)]
        exp = 0
        for v in arr:
            exp ^= v
        if xor_tf(arr, max_loops=120) == exp:
            ok_xor += 1
    print(f"3. def xor_checksum(arr)          -> compiled in {dt_xor:5.1f} ms | "
          f"D={xor_tf.compiled.d_model}, params={xor_tf.compiled.total_params():,} ({xor_tf.compiled.nonzero_params():,} nz) | "
          f"30 arrays: {ok_xor}/30 ({100*ok_xor/30:.0f}%)")

    assert ok_bs == 40 and ok_pc == 16 and ok_xor == 30
    print("\nALL 3 PYTHON v2 FUNCTIONS (`for`, `&`, `^`, `>>`, `O(log n)` BINARY SEARCH) 100.0% EXACT!")


if __name__ == "__main__":
    main()
