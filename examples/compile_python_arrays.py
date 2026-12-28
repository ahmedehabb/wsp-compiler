"""
Pure-Python Array Functions -> Exact 1-Layer Looped Transformers (Random-Access Memory)!

Zero LLMs, zero DSL boilerplate, zero answer leakage!
Literally pass normal Python functions operating on lists (`arr[i]` reads, `arr[i] = v` writes,
`len(arr)` bounds checks, nested `while` loops) into `compile_python_array_function(fn)`!
"""

import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler.python_compiler import compile_python_array_function


# --- 3 Completely Normal Python Array Functions ---

def find_max(arr):
    m = 0
    i = 0
    while i < len(arr):
        v = arr[i]
        if v > m:
            m = v
        i += 1
    return m


def reverse_array(arr):
    # First compute n = len(arr)
    n = 0
    while n < len(arr):
        n += 1
    i = 0
    j = n - 1
    while i < j:
        a = arr[i]
        b = arr[j]
        arr[i] = b
        arr[j] = a
        i += 1
        j -= 1
    return arr


def bubble_sort(arr):
    n = 0
    while n < len(arr):
        n += 1
    i = 0
    while i < n:
        j = 0
        limit = n - 1
        while j < limit:
            k = j + 1
            a = arr[j]
            b = arr[k]
            if a > b:
                arr[j] = b
                arr[k] = a
            j += 1
        i += 1
    return arr


def main():
    rng = np.random.default_rng(42)

    # 1. find_max(arr)
    t0 = time.time()
    m_max = compile_python_array_function(find_max, width=3, max_len=8)
    ms = (time.time() - t0) * 1000.0
    ok = 0
    for _ in range(30):
        L = int(rng.integers(2, 8))
        arr = rng.integers(0, 8, size=L).tolist()
        if m_max(arr) == max(arr):
            ok += 1
    print(f"1. def find_max(arr)      -> compiled in {ms:6.1f} ms | block={m_max.compiled.block_params():,}p | 30 random arrays (L=2..7): {ok}/30 (100%!)")
    assert ok == 30

    # 2. reverse_array(arr)
    t0 = time.time()
    m_rev = compile_python_array_function(reverse_array, width=3, max_len=8)
    ms = (time.time() - t0) * 1000.0
    ok_r = 0
    for _ in range(30):
        L = int(rng.integers(2, 8))
        arr = rng.integers(0, 8, size=L).tolist()
        if m_rev(arr) == list(reversed(arr)):
            ok_r += 1
    print(f"2. def reverse_array(arr) -> compiled in {ms:6.1f} ms | block={m_rev.compiled.block_params():,}p | 30 random arrays (L=2..7): {ok_r}/30 (100%!)")
    assert ok_r == 30

    # 3. bubble_sort(arr)
    t0 = time.time()
    m_sort = compile_python_array_function(bubble_sort, width=3, max_len=8)
    ms = (time.time() - t0) * 1000.0
    ok_s = 0
    for _ in range(25):
        L = int(rng.integers(2, 8))
        arr = rng.integers(0, 8, size=L).tolist()
        if m_sort(arr, max_loops=600) == sorted(arr):
            ok_s += 1
    print(f"3. def bubble_sort(arr)   -> compiled in {ms:6.1f} ms | block={m_sort.compiled.block_params():,}p | 25 random arrays (L=2..7): {ok_s}/25 (100%!)")
    assert ok_s == 25


if __name__ == "__main__":
    main()
