# `wsp-compiler` — Master Formal Verification & Benchmark Table

All **24** Looped Transformers below are compiled **100% deterministically (zero LLMs, zero gradient descent)** directly into standard PyTorch Transformers and formally verified for exact fixed-point convergence (`max |Δh|`), `±0.5` snapping margin, and `R / 2R / 4R` loop invariance.

| Level | Compiled Model | Compile (ms) | `D` | Layers | Total Params | Nonzero Params | Sparsity | Fixed Point | `max |Δh|` | Min Margin | `R/2R/4R` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| L1 | Maze-Hard BFS (D<L<R<U) | 0.8 | 26 | 1 | 11,367 | 1,010 | 91.1% | YES | `1.0e-42` | `0.500` | YES |
| L1 | 9x9 Sudoku Constraint Prop | 2.4 | 56 | 1 | 32,515 | 1,218 | 96.3% | YES | `3.3e-43` | `0.500` | YES |
| L1 | Tower of Hanoi (2L ArgMin) | 56.2 | 30 | 2 | 18,812 | 3,645 | 80.6% | YES | `2.8e-217` | `0.500` | YES |
| L1 | Parallel Odd-Even Sort | 0.8 | 31 | 2 | 8,932 | 615 | 93.1% | Osc. | `—` | `0.500` | N/A |
| L1 | Horn-SAT Unit Propagation | 0.3 | 14 | 2 | 2,929 | 431 | 85.3% | YES | `1.1e-43` | `0.500` | YES |
| L1 | Dyck-1 Balanced Brackets | 8.2 | 20 | 2 | 5,899 | 992 | 83.2% | YES | `2.2e-43` | `0.500` | YES |
| L1 | Conway's Game of Life (8H) | 9.3 | 14 | 1 | 3,701 | 514 | 86.1% | Osc. | `—` | `0.500` | N/A |
| L1 | 1D Running Parity (XOR Scan) | 0.3 | 11 | 1 | 3,349 | 631 | 81.2% | YES | `3.0e-43` | `0.500` | YES |
| L1 | Pointer Graph Reachability | 0.1 | 10 | 1 | 925 | 157 | 83.0% | YES | `1.1e-43` | `0.500` | YES |
| L2 | Weighted Dijkstra + Trace (5L) | 514.4 | 68 | 5 | 197,004 | 15,768 | 92.0% | YES | `9.3e-43` | `0.500` | YES |
| L2 | Monotone Weighted Dijkstra (1L) | 0.9 | 68 | 1 | 23,828 | 753 | 96.8% | YES | `8.9e-43` | `0.500` | YES |
| L2 | 2D Longest Common Subseq (DP) | 2.7 | 30 | 2 | 8,250 | 651 | 92.1% | YES | `3.7e-43` | `0.500` | YES |
| L2 | Arbitrary-Topology Graph BFS (2L) | 2.1 | 53 | 2 | 30,916 | 1,703 | 94.5% | YES | `2.6e-43` | `0.500` | YES |
| L3 | 6-Queens DFS Backtracking (4L) | 38.3 | 56 | 4 | 69,447 | 5,267 | 92.4% | YES | `1.5e-43` | `0.500` | YES |
| L3 | NP-Complete 3-SAT Backtrack | 9.3 | 34 | 3 | 13,970 | 1,049 | 92.5% | YES | `1.5e-43` | `0.500` | YES |
| L4 | Regex Compiler /a(b|c)*d/ (DFA) | 0.6 | 24 | 1 | 4,655 | 569 | 87.8% | YES | `2.2e-43` | `0.500` | YES |
| L4 | Imperative VM: Fibonacci(7) | 14.3 | 27 | 1 | 16,163 | 2,190 | 86.5% | YES | `0.0e+00` | `0.500` | YES |
| L4 | Pure Python: abs_val(x) [Signed] | 4.3 | 19 | 1 | 5,913 | 818 | 86.2% | YES | `0.0e+00` | `0.500` | YES |
| L4 | Pure Python: popcount(x) [for,&,>>] | 16.0 | 35 | 1 | 23,573 | 2,488 | 89.4% | YES | `0.0e+00` | `0.500` | YES |
| L4 | Pure Python: xor_checksum [for,^] | 2.2 | 49 | 1 | 18,844 | 985 | 94.8% | YES | `2.2e-43` | `0.500` | YES |
| L4 | Pure Python: binary_search [O(log n)] | 16.4 | 65 | 1 | 56,248 | 3,176 | 94.4% | YES | `3.0e-43` | `0.500` | YES |
| L4 | Pure Python: bubble_sort [1D RAM] | 9.1 | 68 | 1 | 67,733 | 3,631 | 94.6% | YES | `2.2e-43` | `0.500` | YES |
| L4 | Pure Python: transpose_4x4 [2D RAM] | 12.7 | 58 | 1 | 76,680 | 6,302 | 91.8% | YES | `3.0e-43` | `0.500` | YES |
| L4 | Pure Python: sum_to(n) [Recursion] | 89.5 | 52 | 1 | 166,891 | 14,193 | 91.5% | YES | `0.0e+00` | `0.500` | YES |
| L4 | Pure Python: fib_rec(n) [Tree Rec] | 222.8 | 104 | 1 | 807,465 | 36,689 | 95.5% | YES | `0.0e+00` | `0.500` | YES |
| L4 | Universal RISC CPU (Prog=Tokens!) | 69.5 | 60 | 3 | 117,638 | 7,782 | 93.4% | YES | `3.0e-43` | `0.500` | YES |
