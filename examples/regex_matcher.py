"""
Regex-to-Transformer Compiler Demo: compiles 3 different regular expressions
deterministically into 1-Layer Looped Transformers and verifies 100.0% exact match
against Python's `re.fullmatch` on 100 random strings each!
"""

import os
import re
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import LoopedTransformerRuntime
from wsp_compiler.regex_compiler import compile_regex


def main():
    cases = [
        ("a(b|c)*d", ["a", "b", "c", "d"]),
        ("(0|1)*101", ["0", "1"]),
        ("(ab)+", ["a", "b"]),
    ]
    rng = np.random.default_rng(42)

    for pattern, alphabet in cases:
        t0 = time.time()
        ct, dfa = compile_regex(pattern, alphabet, max_len=64)
        ms = (time.time() - t0) * 1000.0

        rt = LoopedTransformerRuntime(ct, dtype=torch.float64)
        c2i = {c: i for i, c in enumerate(ct.vocab)}

        # Generate 100 diverse test strings (length 2..14, mix of matching & random)
        n_ok = 0
        pos_cnt = 0
        for trial in range(100):
            if trial < 35:
                # Craft strings likely to match
                if pattern == "a(b|c)*d":
                    s = "a" + "".join(rng.choice(["b", "c"], size=int(rng.integers(0, 8)))) + "d"
                elif pattern == "(0|1)*101":
                    s = "".join(rng.choice(["0", "1"], size=int(rng.integers(0, 7)))) + "101"
                else:
                    s = "ab" * int(rng.integers(1, 6))
            else:
                L = int(rng.integers(2, 12))
                s = "".join(rng.choice(alphabet, size=L))

            gt = 1 if re.fullmatch(pattern, s) else 0
            pos_cnt += gt
            X = torch.tensor([[c2i[ch] for ch in s]], dtype=torch.long)
            pred = int(rt(X, num_loops=len(s) + 2, early_stop_tol=1e-9).argmax(dim=-1)[0, -1].item())
            if pred == gt:
                n_ok += 1

        print(f"  Regex /{pattern}/ ({dfa.n_states} DFA states): compiled in {ms:5.2f} ms | "
              f"params={ct.total_params():,} (nz={ct.nonzero_params():,}) | "
              f"100 strings ({pos_cnt} match): {n_ok}/100 ({n_ok:.1f}%) exact!")
        assert n_ok == 100


if __name__ == "__main__":
    main()
