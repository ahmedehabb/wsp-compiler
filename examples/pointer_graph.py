"""
Content-Addressed Pointer Graph Reachability compiled into a 1-Layer Looped Transformer
using `read_match(query_bits, key_bits, fields)` + Symbolic Weight Decompilation.
"""

import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import Program, compile_program, LoopedTransformerRuntime, decompile_weights


def build_pointer_chase_program() -> Program:
    vocab = [f"{i}_{nxt}_{t}" for i in range(4) for nxt in range(4) for t in range(2)]
    prog = Program(name="pointer_reachability", vocab=vocab, geometry="1d", max_grid_size=8)

    id0 = prog.input_flag("id0", [s for s in vocab if int(s.split("_")[0]) & 1])
    id1 = prog.input_flag("id1", [s for s in vocab if (int(s.split("_")[0]) >> 1) & 1])
    nxt0 = prog.input_flag("nxt0", [s for s in vocab if int(s.split("_")[1]) & 1])
    nxt1 = prog.input_flag("nxt1", [s for s in vocab if (int(s.split("_")[1]) >> 1) & 1])

    can_reach = prog.state("can_reach", init_chars=[s for s in vocab if s.endswith("_1")])

    target_nb = prog.read_match("ptr", query_bits=[nxt0, nxt1], key_bits=[id0, id1], fields=[can_reach])
    prog.update(can_reach, can_reach | target_nb.can_reach)

    prog.readout(vocab[0], bias=0.5, weights={can_reach: -1.0})
    prog.readout(vocab[1], bias=-0.5, weights={can_reach: 1.0})
    return prog


def main():
    t0 = time.time()
    compiled = compile_program(build_pointer_chase_program())
    ms = (time.time() - t0) * 1000.0
    print(f"Compiled '{compiled.name}' in {ms:.2f} ms | "
          f"total={compiled.total_params():,}, block={compiled.block_params():,}")

    c2i = {s: i for i, s in enumerate(compiled.vocab)}
    rng = np.random.default_rng(7)
    xs, ys = [], []
    for _ in range(50):
        nxt = rng.integers(0, 4, size=4)
        target = int(rng.integers(0, 4))
        reach = [0] * 4
        for start in range(4):
            cur = start
            for _step in range(5):
                if cur == target:
                    reach[start] = 1
                    break
                cur = int(nxt[cur])
        perm = rng.permutation(4)
        xs.append([c2i[f"{node}_{nxt[node]}_{1 if node == target else 0}"] for node in perm])
        ys.append([reach[node] for node in perm])

    X = torch.tensor(xs, dtype=torch.long)
    Y = torch.tensor(ys, dtype=torch.long)
    rt = LoopedTransformerRuntime(compiled, dtype=torch.float64)
    print(rt.verify(X[:8], R=6, check_4R=True).summary())
    preds = rt(X, num_loops=6, early_stop_tol=1e-9).argmax(dim=-1)
    assert bool((preds == Y).all().item())
    print("  50 random shuffled pointer graphs: 100.0% exact!")
    print("\n" + "\n".join(decompile_weights(compiled).splitlines()[:15]))


if __name__ == "__main__":
    main()
