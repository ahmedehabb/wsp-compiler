"""
Demo 6: Multi-Layer Looped Transformer for Tower of Hanoi (Arbitrary N disks up to 16!).

Uses our 2-layer looped block + `read_first_matching` (exact argmin-position attention!)
and `read_global_any` (exact global halt detection):
  - Layer 0: Broadcast Disk 0's peg + check global halt (`any disk not on peg 2`)
             + compute `not_on_d0` for every disk.
  - Layer 1: `read_first_matching(not_on_d0)` finds the unique smallest disk not on Disk 0's peg
             (exact argmin!), broadcasts its 4-bit ID, and executes the exact iterative Hanoi
             step (even step: move Disk 0 cyclically; odd step: move `k*` to the 3rd peg).

Halts at an EXACT fixed point after 2^N - 1 loops with ALL N disks on Peg 2!
"""

import os
import sys
import time
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import Program, Mux, compile_program, LoopedTransformerRuntime


def build_hanoi_program(max_disks: int = 16) -> Program:
    """
    Token vocab:
      - Disk tokens "d0_odd", "d0_even" (disk 0 encodes N parity so 1 model works for ALL odd & even N!),
      - Disk tokens "d1" .. "d15" (each carries its 4-bit binary ID).
    Readout outputs the final peg ("p0", "p1", "p2") of every disk!
    """
    vocab = ["p0", "p1", "p2", "d0_odd", "d0_even"] + [f"d{k}" for k in range(1, max_disks)]
    prog = Program(name="tower_of_hanoi_2layer", vocab=vocab, geometry="1d", max_grid_size=max_disks)

    # Fixed input flags
    is_d0 = prog.input_flag("is_d0", ["d0_odd", "d0_even"])
    n_is_odd = prog.input_flag("n_is_odd", ["d0_odd"])

    # 4-bit binary disk ID (0..15)
    def _disk_id(tok: str) -> int:
        if tok in ("d0_odd", "d0_even"):
            return 0
        if tok.startswith("d"):
            return int(tok[1:])
        return 0

    id_bits = [
        prog.input_flag(f"id{b}", [t for t in vocab if t.startswith("d") and ((_disk_id(t) >> b) & 1)])
        for b in range(4)
    ]

    # Mutable state registers (all disks start on peg 0!)
    all_disks = ["d0_odd", "d0_even"] + [f"d{k}" for k in range(1, max_disks)]
    peg0 = prog.state("peg0", init_chars=all_disks)
    peg1 = prog.state("peg1")
    peg2 = prog.state("peg2")
    phase = prog.state("phase")            # 0 = move Disk 0, 1 = move smallest non-d0 disk
    not_on_d0 = prog.state("not_on_d0")    # temp flag computed in Layer 0, consumed in Layer 1
    d0_p0 = prog.state("d0_p0")            # broadcast of Disk 0's peg (computed in Layer 0)
    d0_p1 = prog.state("d0_p1")
    d0_p2 = prog.state("d0_p2")
    d0_odd_flag = prog.state("d0_odd_flag")
    active = prog.state("active")          # 1 while any disk is not yet on peg 2

    # ------------------------------------------------------------------
    # LAYER 0: Broadcast Disk 0's state + global halt check + mark `not_on_d0`
    # ------------------------------------------------------------------
    d0_rd = prog.read_first_matching("d0", is_d0, fields=[peg0, peg1, peg2, n_is_odd])
    not_done = prog.read_global_any("nd", peg0)
    not_done1 = prog.read_global_any("nd1", peg1)

    same_as_d0 = (peg0 & d0_rd.peg0) | (peg1 & d0_rd.peg1) | (peg2 & d0_rd.peg2)
    prog.update(not_on_d0, ~is_d0 & ~same_as_d0)
    prog.update(d0_p0, d0_rd.peg0)
    prog.update(d0_p1, d0_rd.peg1)
    prog.update(d0_p2, d0_rd.peg2)
    prog.update(d0_odd_flag, d0_rd.n_is_odd)
    prog.update(active, not_done.peg0 | not_done1.peg1)

    # ------------------------------------------------------------------
    # LAYER 1: Exact argmin `read_first_matching(not_on_d0)` -> execute move!
    # ------------------------------------------------------------------
    prog.next_layer()
    mover = prog.read_first_matching("mv", not_on_d0, fields=id_bits)

    # Check if THIS disk is the chosen non-d0 mover (4-bit ID match!)
    match_bits = [
        (id_bits[b] & mover[f"id{b}"]) | (~id_bits[b] & ~mover[f"id{b}"])
        for b in range(4)
    ]
    am_mover = not_on_d0 & match_bits[0] & match_bits[1] & match_bits[2] & match_bits[3]

    # Case A (active & ~phase & is_d0): Disk 0 cycles:
    #   if N is odd:  0->2, 2->1, 1->0
    #   if N is even: 0->1, 1->2, 2->0
    move_d0 = active & ~phase & is_d0
    d0_next_p0 = Mux(d0_odd_flag, peg1, peg2)
    d0_next_p1 = Mux(d0_odd_flag, peg2, peg0)
    d0_next_p2 = Mux(d0_odd_flag, peg0, peg1)

    # Case B (active & phase & am_mover): move k* to the unique 3rd peg (~my_peg & ~d0_peg)!
    move_other = active & phase & am_mover
    other_next_p0 = ~peg0 & ~d0_p0
    other_next_p1 = ~peg1 & ~d0_p1
    other_next_p2 = ~peg2 & ~d0_p2

    prog.update(peg0, Mux(move_d0, d0_next_p0, Mux(move_other, other_next_p0, peg0)))
    prog.update(peg1, Mux(move_d0, d0_next_p1, Mux(move_other, other_next_p1, peg1)))
    prog.update(peg2, Mux(move_d0, d0_next_p2, Mux(move_other, other_next_p2, peg2)))
    # Flip phase only while active (so once halted, phase freezes too -> exact fixed point!)
    prog.update(phase, Mux(active, ~phase, phase))

    # Readout: output each disk's current peg ("p0", "p1", "p2")
    prog.readout("p0", bias=0.0, weights={peg0: 5.0})
    prog.readout("p1", bias=0.0, weights={peg1: 5.0})
    prog.readout("p2", bias=0.0, weights={peg2: 5.0})
    return prog


def verify_hanoi_trajectory(rt: LoopedTransformerRuntime, N: int):
    """Verify EVERY SINGLE MOVE of the 2^N - 1 Tower of Hanoi trajectory against legal rules!"""
    c2i = {c: i for i, c in enumerate(rt.compiled.vocab)}
    toks = ["d0_odd" if N % 2 == 1 else "d0_even"] + [f"d{k}" for k in range(1, N)]
    X = torch.tensor([[c2i[t] for t in toks]], dtype=torch.long)

    h = rt.embed_1d(X)
    prev_pegs = [0] * N
    expected_moves = (1 << N) - 1

    for step in range(1, expected_moves + 1):
        h = rt.step(h)
        cur_pegs = rt.readout(h).argmax(dim=-1)[0].tolist()
        changed = [k for k in range(N) if cur_pegs[k] != prev_pegs[k]]
        assert len(changed) == 1, f"N={N} step {step}: expected 1 disk moved, got {changed}"
        d = changed[0]
        src, dst = prev_pegs[d], cur_pegs[d]
        # Verify legality: no smaller disk on src or dst!
        for smaller in range(d):
            assert prev_pegs[smaller] != src, f"N={N} step {step}: disk {smaller} blocked src={src}"
            assert prev_pegs[smaller] != dst, f"N={N} step {step}: disk {smaller} blocked dst={dst}"
        prev_pegs = cur_pegs

    assert all(p == 2 for p in prev_pegs), f"N={N}: final pegs {prev_pegs} != all 2!"
    # Loop 2^N flips `active` 1->0 (pegs stay unchanged); loop 2^N + 1 is exact fixed point!
    h_halt = rt.step(h)
    assert rt.readout(h_halt).argmax(dim=-1)[0].tolist() == [2] * N
    h_after = rt.step(h_halt)
    dh = (h_after - h_halt).abs().max().item()
    assert dh < 1e-9, f"N={N}: did not halt cleanly, max |dh|={dh}"
    return expected_moves, dh


def main():
    t0 = time.time()
    compiled = compile_program(build_hanoi_program(max_disks=16))
    ms = (time.time() - t0) * 1000.0
    print("=" * 72)
    print(f"Demo 6: Compiled '{compiled.name}' in {ms:.2f} ms (2-Layer Looped Transformer!)")
    print(f"  n_layers={len(compiled.layers)}, d_model={compiled.d_model}, d_mlp_total={compiled.d_mlp}")
    print(f"  Params: total={compiled.total_params():,} | block={compiled.block_params():,} | "
          f"nonzero={compiled.nonzero_params():,}")
    print("=" * 72)

    rt = LoopedTransformerRuntime(compiled, dtype=torch.float64)
    for N in [3, 4, 5, 6, 8]:
        moves, dh = verify_hanoi_trajectory(rt, N)
        print(f"  N={N:2d} disks: ALL {moves:3d}/{moves:3d} moves 100% legal -> all on Peg 2! (halt |dh|={dh:.2e})")


if __name__ == "__main__":
    main()
