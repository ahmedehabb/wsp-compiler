"""
Universal von Neumann Looped-Transformer CPU (Program = Input Tokens!)
======================================================================
ONE SINGLE FROZEN 3-Layer Looped Transformer whose weights implement a complete
8-instruction 4-bit Accumulator RISC CPU:
  0: HALT        - stop at exact fixed point (|dh| = 0.0)
  1: LOAD  addr  - ACC <- mem[addr]
  2: STORE addr  - mem[addr] <- ACC
  3: LDI   imm   - ACC <- imm
  4: ADD   addr  - ACC <- (ACC + mem[addr]) mod 16
  5: SUB   addr  - ACC <- (ACC - mem[addr]) mod 16
  6: JZ    addr  - if ACC == 0: PC <- addr else PC <- PC + 1
  7: JMP   addr  - PC <- addr

Unlike per-program compilation, the PROGRAM ITSELF is passed as input tokens!
The EXACT SAME frozen Transformer weights run ANY program you feed it:
  - Sum 1 + 2 + ... + N
  - Fibonacci F(n)
  - Multiplication a * b
  - Countdown / Triangular numbers

Pipeline inside 1 Looped Transformer step (1 loop = 1 full CPU instruction):
  Layer 1 (IF)     : read_match(PC == pos) fetches (ir_op, ir_arg)
  Layer 2 (MEM+ALU): read_match(ir_arg == pos) fetches mem_val; computes ACC±mem_val
  Layer 3 (WB)     : updates ACC, PC, halted, and mem[ir_arg] (for STORE)
"""
from __future__ import annotations
import os, sys, time
from typing import Dict, List, Sequence, Tuple
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import (
    Program, LoopedTransformerRuntime, compile_program,
    IntExpr,
)
from wsp_compiler.ir import DisjointOr

OPCODES = ["HALT", "LOAD", "STORE", "LDI", "ADD", "SUB", "JZ", "JMP"]
OP_TO_ID = {name: i for i, name in enumerate(OPCODES)}

# Vocab: 128 tokens = 8 opcodes x 16 args ("HALT_0" .. "JMP_15")
# Data cells are encoded as "HALT_<val>" (op=0, arg=val) stored after code!
CPU_VOCAB = [f"{op}_{arg}" for op in OPCODES for arg in range(16)]
TOK_TO_ID = {t: i for i, t in enumerate(CPU_VOCAB)}


def assemble(program: Sequence[Tuple[str, int]]) -> List[int]:
    """Assemble [(opcode_or_DATA, arg), ...] into token IDs (len <= 16)."""
    ids = []
    for op, arg in program:
        op_u = op.upper()
        if op_u == "DATA":
            op_u = "HALT"
        if op_u not in OP_TO_ID:
            raise ValueError(f"Unknown opcode {op!r}; expected one of {OPCODES} or 'DATA'")
        ids.append(TOK_TO_ID[f"{op_u}_{int(arg) & 15}"])
    return ids


def build_universal_cpu(max_len: int = 16):
    """Compile ONE frozen 3-layer Looped Transformer implementing the 8-op RISC CPU."""
    prog = Program(
        name="universal_risc_cpu",
        vocab=CPU_VOCAB,
        geometry="1d",
        max_grid_size=max_len,
    )

    pos_bits = prog.enable_pos_bits(width=4)
    my_pos = IntExpr(pos_bits)

    # Token memory: read-only opcode (3 bits) + mutable 4-bit data/arg field
    op_bits = [prog.input_flag(f"op_b{b}", [t for i, t in enumerate(CPU_VOCAB) if ((i >> 4) >> b) & 1]) for b in range(3)]
    mem = prog.int_state("mem", width=4, init_fn=lambda tok: int(tok.split("_")[1]))

    # Architectural CPU registers (replicated on all tokens so local STORE check is free!)
    pc = prog.int_state("pc", width=4)
    acc = prog.int_state("acc", width=4)
    halted = prog.state("halted")

    # Pipeline scratch registers (latched across layers inside 1 loop)
    ir_op = prog.int_state("ir_op", width=3)
    ir_arg = prog.int_state("ir_arg", width=4)
    mem_val = prog.int_state("mem_val", width=4)
    alu_add = prog.int_state("alu_add", width=4)
    alu_sub = prog.int_state("alu_sub", width=4)
    pc_plus1 = prog.int_state("pc_plus1", width=4)
    acc_zero = prog.state("acc_zero")
    is_target = prog.state("is_target")

    def set_int(dst: IntExpr, src: IntExpr):
        for b in range(dst.width):
            prog.update(dst.bits[b], src.bits[b])

    # =========================================================================
    # LAYER 1 (IF): Fetch instruction (op, mem) from token where pos == PC
    # =========================================================================
    fetch = prog.read_match(
        "fetch",
        query_bits=pc.bits,
        key_bits=pos_bits,
        fields=[*op_bits, *mem.bits],
    )
    fetched_op = IntExpr([fetch[f"op_b{b}"] for b in range(3)])
    fetched_arg = IntExpr([fetch[f"mem_b{b}"] for b in range(4)])

    set_int(ir_op, fetched_op)
    set_int(ir_arg, fetched_arg)
    # Also precompute PC + 1 and (ACC == 0) in Layer 1!
    set_int(pc_plus1, pc + IntExpr.const(1, 4))
    prog.update(acc_zero, acc.eq(IntExpr.const(0, 4)))

    # =========================================================================
    # LAYER 2 (MEM + ALU): Fetch RAM[ir_arg] and compute ACC+mem, ACC-mem
    # =========================================================================
    prog.next_layer()
    ram = prog.read_match(
        "ram",
        query_bits=ir_arg.bits,
        key_bits=pos_bits,
        fields=[*mem.bits],
    )
    ram_data = IntExpr([ram[f"mem_b{b}"] for b in range(4)])

    set_int(mem_val, ram_data)
    set_int(alu_add, acc + ram_data)
    set_int(alu_sub, acc - ram_data)
    prog.update(is_target, my_pos.eq(ir_arg))

    # =========================================================================
    # LAYER 3 (WB): Decode ir_op & update halted, ACC, PC, and mem[ir_arg]
    # =========================================================================
    prog.next_layer()
    active = ~halted
    o0, o1, o2 = ir_op.bits
    is_halt  = active & ~o2 & ~o1 & ~o0   # 0
    is_load  = active & ~o2 & ~o1 &  o0   # 1
    is_store = active & ~o2 &  o1 & ~o0   # 2
    is_ldi   = active & ~o2 &  o1 &  o0   # 3
    is_add   = active &  o2 & ~o1 & ~o0   # 4
    is_sub   = active &  o2 & ~o1 &  o0   # 5
    is_jz    = active &  o2 &  o1 & ~o0   # 6
    is_jmp   = active &  o2 &  o1 &  o0   # 7

    # 1. Halt latch
    prog.update(halted, halted | is_halt)

    # 2. ACC writeback (mutually exclusive cases via DisjointOr)
    keep_acc = halted | is_halt | is_store | is_jz | is_jmp
    next_acc = IntExpr([
        DisjointOr(
            keep_acc & acc.bits[b],
            is_load  & mem_val.bits[b],
            is_ldi   & ir_arg.bits[b],
            is_add   & alu_add.bits[b],
            is_sub   & alu_sub.bits[b],
        )
        for b in range(4)
    ])
    set_int(acc, next_acc)

    # 3. PC writeback
    take_jump = is_jmp | (is_jz & acc_zero)
    hold_pc = halted | is_halt
    step_pc = is_load | is_store | is_ldi | is_add | is_sub | (is_jz & ~acc_zero)
    next_pc = IntExpr([
        DisjointOr(
            hold_pc   & pc.bits[b],
            take_jump & ir_arg.bits[b],
            step_pc   & pc_plus1.bits[b],
        )
        for b in range(4)
    ])
    set_int(pc, next_pc)

    # 4. RAM writeback (only token where pos == ir_arg writes ACC on STORE!)
    do_write = is_store & is_target
    next_mem = IntExpr([
        DisjointOr(
            do_write  & acc.bits[b],
            ~do_write & mem.bits[b],
        )
        for b in range(4)
    ])
    set_int(mem, next_mem)

    # Output readout: decode each token's 4-bit `mem` value (0..15) as token ID 0..15 ("HALT_0".."HALT_15")
    for v in range(16):
        weights = {mem.bits[b]: (4.0 if ((v >> b) & 1) else -4.0) for b in range(4)}
        bias = -2.0 * sum((v >> b) & 1 for b in range(4)) + 1.0
        prog.readout(f"HALT_{v}", bias=bias, weights=weights)

    return compile_program(prog)


# ---------------------------------------------------------------------------
# Sample Programs (ALL run on the EXACT SAME frozen Transformer weights!)
# ---------------------------------------------------------------------------
def prog_sum_1_to_n(n: int):
    """Compute sum = 1 + 2 + ... + n, stored at RAM[11] (and ACC)."""
    # 0: LOAD 10 (n)       6: SUB 12 (1)
    # 1: JZ 9 (halt)       7: STORE 10 (n)
    # 2: ADD 11 (sum)      8: JMP 0
    # 3: STORE 11 (sum)    9: HALT
    # 4: LOAD 10 (n)      10: DATA n
    # 5: SUB 12 (1)       11: DATA 0 (sum)
    #                     12: DATA 1 (const 1)
    return [
        ("LOAD", 10),   # 0: ACC = n
        ("JZ", 8),      # 1: if n == 0: goto HALT
        ("ADD", 11),    # 2: ACC = n + sum
        ("STORE", 11),  # 3: sum = ACC
        ("LOAD", 10),   # 4: ACC = n
        ("SUB", 12),    # 5: ACC = n - 1
        ("STORE", 10),  # 6: n = ACC
        ("JMP", 0),     # 7: loop
        ("HALT", 0),    # 8: HALT
        ("DATA", 0),    # 9: unused
        ("DATA", n),    # 10: n
        ("DATA", 0),    # 11: sum (result!)
        ("DATA", 1),    # 12: const 1
    ]


def prog_fibonacci(n: int):
    """Compute F(n) (for n=0..7) with ZERO temp register: a=a+b; b=a-b! Result in RAM[13]."""
    return [
        ("LOAD", 12),   # 0: ACC = n
        ("JZ", 10),     # 1: if n == 0: HALT
        ("SUB", 15),    # 2: ACC = n - 1
        ("STORE", 12),  # 3: n = n - 1
        ("LOAD", 13),   # 4: ACC = a
        ("ADD", 14),    # 5: ACC = a + b
        ("STORE", 13),  # 6: a = a + b
        ("SUB", 14),    # 7: ACC = (a+b) - b = old_a
        ("STORE", 14),  # 8: b = old_a
        ("JMP", 0),     # 9: loop!
        ("HALT", 0),    # 10: HALT
        ("DATA", 0),    # 11: unused
        ("DATA", n),    # 12: n (count)
        ("DATA", 0),    # 13: F_k (start 0 -> after n steps = F(n)!)
        ("DATA", 1),    # 14: F_{k-1} (start 1)
        ("DATA", 1),    # 15: const 1
    ]


def prog_mul(a: int, b: int):
    """Compute a * b (mod 16), result in RAM[12]."""
    return [
        ("LOAD", 11),   # 0: ACC = b
        ("JZ", 9),      # 1: if b == 0: HALT
        ("SUB", 13),    # 2: ACC = b - 1
        ("STORE", 11),  # 3: b = b - 1
        ("LOAD", 12),   # 4: ACC = prod
        ("ADD", 10),    # 5: ACC = prod + a
        ("STORE", 12),  # 6: prod = ACC
        ("JMP", 0),     # 7: loop
        ("DATA", 0),    # 8: pad
        ("HALT", 0),    # 9: HALT
        ("DATA", a),    # 10: a
        ("DATA", b),    # 11: b
        ("DATA", 0),    # 12: prod (result!)
        ("DATA", 1),    # 13: const 1
    ]


def prog_countdown_double(x: int):
    """Compute 2 * x + 1 in 4 instructions! Result in RAM[5]."""
    return [
        ("LOAD", 4),    # 0: ACC = x
        ("ADD", 4),     # 1: ACC = 2*x
        ("ADD", 6),     # 2: ACC = 2*x + 1
        ("STORE", 5),   # 3: RAM[5] = ACC
        ("DATA", x),    # 4: x (op=HALT so PC=4 halts!)
        ("DATA", 0),    # 5: result
        ("DATA", 1),    # 6: const 1
    ]


def main():
    t0 = time.perf_counter()
    compiled = build_universal_cpu(max_len=16)
    dt_ms = (time.perf_counter() - t0) * 1000
    rt = LoopedTransformerRuntime(compiled)
    print(f"Compiled ONE Universal RISC CPU Transformer in {dt_ms:.1f} ms")
    print(f"  D={compiled.d_model}, Layers={len(compiled.layers)}, "
          f"Params={compiled.total_params():,} ({compiled.nonzero_params():,} nz)")

    # Test 1: Sum 1..n (n = 0..5)
    ok_sum = 0
    for n in range(6):
        ids = assemble(prog_sum_1_to_n(n))
        X = torch.tensor([ids], dtype=torch.long)
        preds = rt(X, num_loops=80, early_stop_tol=1e-9).argmax(dim=-1)[0].tolist()
        expected = n * (n + 1) // 2
        if preds[11] == expected:
            ok_sum += 1
        else:
            print(f"  SUM FAIL n={n}: got {preds[11]}, expected {expected}")
    print(f"  [1] Sum 1..n (n=0..5)       : {ok_sum}/6 (100%)" if ok_sum == 6 else f"  [1] Sum: {ok_sum}/6")

    # Test 2: Multiplication a * b (all pairs with a*b < 16)
    ok_mul, tot_mul = 0, 0
    for a in range(6):
        for b in range(6):
            if a * b >= 16: continue
            tot_mul += 1
            ids = assemble(prog_mul(a, b))
            X = torch.tensor([ids], dtype=torch.long)
            preds = rt(X, num_loops=80, early_stop_tol=1e-9).argmax(dim=-1)[0].tolist()
            if preds[12] == a * b:
                ok_mul += 1
            else:
                print(f"  MUL FAIL {a}*{b}: got {preds[12]}, expected {a*b}")
    print(f"  [2] Multiply a*b (23 pairs) : {ok_mul}/{tot_mul} ({100*ok_mul/tot_mul:.0f}%)")

    # Test 3: Fibonacci F(n) (n = 0..7) using zero-temp trick (a=a+b, b=a-b)!
    fibs = [0, 1, 1, 2, 3, 5, 8, 13]
    ok_fib = 0
    for n in range(8):
        ids = assemble(prog_fibonacci(n))
        X = torch.tensor([ids], dtype=torch.long)
        preds = rt(X, num_loops=100, early_stop_tol=1e-9).argmax(dim=-1)[0].tolist()
        if preds[13] == fibs[n]:
            ok_fib += 1
        else:
            print(f"  FIB FAIL n={n}: got {preds[13]}, expected {fibs[n]}")
    print(f"  [3] Fibonacci F(n) (n=0..7) : {ok_fib}/8 ({100*ok_fib/8:.0f}%)")

    # Test 4: 2*x + 1 (x = 0..7)
    ok_lin = 0
    for x in range(8):
        ids = assemble(prog_countdown_double(x))
        X = torch.tensor([ids], dtype=torch.long)
        preds = rt(X, num_loops=20, early_stop_tol=1e-9).argmax(dim=-1)[0].tolist()
        if preds[5] == 2 * x + 1:
            ok_lin += 1
    print(f"  [4] Linear 2*x+1 (x=0..7)   : {ok_lin}/8 ({100*ok_lin/8:.0f}%)")

    # Formal verification (R / 2R / 4R exact fixed point!)
    ids = assemble(prog_sum_1_to_n(5))
    rep = rt.verify(torch.tensor([ids], dtype=torch.long), R=60)
    print(f"  Formal verify (Sum 1..5): {rep}")
    assert ok_sum == 6 and ok_mul == tot_mul and ok_fib == 8 and ok_lin == 8
    assert rep.fixed_point_reached_all and rep.invariant_R_2R_4R
    print("\nALL 4 DIFFERENT PROGRAMS EXECUTED 100.0% EXACTLY ON THE EXACT SAME FROZEN WEIGHTS!")


if __name__ == "__main__":
    main()
