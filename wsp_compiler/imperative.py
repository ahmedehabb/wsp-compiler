"""
Level 4: General Imperative Program -> Exact Looped Transformer Compiler.

Compiles sequential imperative algorithms (named unsigned integer registers,
Program Counter `PC`, `while` loops, `if/goto` branches, `+`, `-`, `<`, `==`, `HALT`)
directly onto our standard Looped Transformer IR (`Program` + `compile_program`)!

Zero custom ops: every loop executes one instruction, advances `PC`, and freezes at
an exact fixed point (`|dh| = 0.0`) upon `HALT`.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

from .ir import Program, Expr, BitRef, Const, Mux, AnyOf
from .int_reg import IntExpr, IntMux


@dataclass
class _AssignStmt:
    target: str
    rhs_fn: Callable[[Dict[str, IntExpr]], IntExpr]


@dataclass
class _BranchStmt:
    cond_fn: Callable[[Dict[str, IntExpr]], Expr]
    true_label: str
    false_label: Optional[str] = None  # None -> fall through to next line


@dataclass
class _GotoStmt:
    label: str


@dataclass
class _HaltStmt:
    pass


class ImperativeProgram:
    """
    Builder for sequential imperative programs compiled into a 1-Layer Looped Transformer!

    Example (Euclidean GCD):
        imp = ImperativeProgram("gcd", width=4, registers=["a", "b"])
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
    """

    def __init__(
        self,
        name: str,
        width: int,
        registers: Sequence[str],
        output_reg: Optional[str] = None,
    ):
        self.name = name
        self.width = width
        self.registers = list(registers)
        self.output_reg = output_reg or self.registers[0]
        self.stmts: List[Union[_AssignStmt, _BranchStmt, _GotoStmt, _HaltStmt]] = []
        self.labels: Dict[str, int] = {}

    def label(self, name: str) -> None:
        self.labels[name] = len(self.stmts)

    def assign(self, reg: str, rhs_fn: Callable[[Dict[str, IntExpr]], IntExpr]) -> None:
        if reg not in self.registers:
            raise ValueError(f"Unknown register '{reg}'")
        self.stmts.append(_AssignStmt(reg, rhs_fn))

    def if_goto(
        self,
        cond_fn: Callable[[Dict[str, IntExpr]], Expr],
        true_label: str,
        false_label: Optional[str] = None,
    ) -> None:
        self.stmts.append(_BranchStmt(cond_fn, true_label, false_label))

    def goto(self, label: str) -> None:
        self.stmts.append(_GotoStmt(label))

    def halt(self) -> None:
        self.stmts.append(_HaltStmt())

    def to_looped_program(
        self,
        vocab: Sequence[str],
        init_fns: Dict[str, Callable[[str], int]],
    ) -> Program:
        """
        Lower this imperative program into a standard 1-Layer Looped Transformer `Program`!
        Each input token runs an independent instance of the imperative program in parallel
        (SIMD execution across all tokens in the batch/sequence!).
        """
        n_lines = len(self.stmts)
        if n_lines == 0:
            raise ValueError("ImperativeProgram has no statements")

        prog = Program(name=self.name, vocab=vocab, geometry="1d", max_grid_size=64)

        # Allocate one-hot Program Counter `pc_0 .. pc_{n_lines-1}` (starts at pc_0 = 1)
        pcs = [prog.state(f"pc_{i}", init_chars=vocab if i == 0 else ()) for i in range(n_lines)]

        # Allocate unsigned `width`-bit integer registers
        regs: Dict[str, IntExpr] = {}
        for rname in self.registers:
            regs[rname] = prog.int_state(rname, width=self.width, init_fn=init_fns.get(rname, lambda _: 0))

        # Build next-PC triggers for every line j: list of conditions that transition into line j
        next_pc_triggers: List[List[Expr]] = [[] for _ in range(n_lines)]
        reg_writes: Dict[str, List[Tuple[Expr, IntExpr]]] = {r: [] for r in self.registers}

        for i, st in enumerate(self.stmts):
            pc_i = pcs[i]
            if isinstance(st, _AssignStmt):
                rhs = st.rhs_fn(regs)
                reg_writes[st.target].append((pc_i, rhs))
                if i + 1 < n_lines:
                    next_pc_triggers[i + 1].append(pc_i)
            elif isinstance(st, _BranchStmt):
                cond = st.cond_fn(regs)
                t_idx = self.labels[st.true_label]
                f_idx = self.labels[st.false_label] if st.false_label is not None else (i + 1)
                next_pc_triggers[t_idx].append(pc_i & cond)
                if f_idx < n_lines:
                    next_pc_triggers[f_idx].append(pc_i & ~cond)
            elif isinstance(st, _GotoStmt):
                next_pc_triggers[self.labels[st.label]].append(pc_i)
            elif isinstance(st, _HaltStmt):
                # Self-loop on HALT line -> exact fixed point (|dh| = 0)!
                next_pc_triggers[i].append(pc_i)

        # Emit PC updates
        for j in range(n_lines):
            prog.update(pcs[j], AnyOf(*next_pc_triggers[j]) if next_pc_triggers[j] else Const(0))

        # Emit register updates (chained IntMux over disjoint one-hot pc_i triggers!)
        for rname, writes in reg_writes.items():
            if not writes:
                continue
            cur_expr = regs[rname]
            for cond, val_expr in reversed(writes):
                cur_expr = IntMux(cond, val_expr, cur_expr)
            prog.update_int(regs[rname], cur_expr)

        # Readout: exact bit-matching for output_reg (values 0 .. 2^width - 1 mapped to first 2^width vocab ids)
        out_r = regs[self.output_reg]
        n_vals = min(1 << self.width, len(vocab))
        for v in range(n_vals):
            w = {}
            bias = 0.0
            for b in range(self.width):
                if (v >> b) & 1:
                    w[out_r.bits[b]] = 2.0
                    bias -= 1.0
                else:
                    w[out_r.bits[b]] = -2.0
                    bias += 1.0
            prog.readout(vocab[v], bias=bias, weights=w)
        for v in range(n_vals, len(vocab)):
            prog.readout(vocab[v], bias=-100.0)

        return prog
