"""
Pure-Python Function -> Exact Standard Looped Transformer Compiler!

Zero LLMs, zero manual DSL boilerplate, zero manual weight math!
Pass ANY standard Python function using unsigned integer variables, `if / elif / else`,
`while` loops, `+`, `-`, `+=`, `-=`, `==`, `!=`, `<`, `<=`, `>`, `>=`, `and`, `or`, `not`,
and `return` — and `compile_python_function(fn)` deterministically compiles it into an
exact, formally-verified 1-Layer PyTorch Looped Transformer!

Example:
    def gcd(a, b):
        while b != 0:
            if a > b:
                a = a - b
            else:
                b = b - a
        return a

    compiled = compile_python_function(gcd, width=4)
"""

from __future__ import annotations
import ast
import inspect
import textwrap
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .ir import Program, Expr, BitRef, Const, AnyOf, DisjointOr
from .int_reg import IntExpr, IntMux, IntMin, IntMax
from .imperative import ImperativeProgram
from .compiler import compile_program, CompiledTransformer
from .runtime import LoopedTransformerRuntime


def _const_pow2(node: ast.AST) -> Optional[int]:
    """If `node` is a positive power-of-2 integer constant 2**k, return k; else None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        v = int(node.value)
        if v > 0 and (v & (v - 1)) == 0:
            return v.bit_length() - 1
    return None


def _const_int(node: ast.AST) -> Optional[int]:
    """Extract an integer literal (including unary `-c` / `+c`), or None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _const_int(node.operand)
        return -v if v is not None else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _const_int(node.operand)
    return None


def _mul_const_int(expr: IntExpr, c: int, width: int) -> IntExpr:
    """Exact multiplication `expr * c` for integer constant `c` via binary shift-and-add."""
    if c == 0:
        return IntExpr.const(0, width)
    neg = c < 0
    k = -c if neg else c
    acc: Optional[IntExpr] = None
    bit = 0
    while k > 0:
        if k & 1:
            term = expr << bit if bit > 0 else expr
            acc = term if acc is None else (acc + term)
        k >>= 1
        bit += 1
    assert acc is not None
    return acc.neg() if neg else acc
from ._validation import validate_integer, validate_positive_int, validate_width


@dataclass
class CompiledPythonFunction:
    """Wrapper holding both the exact `CompiledTransformer` weights and a clean callable runtime."""
    fn_name: str
    arg_names: List[str]
    width: int
    compiled: CompiledTransformer
    runtime: LoopedTransformerRuntime
    code_lines: List[str]
    signed: bool = False

    def __call__(self, *args: int, max_loops: int = 120) -> int:
        if len(args) != len(self.arg_names):
            raise TypeError(f"{self.fn_name}() takes {len(self.arg_names)} args, got {len(args)}")
        values = tuple(
            validate_integer(value, self.width, self.signed, self.arg_names[index])
            for index, value in enumerate(args)
        )
        key = "_".join(str(value) for value in values)
        if key not in self.compiled.vocab:
            raise ValueError(
                f"inputs {values!r} are outside the compiled input_domain for {self.fn_name}"
            )
        tok_id = self.compiled.vocab.index(key)
        X = torch.tensor([[tok_id]], dtype=torch.long)
        pred = int(self.runtime(X, num_loops=max_loops, early_stop_tol=1e-9).argmax(dim=-1)[0, 0].item())
        if self.signed and pred >= (1 << (self.width - 1)):
            pred -= (1 << self.width)
        return pred


def compile_python_function(
    fn: Callable,
    width: int = 4,
    input_domain: Optional[Sequence[Tuple[int, ...]]] = None,
    signed: bool = False,
) -> CompiledPythonFunction:
    """
    Deterministically compile a plain Python function `fn(a, b, ...)` into a standard
    1-Layer PyTorch Looped Transformer!
    """
    width = validate_width(width)
    src = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(src)
    func_def = tree.body[0]
    assert isinstance(func_def, ast.FunctionDef), "Expected a Python `def` function"

    arg_names = [a.arg for a in func_def.args.args]
    if not arg_names:
        raise ValueError("Function must take at least one integer argument")

    # 1. Discover all local variables assigned anywhere in the function body
    assigned_vars: List[str] = []
    has_tuple_assign = False
    for node in ast.walk(func_def):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id not in arg_names and t.id not in assigned_vars:
                    assigned_vars.append(t.id)
                elif isinstance(t, ast.Tuple):
                    has_tuple_assign = True
                    for elt in t.elts:
                        if isinstance(elt, ast.Name) and elt.id not in arg_names and elt.id not in assigned_vars:
                            assigned_vars.append(elt.id)
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Name) and node.target.id not in arg_names and node.target.id not in assigned_vars:
                assigned_vars.append(node.target.id)
        elif isinstance(node, ast.For):
            if isinstance(node.target, ast.Name) and node.target.id not in arg_names and node.target.id not in assigned_vars:
                assigned_vars.append(node.target.id)

    swap_regs = ["__swap0", "__swap1"] if has_tuple_assign else []
    all_regs = list(arg_names) + assigned_vars + swap_regs + ["__ret"]
    imp = ImperativeProgram(name=f"py_{func_def.name}", width=width, registers=all_regs, output_reg="__ret")

    lbl_counter = [0]
    code_lines: List[str] = []

    def fresh_label(prefix: str) -> str:
        lbl_counter[0] += 1
        return f"{prefix}_{lbl_counter[0]}"

    def make_int_eval(node: ast.AST) -> Callable[[Dict[str, IntExpr]], IntExpr]:
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            val = int(node.value)
            return lambda r, v=val: IntExpr.const(v, width)
        if isinstance(node, ast.Name):
            nm = node.id
            return lambda r, n=nm: r[n]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            cf = make_int_eval(node.operand)
            return lambda r, f=cf: f(r).neg()
        if isinstance(node, ast.BinOp):
            lf = make_int_eval(node.left)
            rf = make_int_eval(node.right)
            if isinstance(node.op, ast.Add):
                return lambda r, a=lf, b=rf: a(r) + b(r)
            if isinstance(node.op, ast.Sub):
                return lambda r, a=lf, b=rf: a(r) - b(r)
            if isinstance(node.op, ast.BitAnd):
                return lambda r, a=lf, b=rf: a(r) & b(r)
            if isinstance(node.op, ast.BitOr):
                return lambda r, a=lf, b=rf: a(r) | b(r)
            if isinstance(node.op, ast.BitXor):
                return lambda r, a=lf, b=rf: a(r) ^ b(r)
            if isinstance(node.op, ast.RShift) and isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
                k = int(node.right.value)
                return lambda r, a=lf, sh=k: a(r) >> sh
            if isinstance(node.op, ast.LShift) and isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
                k = int(node.right.value)
                return lambda r, a=lf, sh=k: a(r) << sh
            if isinstance(node.op, ast.FloorDiv) and not signed:
                k = _const_pow2(node.right)
                if k is not None:
                    return lambda r, a=lf, sh=k: a(r) >> sh
            if isinstance(node.op, ast.Mod):
                k = _const_pow2(node.right)
                if k is not None:
                    mask = (1 << k) - 1
                    return lambda r, a=lf, m=mask: a(r) & IntExpr.const(m, width)
            if isinstance(node.op, ast.Mult):
                c_r = _const_int(node.right)
                if c_r is not None:
                    return lambda r, a=lf, c=c_r: _mul_const_int(a(r), c, width)
                c_l = _const_int(node.left)
                if c_l is not None:
                    return lambda r, b=rf, c=c_l: _mul_const_int(b(r), c, width)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "abs" and len(node.args) == 1:
                af = make_int_eval(node.args[0])
                if signed:
                    return lambda r, a=af: IntMux(a(r).signed_lt(IntExpr.const(0, width)), a(r).neg(), a(r))
                return af
            if node.func.id in ("min", "max") and len(node.args) >= 2:
                arg_fs = [make_int_eval(a) for a in node.args]
                is_min = node.func.id == "min"
                def _minmax(r, fs=arg_fs, mn=is_min):
                    acc = fs[0](r)
                    for f in fs[1:]:
                        b = f(r)
                        if mn:
                            acc = IntMux(acc.signed_lt(b), acc, b) if signed else IntMin(acc, b)
                        else:
                            acc = IntMux(acc.signed_gt(b), acc, b) if signed else IntMax(acc, b)
                    return acc
                return _minmax
        raise NotImplementedError(f"Unsupported integer expression: {ast.dump(node)}")

    def make_bool_eval(node: ast.AST) -> Callable[[Dict[str, IntExpr]], Expr]:
        if isinstance(node, ast.Compare) and len(node.ops) > 1:
            parts = []
            lhs = node.left
            for op, rhs in zip(node.ops, node.comparators):
                parts.append(make_bool_eval(ast.Compare(left=lhs, ops=[op], comparators=[rhs])))
                lhs = rhs
            def _chain(r, funcs=parts):
                acc = funcs[0](r)
                for f in funcs[1:]: acc = acc & f(r)
                return acc
            return _chain
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            lf = make_int_eval(node.left)
            rf = make_int_eval(node.comparators[0])
            op = node.ops[0]
            if isinstance(op, ast.Eq):    return lambda r, a=lf, b=rf: a(r).eq(b(r))
            if isinstance(op, ast.NotEq): return lambda r, a=lf, b=rf: a(r).ne(b(r))
            if signed:
                if isinstance(op, ast.Lt):  return lambda r, a=lf, b=rf: a(r).signed_lt(b(r))
                if isinstance(op, ast.LtE): return lambda r, a=lf, b=rf: a(r).signed_le(b(r))
                if isinstance(op, ast.Gt):  return lambda r, a=lf, b=rf: a(r).signed_gt(b(r))
                if isinstance(op, ast.GtE): return lambda r, a=lf, b=rf: a(r).signed_ge(b(r))
            else:
                if isinstance(op, ast.Lt):  return lambda r, a=lf, b=rf: a(r) < b(r)
                if isinstance(op, ast.LtE): return lambda r, a=lf, b=rf: a(r) <= b(r)
                if isinstance(op, ast.Gt):  return lambda r, a=lf, b=rf: a(r) > b(r)
                if isinstance(op, ast.GtE): return lambda r, a=lf, b=rf: a(r) >= b(r)
        if isinstance(node, ast.BoolOp):
            fs = [make_bool_eval(v) for v in node.values]
            if isinstance(node.op, ast.And):
                def _and(r, funcs=fs):
                    acc = funcs[0](r)
                    for f in funcs[1:]: acc = acc & f(r)
                    return acc
                return _and
            if isinstance(node.op, ast.Or):
                def _or(r, funcs=fs):
                    acc = funcs[0](r)
                    for f in funcs[1:]: acc = acc | f(r)
                    return acc
                return _or
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            cf = make_bool_eval(node.operand)
            return lambda r, f=cf: ~f(r)
        raise NotImplementedError(f"Unsupported boolean condition: {ast.dump(node)}")

    end_halt_label = fresh_label("halt")
    loop_stack: List[Tuple[str, str]] = []  # (continue_label, break_label)

    def emit_stmts(stmts: List[ast.stmt]) -> None:
        for st in stmts:
            if isinstance(st, ast.Assign):
                assert len(st.targets) == 1
                t = st.targets[0]
                if isinstance(t, ast.Tuple) and isinstance(st.value, ast.Tuple) and len(t.elts) == len(st.value.elts) == 2:
                    emit_stmts([
                        ast.Assign(targets=[ast.Name(id="__swap0", ctx=ast.Store())], value=st.value.elts[0]),
                        ast.Assign(targets=[ast.Name(id="__swap1", ctx=ast.Store())], value=st.value.elts[1]),
                        ast.Assign(targets=[t.elts[0]], value=ast.Name(id="__swap0", ctx=ast.Load())),
                        ast.Assign(targets=[t.elts[1]], value=ast.Name(id="__swap1", ctx=ast.Load())),
                    ])
                    continue
                assert isinstance(t, ast.Name)
                target = t.id
                imp.assign(target, make_int_eval(st.value))
                code_lines.append(f"{len(code_lines)}: {target} = {ast.unparse(st.value)}")
            elif isinstance(st, ast.AugAssign):
                assert isinstance(st.target, ast.Name)
                target = st.target.id
                rhs = ast.BinOp(left=ast.Name(id=target, ctx=ast.Load()), op=st.op, right=st.value)
                imp.assign(target, make_int_eval(rhs))
                code_lines.append(f"{len(code_lines)}: {target} = {ast.unparse(rhs)}")
            elif isinstance(st, ast.If):
                lbl_then = fresh_label("then")
                lbl_else = fresh_label("else")
                lbl_end = fresh_label("endif")
                cond_f = make_bool_eval(st.test)
                if st.orelse:
                    imp.if_goto(cond_f, lbl_then, lbl_else)
                    code_lines.append(f"{len(code_lines)}: if {ast.unparse(st.test)} goto {lbl_then} else {lbl_else}")
                    imp.label(lbl_then)
                    emit_stmts(st.body)
                    imp.goto(lbl_end)
                    code_lines.append(f"{len(code_lines)}: goto {lbl_end}")
                    imp.label(lbl_else)
                    emit_stmts(st.orelse)
                    imp.label(lbl_end)
                else:
                    imp.if_goto(cond_f, lbl_then, lbl_end)
                    code_lines.append(f"{len(code_lines)}: if {ast.unparse(st.test)} goto {lbl_then} else {lbl_end}")
                    imp.label(lbl_then)
                    emit_stmts(st.body)
                    imp.label(lbl_end)
            elif isinstance(st, ast.While):
                lbl_loop = fresh_label("while")
                lbl_body = fresh_label("wbody")
                lbl_exit = fresh_label("wend")
                imp.label(lbl_loop)
                imp.if_goto(make_bool_eval(st.test), lbl_body, lbl_exit)
                code_lines.append(f"{len(code_lines)}: while {ast.unparse(st.test)} (else goto {lbl_exit})")
                imp.label(lbl_body)
                loop_stack.append((lbl_loop, lbl_exit))
                emit_stmts(st.body)
                loop_stack.pop()
                imp.goto(lbl_loop)
                code_lines.append(f"{len(code_lines)}: goto {lbl_loop}")
                imp.label(lbl_exit)
            elif isinstance(st, ast.For):
                assert isinstance(st.target, ast.Name) and isinstance(st.iter, ast.Call) and isinstance(st.iter.func, ast.Name) and st.iter.func.id == "range"
                var_nm = st.target.id
                r_args = st.iter.args
                start_node = ast.Constant(value=0) if len(r_args) == 1 else r_args[0]
                stop_node = r_args[0] if len(r_args) == 1 else r_args[1]
                step_val = _const_int(r_args[2]) if len(r_args) >= 3 else 1
                if step_val is None or step_val <= 0:
                    raise NotImplementedError("range() step must be a positive integer constant")
                imp.assign(var_nm, make_int_eval(start_node))
                code_lines.append(f"{len(code_lines)}: {var_nm} = {ast.unparse(start_node)}")
                lbl_loop, lbl_body, lbl_step, lbl_exit = fresh_label("for"), fresh_label("fbody"), fresh_label("fstep"), fresh_label("fend")
                imp.label(lbl_loop)
                cond_ast = ast.Compare(left=ast.Name(id=var_nm, ctx=ast.Load()), ops=[ast.Lt()], comparators=[stop_node])
                imp.if_goto(make_bool_eval(cond_ast), lbl_body, lbl_exit)
                code_lines.append(f"{len(code_lines)}: for {var_nm} < {ast.unparse(stop_node)}")
                imp.label(lbl_body)
                loop_stack.append((lbl_step, lbl_exit))
                emit_stmts(st.body)
                loop_stack.pop()
                imp.label(lbl_step)
                imp.assign(var_nm, lambda r, v=var_nm, sv=step_val: r[v] + IntExpr.const(sv, width))
                code_lines.append(f"{len(code_lines)}: {var_nm} = {var_nm} + {step_val}")
                imp.goto(lbl_loop)
                code_lines.append(f"{len(code_lines)}: goto {lbl_loop}")
                imp.label(lbl_exit)
            elif isinstance(st, ast.Break):
                if not loop_stack:
                    raise SyntaxError("`break` outside loop")
                imp.goto(loop_stack[-1][1])
                code_lines.append(f"{len(code_lines)}: break -> goto {loop_stack[-1][1]}")
            elif isinstance(st, ast.Continue):
                if not loop_stack:
                    raise SyntaxError("`continue` outside loop")
                imp.goto(loop_stack[-1][0])
                code_lines.append(f"{len(code_lines)}: continue -> goto {loop_stack[-1][0]}")
            elif isinstance(st, ast.Pass):
                continue
            elif isinstance(st, ast.Return):
                assert st.value is not None
                imp.assign("__ret", make_int_eval(st.value))
                code_lines.append(f"{len(code_lines)}: return {ast.unparse(st.value)}")
                imp.goto(end_halt_label)
                code_lines.append(f"{len(code_lines)}: goto {end_halt_label}")
            elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
                continue  # docstring
            else:
                raise NotImplementedError(f"Unsupported statement: {ast.dump(st)}")

    emit_stmts(func_def.body)
    imp.label(end_halt_label)
    imp.halt()
    code_lines.append(f"{len(code_lines)}: HALT")

    # Build vocab: output tokens "out_0".."out_{2^w-1}" + input tuple tokens "a_b_..."
    n_vals = 1 << width
    out_toks = [f"out_{v}" for v in range(n_vals)]
    if input_domain is None:
        vals_range = range(-(1 << (width - 1)), 1 << (width - 1)) if signed else range(n_vals)
        if len(arg_names) == 1:
            input_domain = [(a,) for a in vals_range]
        elif len(arg_names) == 2:
            input_domain = [(a, b) for a in vals_range for b in vals_range]
        else:
            raise ValueError("Please pass `input_domain` for functions with >= 3 arguments")

    normalized_domain = set()
    for item in input_domain:
        if len(item) != len(arg_names):
            raise ValueError(
                f"Each input_domain entry must contain {len(arg_names)} value(s), got {len(item)}"
            )
        normalized_domain.add(tuple(
            validate_integer(value, width, signed, f"input_domain[{index}]")
            for index, value in enumerate(item)
        ))
    if not normalized_domain:
        raise ValueError("input_domain must contain at least one argument tuple")

    in_toks = ["_".join(str(x) for x in tup) for tup in input_domain]
    vocab = out_toks + in_toks

    init_fns = {}
    for idx, nm in enumerate(arg_names):
        init_fns[nm] = lambda t, k=idx: (int(t.split("_")[k]) & (n_vals - 1)) if not t.startswith("out_") else 0

    prog = imp.to_looped_program(vocab=vocab, init_fns=init_fns)
    compiled = compile_program(prog)
    runtime = LoopedTransformerRuntime(compiled, dtype=torch.float64)
    return CompiledPythonFunction(
        fn_name=func_def.name,
        arg_names=arg_names,
        width=width,
        compiled=compiled,
        runtime=runtime,
        code_lines=code_lines,
        signed=signed,
    )


# ---------------------------------------------------------------------------
# Pure-Python Array Function -> Exact Looped Transformer (Random-Access Memory!)
# ---------------------------------------------------------------------------

@dataclass
class CompiledPythonArrayFunction:
    """Callable wrapper for a compiled plain-Python array function `def fn(arr, *scalars):`."""
    fn_name: str
    returns_array: bool
    width: int
    compiled: CompiledTransformer
    runtime: LoopedTransformerRuntime
    code_lines: List[str]
    n_extra_scalars: int = 0
    extra_scalar_names: Tuple[str, ...] = ()
    max_len: int = 8
    signed: bool = False

    def __call__(self, arr: Sequence[int], *extra_scalars: int, max_loops: int = 400):
        if len(extra_scalars) != self.n_extra_scalars:
            raise TypeError(f"{self.fn_name} expects {self.n_extra_scalars} extra scalar arg(s), got {len(extra_scalars)}")
        total_len = len(arr) + self.n_extra_scalars
        if total_len > self.max_len:
            raise ValueError(
                f"{self.fn_name} input uses {total_len} grid positions "
                f"({self.n_extra_scalars} scalar argument(s) and {len(arr)} array elements); "
                f"it was compiled for max_len={self.max_len}"
            )
        scalars = [
            validate_integer(value, self.width, self.signed, name)
            for name, value in zip(self.extra_scalar_names, extra_scalars)
        ]
        values = [
            validate_integer(value, self.width, self.signed, f"arr[{index}]")
            for index, value in enumerate(arr)
        ]
        mask = (1 << self.width) - 1
        seq = [value & mask for value in scalars + values]
        X = torch.tensor([seq], dtype=torch.long)
        preds = self.runtime(X, num_loops=max_loops, early_stop_tol=1e-9).argmax(dim=-1)[0].tolist()
        if self.returns_array:
            result = preds[self.n_extra_scalars:]
            if self.signed:
                sign_bit = 1 << (self.width - 1)
                modulus = 1 << self.width
                result = [value - modulus if value & sign_bit else value for value in result]
            return result
        result = int(preds[0])
        if self.signed and result & (1 << (self.width - 1)):
            result -= 1 << self.width
        return result


def compile_python_array_function(
    fn: Callable,
    width: int = 3,
    max_len: int = 8,
    signed: bool = False,
) -> CompiledPythonArrayFunction:
    """
    Compile a plain Python function operating on a 1D array `def fn(arr):` directly into
    a 1-Layer Looped Transformer with random-access memory (`arr[i]` reads via content-addressed
    `read_match` attention + `arr[i] = val` writes via positional address matching)!

    Supports:
      - `x = arr[expr]` (random-access read)
      - `arr[expr] = val_expr` (random-access write)
      - `in_bounds(expr)` / `expr < len(arr)` (automatic length detection via NULL sentinel!)
      - `while`, `if / elif / else`, `+`, `-`, `+=`, `-=`, `==`, `!=`, `<`, `<=`, `>`, `>=`, `and`, `or`, `not`
      - `return arr` (outputs mutated array) OR `return scalar_var` (outputs scalar at token 0)
    """
    width = validate_width(width)
    max_len = validate_positive_int(max_len, "max_len")
    if max_len > (1 << width):
        raise ValueError(
            f"max_len={max_len} exceeds the {width}-bit positional-address capacity "
            f"({1 << width} input positions)"
        )
    src = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(src)
    func_def = tree.body[0]
    assert isinstance(func_def, ast.FunctionDef)
    if len(func_def.args.args) < 1:
        raise ValueError("Array function must take at least 1 argument, e.g. `def sort(arr):` or `def binary_search(arr, target):`")
    arr_name = func_def.args.args[0].arg
    extra_scalar_args = [a.arg for a in func_def.args.args[1:]]
    n_extra = len(extra_scalar_args)
    if max_len < n_extra:
        raise ValueError(
            f"max_len={max_len} cannot hold the {n_extra} scalar argument(s)"
        )

    # Hoist inline `arr[idx]` reads inside expressions (e.g. `if arr[i] > best:` or `s = s + arr[i]`)
    # into explicit temporary reads `__tmp_k = arr[idx]` so users can write natural Python!
    _tmp_ctr = [0]

    def _hoist_expr(node: ast.AST, pre: List[ast.stmt]) -> ast.AST:
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == arr_name:
            node.slice = _hoist_expr(node.slice, pre)
            tname = f"__tmp_{_tmp_ctr[0]}"
            _tmp_ctr[0] += 1
            pre.append(ast.Assign(targets=[ast.Name(id=tname, ctx=ast.Store())], value=node))
            return ast.Name(id=tname, ctx=ast.Load())
        for field_name, val in ast.iter_fields(node):
            if isinstance(val, ast.AST):
                setattr(node, field_name, _hoist_expr(val, pre))
            elif isinstance(val, list):
                setattr(node, field_name, [_hoist_expr(x, pre) if isinstance(x, ast.AST) else x for x in val])
        return node

    def _hoist_block(stmts: List[ast.stmt]) -> List[ast.stmt]:
        out: List[ast.stmt] = []
        for st in stmts:
            pre: List[ast.stmt] = []
            if isinstance(st, ast.Assign):
                t = st.targets[0]
                is_direct_load = (
                    isinstance(t, ast.Name)
                    and isinstance(st.value, ast.Subscript)
                    and isinstance(st.value.value, ast.Name)
                    and st.value.value.id == arr_name
                )
                if not is_direct_load:
                    st.value = _hoist_expr(st.value, pre)
                out.extend(pre); out.append(st)
            elif isinstance(st, ast.AugAssign):
                st.value = _hoist_expr(st.value, pre)
                out.extend(pre); out.append(st)
            elif isinstance(st, ast.If):
                st.test = _hoist_expr(st.test, pre)
                st.body = _hoist_block(st.body)
                st.orelse = _hoist_block(st.orelse)
                out.extend(pre); out.append(st)
            elif isinstance(st, ast.While):
                st.body = _hoist_block(st.body)
                out.append(st)
            elif isinstance(st, ast.For):
                st.body = _hoist_block(st.body)
                out.append(st)
            elif isinstance(st, ast.Return) and st.value is not None:
                if not (isinstance(st.value, ast.Name) and st.value.id == arr_name):
                    st.value = _hoist_expr(st.value, pre)
                out.extend(pre); out.append(st)
            else:
                out.append(st)
        return out

    func_def.body = _hoist_block(func_def.body)

    # Discover all scalar local variables + whether function returns `arr` or a scalar
    scalar_vars: List[str] = list(extra_scalar_args)
    returns_array = False
    has_tuple_assign = False
    for node in ast.walk(func_def):
        if isinstance(node, ast.Assign):
            t = node.targets[0]
            if isinstance(t, ast.Name) and t.id != arr_name and t.id not in scalar_vars:
                scalar_vars.append(t.id)
            elif isinstance(t, ast.Tuple):
                has_tuple_assign = True
                for elt in t.elts:
                    if isinstance(elt, ast.Name) and elt.id != arr_name and elt.id not in scalar_vars:
                        scalar_vars.append(elt.id)
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Name) and node.target.id != arr_name and node.target.id not in scalar_vars:
                scalar_vars.append(node.target.id)
        elif isinstance(node, ast.For):
            if isinstance(node.target, ast.Name) and node.target.id != arr_name and node.target.id not in scalar_vars:
                scalar_vars.append(node.target.id)
        elif isinstance(node, ast.Return) and isinstance(node.value, ast.Name) and node.value.id == arr_name:
            returns_array = True

    swap_regs = ["__swap0", "__swap1"] if has_tuple_assign else []
    all_scalars = scalar_vars + swap_regs + ["__addr", "__ret"]
    n_vals = 1 << width
    vocab = [str(v) for v in range(n_vals)]
    prog = Program(name=f"py_arr_{func_def.name}", vocab=vocab, geometry="1d", max_grid_size=max_len)

    exists = prog.input_flag("exists", vocab)
    pos_bits = prog.enable_pos_bits(width=width)
    my_pos = IntExpr(pos_bits)

    # Random-access memory cell per token (initialized directly to input arr[k]!)
    mem = prog.int_state("mem", width=width, init_fn=int)
    regs: Dict[str, IntExpr] = {r: prog.int_state(r, width=width) for r in all_scalars}

    # Content-addressed RAM read head: attends to token with `pos_bits == __addr`, reads (exists, mem)!
    mem_rd = prog.read_match("ram", query_bits=regs["__addr"].bits, key_bits=pos_bits, fields=[exists, *mem.bits])
    ram_val = IntExpr([mem_rd[f"mem_b{b}"] for b in range(width)])
    ram_exists = mem_rd.exists

    # Lower Python AST into a flat instruction list
    # Each instruction is a dict: {"op": "assign"|"mem_read"|"mem_write"|"branch"|"goto"|"halt", ...}
    insts: List[dict] = []
    labels: Dict[str, int] = {}
    code_lines: List[str] = []
    lbl_ctr = [0]

    def fresh_lbl(p: str) -> str:
        lbl_ctr[0] += 1
        return f"{p}_{lbl_ctr[0]}"

    def make_int_eval(node: ast.AST) -> Callable[[Dict[str, IntExpr]], IntExpr]:
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            v = int(node.value)
            return lambda r, val=v: IntExpr.const(val, width)
        if isinstance(node, ast.Name):
            nm = node.id
            return lambda r, n=nm: r[n]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            cf = make_int_eval(node.operand)
            return lambda r, f=cf: f(r).neg()
        if isinstance(node, ast.BinOp):
            lf, rf = make_int_eval(node.left), make_int_eval(node.right)
            if isinstance(node.op, ast.Add): return lambda r, a=lf, b=rf: a(r) + b(r)
            if isinstance(node.op, ast.Sub): return lambda r, a=lf, b=rf: a(r) - b(r)
            if isinstance(node.op, ast.BitAnd): return lambda r, a=lf, b=rf: a(r) & b(r)
            if isinstance(node.op, ast.BitOr):  return lambda r, a=lf, b=rf: a(r) | b(r)
            if isinstance(node.op, ast.BitXor): return lambda r, a=lf, b=rf: a(r) ^ b(r)
            if isinstance(node.op, ast.RShift) and isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
                k = int(node.right.value)
                return lambda r, a=lf, sh=k: a(r) >> sh
            if isinstance(node.op, ast.LShift) and isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
                k = int(node.right.value)
                return lambda r, a=lf, sh=k: a(r) << sh
            if isinstance(node.op, ast.FloorDiv) and not signed:
                k = _const_pow2(node.right)
                if k is not None:
                    return lambda r, a=lf, sh=k: a(r) >> sh
            if isinstance(node.op, ast.Mod):
                k = _const_pow2(node.right)
                if k is not None:
                    mask = (1 << k) - 1
                    return lambda r, a=lf, m=mask: a(r) & IntExpr.const(m, width)
            if isinstance(node.op, ast.Mult):
                c_r = _const_int(node.right)
                if c_r is not None:
                    return lambda r, a=lf, c=c_r: _mul_const_int(a(r), c, width)
                c_l = _const_int(node.left)
                if c_l is not None:
                    return lambda r, b=rf, c=c_l: _mul_const_int(b(r), c, width)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "abs" and len(node.args) == 1:
                af = make_int_eval(node.args[0])
                if signed:
                    return lambda r, a=af: IntMux(a(r).signed_lt(IntExpr.const(0, width)), a(r).neg(), a(r))
                return af
            if node.func.id in ("min", "max") and len(node.args) >= 2:
                arg_fs = [make_int_eval(a) for a in node.args]
                is_min = node.func.id == "min"
                def _minmax(r, fs=arg_fs, mn=is_min):
                    acc = fs[0](r)
                    for f in fs[1:]:
                        b = f(r)
                        if mn:
                            acc = IntMux(acc.signed_lt(b), acc, b) if signed else IntMin(acc, b)
                        else:
                            acc = IntMux(acc.signed_gt(b), acc, b) if signed else IntMax(acc, b)
                    return acc
                return _minmax
        raise NotImplementedError(f"Unsupported int expr: {ast.dump(node)}")

    def _is_len_arr(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "len"
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == arr_name
        )

    def make_bool_eval(node: ast.AST) -> Callable[[Dict[str, IntExpr]], Expr]:
        if isinstance(node, ast.Compare) and len(node.ops) > 1:
            parts = []
            lhs = node.left
            for op, rhs in zip(node.ops, node.comparators):
                parts.append(make_bool_eval(ast.Compare(left=lhs, ops=[op], comparators=[rhs])))
                lhs = rhs
            def _chain(r, funcs=parts):
                acc = funcs[0](r)
                for f in funcs[1:]: acc = acc & f(r)
                return acc
            return _chain
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            op = node.ops[0]
            if isinstance(op, ast.Lt) and _is_len_arr(node.comparators[0]):
                # `expr < len(arr)` was pre-loaded into __addr on the prior instruction -> check `ram_exists`!
                return lambda r: ram_exists
            lf, rf = make_int_eval(node.left), make_int_eval(node.comparators[0])
            if isinstance(op, ast.Eq):    return lambda r, a=lf, b=rf: a(r).eq(b(r))
            if isinstance(op, ast.NotEq): return lambda r, a=lf, b=rf: a(r).ne(b(r))
            if signed:
                if isinstance(op, ast.Lt):  return lambda r, a=lf, b=rf: a(r).signed_lt(b(r))
                if isinstance(op, ast.LtE): return lambda r, a=lf, b=rf: a(r).signed_le(b(r))
                if isinstance(op, ast.Gt):  return lambda r, a=lf, b=rf: a(r).signed_gt(b(r))
                if isinstance(op, ast.GtE): return lambda r, a=lf, b=rf: a(r).signed_ge(b(r))
            else:
                if isinstance(op, ast.Lt):  return lambda r, a=lf, b=rf: a(r) < b(r)
                if isinstance(op, ast.LtE): return lambda r, a=lf, b=rf: a(r) <= b(r)
                if isinstance(op, ast.Gt):  return lambda r, a=lf, b=rf: a(r) > b(r)
                if isinstance(op, ast.GtE): return lambda r, a=lf, b=rf: a(r) >= b(r)
        if isinstance(node, ast.BoolOp):
            fs = [make_bool_eval(v) for v in node.values]
            if isinstance(node.op, ast.And):
                def _and(r, funcs=fs):
                    acc = funcs[0](r)
                    for f in funcs[1:]: acc = acc & f(r)
                    return acc
                return _and
            if isinstance(node.op, ast.Or):
                def _or(r, funcs=fs):
                    acc = funcs[0](r)
                    for f in funcs[1:]: acc = acc | f(r)
                    return acc
                return _or
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            cf = make_bool_eval(node.operand)
            return lambda r, f=cf: ~f(r)
        raise NotImplementedError(f"Unsupported bool expr: {ast.dump(node)}")

    def _addr_eval(idx_node: ast.AST):
        base = make_int_eval(idx_node)
        if n_extra == 0:
            return base
        return lambda r, f=base, off=n_extra: f(r) + IntExpr.const(off, width)

    def _emit_len_preload_if_needed(cond_node: ast.AST):
        if isinstance(cond_node, ast.Compare) and len(cond_node.ops) == 1 and isinstance(cond_node.ops[0], ast.Lt) and _is_len_arr(cond_node.comparators[0]):
            insts.append({"op": "assign", "target": "__addr", "rhs": _addr_eval(cond_node.left)})
            code_lines.append(f"{len(code_lines)}: __addr = {ast.unparse(cond_node.left)}" + (f" + {n_extra}" if n_extra else ""))

    # Load any extra scalar arguments (e.g. `target` in `binary_search(arr, target)`) from RAM[0..n_extra-1]
    for k, sname in enumerate(extra_scalar_args):
        insts.append({"op": "assign", "target": "__addr", "rhs": lambda r, kv=k: IntExpr.const(kv, width)})
        code_lines.append(f"{len(code_lines)}: __addr = {k}  (load arg {sname})")
        insts.append({"op": "assign", "target": sname, "rhs": lambda r: ram_val})
        code_lines.append(f"{len(code_lines)}: {sname} = RAM[__addr]")

    halt_lbl = fresh_lbl("halt")
    arr_loop_stack: List[Tuple[str, str]] = []  # (continue_lbl, break_lbl)

    def emit_stmts(stmts: List[ast.stmt]):
        for st in stmts:
            if isinstance(st, ast.Assign):
                t = st.targets[0]
                if isinstance(t, ast.Tuple) and isinstance(st.value, ast.Tuple) and len(t.elts) == len(st.value.elts) == 2:
                    emit_stmts([
                        ast.Assign(targets=[ast.Name(id="__swap0", ctx=ast.Store())], value=st.value.elts[0]),
                        ast.Assign(targets=[ast.Name(id="__swap1", ctx=ast.Store())], value=st.value.elts[1]),
                        ast.Assign(targets=[t.elts[0]], value=ast.Name(id="__swap0", ctx=ast.Load())),
                        ast.Assign(targets=[t.elts[1]], value=ast.Name(id="__swap1", ctx=ast.Load())),
                    ])
                elif isinstance(t, ast.Name) and _is_len_arr(st.value):
                    # n = len(arr) -> auto-lower to `n = 0; while n < len(arr): n += 1`
                    emit_stmts([
                        ast.Assign(targets=[ast.Name(id=t.id, ctx=ast.Store())], value=ast.Constant(value=0)),
                        ast.While(
                            test=ast.Compare(
                                left=ast.Name(id=t.id, ctx=ast.Load()),
                                ops=[ast.Lt()],
                                comparators=[st.value],
                            ),
                            body=[
                                ast.AugAssign(
                                    target=ast.Name(id=t.id, ctx=ast.Store()),
                                    op=ast.Add(),
                                    value=ast.Constant(value=1),
                                )
                            ],
                            orelse=[],
                        ),
                    ])
                elif isinstance(t, ast.Name) and isinstance(st.value, ast.Subscript) and isinstance(st.value.value, ast.Name) and st.value.value.id == arr_name:
                    # x = arr[idx] -> 1) __addr = idx + n_extra; 2) x = ram_val
                    insts.append({"op": "assign", "target": "__addr", "rhs": _addr_eval(st.value.slice)})
                    code_lines.append(f"{len(code_lines)}: __addr = {ast.unparse(st.value.slice)}" + (f" + {n_extra}" if n_extra else ""))
                    insts.append({"op": "assign", "target": t.id, "rhs": lambda r: ram_val})
                    code_lines.append(f"{len(code_lines)}: {t.id} = RAM[__addr]")
                elif isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == arr_name:
                    # arr[idx] = val -> 1) __addr = idx + n_extra; 2) RAM[__addr] = val
                    insts.append({"op": "assign", "target": "__addr", "rhs": _addr_eval(t.slice)})
                    code_lines.append(f"{len(code_lines)}: __addr = {ast.unparse(t.slice)}" + (f" + {n_extra}" if n_extra else ""))
                    insts.append({"op": "mem_write", "rhs": make_int_eval(st.value)})
                    code_lines.append(f"{len(code_lines)}: RAM[__addr] = {ast.unparse(st.value)}")
                elif isinstance(t, ast.Name):
                    insts.append({"op": "assign", "target": t.id, "rhs": make_int_eval(st.value)})
                    code_lines.append(f"{len(code_lines)}: {t.id} = {ast.unparse(st.value)}")
                else:
                    raise NotImplementedError(f"Unsupported assign: {ast.dump(st)}")
            elif isinstance(st, ast.AugAssign):
                assert isinstance(st.target, ast.Name)
                rhs = ast.BinOp(left=ast.Name(id=st.target.id, ctx=ast.Load()), op=st.op, right=st.value)
                insts.append({"op": "assign", "target": st.target.id, "rhs": make_int_eval(rhs)})
                code_lines.append(f"{len(code_lines)}: {st.target.id} = {ast.unparse(rhs)}")
            elif isinstance(st, ast.If):
                _emit_len_preload_if_needed(st.test)
                lt, le, lend = fresh_lbl("then"), fresh_lbl("else"), fresh_lbl("endif")
                cf = make_bool_eval(st.test)
                if st.orelse:
                    insts.append({"op": "branch", "cond": cf, "t": lt, "f": le})
                    code_lines.append(f"{len(code_lines)}: if {ast.unparse(st.test)}")
                    labels[lt] = len(insts); emit_stmts(st.body)
                    insts.append({"op": "goto", "lbl": lend}); code_lines.append(f"{len(code_lines)}: goto {lend}")
                    labels[le] = len(insts); emit_stmts(st.orelse)
                    labels[lend] = len(insts)
                else:
                    insts.append({"op": "branch", "cond": cf, "t": lt, "f": lend})
                    code_lines.append(f"{len(code_lines)}: if {ast.unparse(st.test)}")
                    labels[lt] = len(insts); emit_stmts(st.body)
                    labels[lend] = len(insts)
            elif isinstance(st, ast.While):
                ll, lb, lx = fresh_lbl("while"), fresh_lbl("wbody"), fresh_lbl("wend")
                labels[ll] = len(insts)
                _emit_len_preload_if_needed(st.test)
                insts.append({"op": "branch", "cond": make_bool_eval(st.test), "t": lb, "f": lx})
                code_lines.append(f"{len(code_lines)}: while {ast.unparse(st.test)}")
                labels[lb] = len(insts)
                arr_loop_stack.append((ll, lx))
                emit_stmts(st.body)
                arr_loop_stack.pop()
                insts.append({"op": "goto", "lbl": ll}); code_lines.append(f"{len(code_lines)}: goto {ll}")
                labels[lx] = len(insts)
            elif isinstance(st, ast.For):
                assert isinstance(st.target, ast.Name) and isinstance(st.iter, ast.Call) and isinstance(st.iter.func, ast.Name) and st.iter.func.id == "range"
                var_nm = st.target.id
                r_args = st.iter.args
                start_node = ast.Constant(value=0) if len(r_args) == 1 else r_args[0]
                stop_node = r_args[0] if len(r_args) == 1 else r_args[1]
                step_val = _const_int(r_args[2]) if len(r_args) >= 3 else 1
                if step_val is None or step_val <= 0:
                    raise NotImplementedError("range() step must be a positive integer constant")
                insts.append({"op": "assign", "target": var_nm, "rhs": make_int_eval(start_node)})
                code_lines.append(f"{len(code_lines)}: {var_nm} = {ast.unparse(start_node)}")
                ll, lb, ls, lx = fresh_lbl("for"), fresh_lbl("fbody"), fresh_lbl("fstep"), fresh_lbl("fend")
                labels[ll] = len(insts)
                cond_ast = ast.Compare(left=ast.Name(id=var_nm, ctx=ast.Load()), ops=[ast.Lt()], comparators=[stop_node])
                _emit_len_preload_if_needed(cond_ast)
                insts.append({"op": "branch", "cond": make_bool_eval(cond_ast), "t": lb, "f": lx})
                code_lines.append(f"{len(code_lines)}: for {var_nm} < {ast.unparse(stop_node)}")
                labels[lb] = len(insts)
                arr_loop_stack.append((ls, lx))
                emit_stmts(st.body)
                arr_loop_stack.pop()
                labels[ls] = len(insts)
                insts.append({"op": "assign", "target": var_nm, "rhs": lambda r, v=var_nm, sv=step_val: r[v] + IntExpr.const(sv, width)})
                code_lines.append(f"{len(code_lines)}: {var_nm} = {var_nm} + {step_val}")
                insts.append({"op": "goto", "lbl": ll}); code_lines.append(f"{len(code_lines)}: goto {ll}")
                labels[lx] = len(insts)
            elif isinstance(st, ast.Break):
                if not arr_loop_stack:
                    raise SyntaxError("`break` outside loop")
                insts.append({"op": "goto", "lbl": arr_loop_stack[-1][1]})
                code_lines.append(f"{len(code_lines)}: break -> goto {arr_loop_stack[-1][1]}")
            elif isinstance(st, ast.Continue):
                if not arr_loop_stack:
                    raise SyntaxError("`continue` outside loop")
                insts.append({"op": "goto", "lbl": arr_loop_stack[-1][0]})
                code_lines.append(f"{len(code_lines)}: continue -> goto {arr_loop_stack[-1][0]}")
            elif isinstance(st, ast.Pass):
                continue
            elif isinstance(st, ast.Return):
                if not returns_array:
                    insts.append({"op": "assign", "target": "__ret", "rhs": make_int_eval(st.value)})
                    code_lines.append(f"{len(code_lines)}: return {ast.unparse(st.value)}")
                insts.append({"op": "goto", "lbl": halt_lbl}); code_lines.append(f"{len(code_lines)}: goto {halt_lbl}")
            elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
                continue
            else:
                raise NotImplementedError(f"Unsupported stmt: {ast.dump(st)}")

    emit_stmts(func_def.body)
    labels[halt_lbl] = len(insts)
    insts.append({"op": "halt"})
    code_lines.append(f"{len(code_lines)}: HALT")

    # Wire PC & register updates cleanly using DisjointOr!
    n_lines = len(insts)
    pcs = [prog.state(f"pc_{i}", init_chars=vocab if i == 0 else ()) for i in range(n_lines)]
    next_pc_triggers: List[List[Expr]] = [[] for _ in range(n_lines)]
    reg_writes: Dict[str, List[Tuple[Expr, IntExpr]]] = {r: [] for r in all_scalars}
    mem_writes: List[Tuple[Expr, IntExpr]] = []

    for i, ins in enumerate(insts):
        pc_i = pcs[i]
        op = ins["op"]
        if op == "assign":
            reg_writes[ins["target"]].append((pc_i, ins["rhs"](regs)))
            if i + 1 < n_lines:
                next_pc_triggers[i + 1].append(pc_i)
        elif op == "mem_write":
            # Only the token whose `my_pos == __addr` writes to its `mem` cell!
            mem_writes.append((pc_i & my_pos.eq(regs["__addr"]), ins["rhs"](regs)))
            if i + 1 < n_lines:
                next_pc_triggers[i + 1].append(pc_i)
        elif op == "branch":
            c = ins["cond"](regs)
            next_pc_triggers[labels[ins["t"]]].append(pc_i & c)
            next_pc_triggers[labels[ins["f"]]].append(pc_i & ~c)
        elif op == "goto":
            next_pc_triggers[labels[ins["lbl"]]].append(pc_i)
        elif op == "halt":
            next_pc_triggers[i].append(pc_i)

    for j in range(n_lines):
        prog.update(pcs[j], DisjointOr(*next_pc_triggers[j]) if next_pc_triggers[j] else Const(0))

    for rname, writes in reg_writes.items():
        if not writes:
            continue
        # Disjoint one-hot PC writes: keep old value unless one of `writes` fires!
        any_w = DisjointOr(*[c for c, _ in writes])
        new_bits = []
        for b in range(width):
            w_terms = [c & val_e.bits[b] for c, val_e in writes]
            new_bits.append(DisjointOr(~any_w & regs[rname].bits[b], *w_terms))
        prog.update_int(regs[rname], IntExpr(new_bits))

    if mem_writes:
        any_mw = DisjointOr(*[c for c, _ in mem_writes])
        new_mbits = []
        for b in range(width):
            w_terms = [c & val_e.bits[b] for c, val_e in mem_writes]
            new_mbits.append(DisjointOr(~any_mw & mem.bits[b], *w_terms))
        prog.update_int(mem, IntExpr(new_mbits))

    # Readout: `mem` if returns_array else `__ret`
    out_r = mem if returns_array else regs["__ret"]
    for v in range(n_vals):
        w = {}
        bias = 0.0
        for b in range(width):
            if (v >> b) & 1:
                w[out_r.bits[b]] = 2.0
                bias -= 1.0
            else:
                w[out_r.bits[b]] = -2.0
                bias += 1.0
        prog.readout(str(v), bias=bias, weights=w)

    compiled = compile_program(prog)
    runtime = LoopedTransformerRuntime(compiled, dtype=torch.float64)
    return CompiledPythonArrayFunction(
        fn_name=func_def.name,
        returns_array=returns_array,
        width=width,
        compiled=compiled,
        runtime=runtime,
        code_lines=code_lines,
        n_extra_scalars=n_extra,
        extra_scalar_names=tuple(extra_scalar_args),
        max_len=max_len,
        signed=signed,
    )
