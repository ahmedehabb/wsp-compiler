"""
Advanced Pure-Python Compilers:
  1. `compile_python_2d_array_function(fn)` — 2D random-access memory (`grid[r][c]` reads & writes)
  2. `compile_python_recursive_function(fn)` — True Self-Recursion with a real Hardware Call Stack
     (`CALL` pushes argument + return address onto `stack[sp]`, `RET` pops & resumes!) inside a
     1-Layer PyTorch Looped Transformer!
"""

from __future__ import annotations
import ast
import inspect
import textwrap
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple
import numpy as np
import torch

from .ir import Program, Expr, Const, DisjointOr
from .int_reg import IntExpr, IntMin, IntMax
from .compiler import compile_program, CompiledTransformer
from .runtime import LoopedTransformerRuntime
from .python_compiler import _const_pow2, _const_int, _mul_const_int
from ._validation import validate_integer, validate_positive_int, validate_width


# ---------------------------------------------------------------------------
# 1. Pure-Python 2D Array Function -> 1-Layer Looped Transformer
# ---------------------------------------------------------------------------

@dataclass
class CompiledPython2DFunction:
    fn_name: str
    returns_grid: bool
    width: int
    compiled: CompiledTransformer
    runtime: LoopedTransformerRuntime

    def __call__(self, grid: Sequence[Sequence[int]], max_loops: int = 500):
        try:
            raw = np.asarray(grid)
        except (TypeError, ValueError) as exc:
            raise ValueError("grid must be a rectangular 2D sequence of integers") from exc
        if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[1] == 0:
            raise ValueError("grid must be a non-empty 2D sequence")
        height, width = raw.shape
        if height > self.compiled.max_grid_size or width > self.compiled.max_grid_size:
            raise ValueError(
                f"grid shape {(height, width)} exceeds the compiled "
                f"{self.compiled.max_grid_size}x{self.compiled.max_grid_size} coordinate capacity"
            )
        values = [
            validate_integer(value, self.width, False, f"grid{index}")
            for index, value in np.ndenumerate(raw)
        ]
        arr = np.asarray(values, dtype=np.int64).reshape(raw.shape)
        H, W = arr.shape
        X = torch.tensor(arr, dtype=torch.long).unsqueeze(0)
        preds = self.runtime(X, num_loops=max_loops, early_stop_tol=1e-9).argmax(dim=-1)[0]
        if self.returns_grid:
            return preds.view(H, W).tolist()
        return int(preds[0].item())


def compile_python_2d_array_function(
    fn: Callable,
    width: int = 3,
    coord_bits: int = 2,
) -> CompiledPython2DFunction:
    """
    Compile a plain Python function operating on a 2D matrix `def fn(grid):` into a
    1-Layer Looped Transformer with 2D random-access memory (`grid[r][c]` reads & writes)!
    """
    width = validate_width(width)
    coord_bits = validate_positive_int(coord_bits, "coord_bits")
    if coord_bits > width:
        raise ValueError(
            f"coord_bits={coord_bits} exceeds width={width}; "
            "coordinate registers use the integer width"
        )
    src = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(src)
    func_def = tree.body[0]
    assert isinstance(func_def, ast.FunctionDef)
    grid_name = func_def.args.args[0].arg

    # Hoist inline `grid[r][c]` reads inside expressions (e.g. `total = total + grid[i][i]`)
    _tmp_ctr = [0]

    def _is_grid_sub2d_ast(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Subscript)
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id == grid_name
        )

    def _hoist2d_expr(node: ast.AST, pre: List[ast.stmt]) -> ast.AST:
        if _is_grid_sub2d_ast(node):
            tname = f"__tmp2d_{_tmp_ctr[0]}"
            _tmp_ctr[0] += 1
            pre.append(ast.Assign(targets=[ast.Name(id=tname, ctx=ast.Store())], value=node))
            return ast.Name(id=tname, ctx=ast.Load())
        for fn_field, val in ast.iter_fields(node):
            if isinstance(val, ast.AST):
                setattr(node, fn_field, _hoist2d_expr(val, pre))
            elif isinstance(val, list):
                setattr(node, fn_field, [_hoist2d_expr(x, pre) if isinstance(x, ast.AST) else x for x in val])
        return node

    def _hoist2d_block(stmts: List[ast.stmt]) -> List[ast.stmt]:
        out: List[ast.stmt] = []
        for st in stmts:
            pre: List[ast.stmt] = []
            if isinstance(st, ast.Assign):
                t = st.targets[0]
                if not (isinstance(t, ast.Name) and _is_grid_sub2d_ast(st.value)):
                    st.value = _hoist2d_expr(st.value, pre)
                out.extend(pre); out.append(st)
            elif isinstance(st, ast.AugAssign):
                st.value = _hoist2d_expr(st.value, pre)
                out.extend(pre); out.append(st)
            elif isinstance(st, ast.If):
                st.test = _hoist2d_expr(st.test, pre)
                st.body = _hoist2d_block(st.body)
                st.orelse = _hoist2d_block(st.orelse)
                out.extend(pre); out.append(st)
            elif isinstance(st, ast.While):
                st.body = _hoist2d_block(st.body)
                out.append(st)
            elif isinstance(st, ast.For):
                st.body = _hoist2d_block(st.body)
                out.append(st)
            else:
                out.append(st)
        return out

    func_def.body = _hoist2d_block(func_def.body)

    scalar_vars: List[str] = []
    returns_grid = False
    for node in ast.walk(func_def):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id != grid_name and node.targets[0].id not in scalar_vars:
                scalar_vars.append(node.targets[0].id)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            if node.target.id != grid_name and node.target.id not in scalar_vars:
                scalar_vars.append(node.target.id)
        elif isinstance(node, ast.Return) and isinstance(node.value, ast.Name) and node.value.id == grid_name:
            returns_grid = True

    all_scalars = scalar_vars + ["__ar", "__ac", "__ret"]
    n_vals = 1 << width
    vocab = [str(v) for v in range(n_vals)]
    G = 1 << coord_bits
    prog = Program(name=f"py_2d_{func_def.name}", vocab=vocab, geometry="2d", max_grid_size=G)

    r_bits, c_bits = prog.enable_pos_bits_2d(width=coord_bits)
    my_r, my_c = IntExpr(r_bits), IntExpr(c_bits)

    mem = prog.int_state("mem", width=width, init_fn=int)
    regs: Dict[str, IntExpr] = {r: prog.int_state(r, width=width) for r in all_scalars}

    # 2D content-addressed RAM read: matches (__ar[0..cb-1], __ac[0..cb-1]) == (__r_b, __c_b)!
    q_rc = list(regs["__ar"].bits[:coord_bits]) + list(regs["__ac"].bits[:coord_bits])
    k_rc = list(r_bits) + list(c_bits)
    mem_rd = prog.read_match("ram2d", query_bits=q_rc, key_bits=k_rc, fields=list(mem.bits))
    ram_val = IntExpr([mem_rd[f"mem_b{b}"] for b in range(width)])

    insts: List[dict] = []
    labels: Dict[str, int] = {}
    lbl_ctr = [0]

    def fresh_lbl(p: str) -> str:
        lbl_ctr[0] += 1
        return f"{p}_{lbl_ctr[0]}"

    def _is_grid_sub2d(node: ast.AST):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Subscript):
            if isinstance(node.value.value, ast.Name) and node.value.value.id == grid_name:
                return (node.value.slice, node.slice)
        return None

    def make_int_eval(node: ast.AST):
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            v = int(node.value)
            return lambda r, val=v: IntExpr.const(val, width)
        if isinstance(node, ast.Name):
            nm = node.id
            return lambda r, n=nm: r[n]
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
            if isinstance(node.op, ast.FloorDiv):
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
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("min", "max") and len(node.args) == 2:
            af, bf = make_int_eval(node.args[0]), make_int_eval(node.args[1])
            return (lambda r, a=af, b=bf: IntMin(a(r), b(r))) if node.func.id == "min" else (lambda r, a=af, b=bf: IntMax(a(r), b(r)))
        raise NotImplementedError(f"Unsupported 2D int expr: {ast.dump(node)}")

    def make_bool_eval(node: ast.AST):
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
            lf, rf = make_int_eval(node.left), make_int_eval(node.comparators[0])
            op = node.ops[0]
            if isinstance(op, ast.Eq):    return lambda r, a=lf, b=rf: a(r).eq(b(r))
            if isinstance(op, ast.NotEq): return lambda r, a=lf, b=rf: a(r).ne(b(r))
            if isinstance(op, ast.Lt):    return lambda r, a=lf, b=rf: a(r) < b(r)
            if isinstance(op, ast.LtE):   return lambda r, a=lf, b=rf: a(r) <= b(r)
            if isinstance(op, ast.Gt):    return lambda r, a=lf, b=rf: a(r) > b(r)
            if isinstance(op, ast.GtE):   return lambda r, a=lf, b=rf: a(r) >= b(r)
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
        raise NotImplementedError(f"Unsupported 2D bool expr: {ast.dump(node)}")

    halt_lbl = fresh_lbl("halt")

    def emit_stmts(stmts: List[ast.stmt]):
        for st in stmts:
            if isinstance(st, ast.Assign):
                t = st.targets[0]
                rhs_2d = _is_grid_sub2d(st.value)
                lhs_2d = _is_grid_sub2d(t)
                if isinstance(t, ast.Name) and rhs_2d is not None:
                    insts.append({"op": "assign", "target": "__ar", "rhs": make_int_eval(rhs_2d[0])})
                    insts.append({"op": "assign", "target": "__ac", "rhs": make_int_eval(rhs_2d[1])})
                    insts.append({"op": "assign", "target": t.id, "rhs": lambda r: ram_val})
                elif lhs_2d is not None:
                    insts.append({"op": "assign", "target": "__ar", "rhs": make_int_eval(lhs_2d[0])})
                    insts.append({"op": "assign", "target": "__ac", "rhs": make_int_eval(lhs_2d[1])})
                    insts.append({"op": "mem_write", "rhs": make_int_eval(st.value)})
                elif isinstance(t, ast.Name):
                    insts.append({"op": "assign", "target": t.id, "rhs": make_int_eval(st.value)})
                else:
                    raise NotImplementedError(ast.dump(st))
            elif isinstance(st, ast.AugAssign):
                rhs = ast.BinOp(left=ast.Name(id=st.target.id, ctx=ast.Load()), op=st.op, right=st.value)
                insts.append({"op": "assign", "target": st.target.id, "rhs": make_int_eval(rhs)})
            elif isinstance(st, ast.While):
                ll, lb, lx = fresh_lbl("w"), fresh_lbl("wb"), fresh_lbl("wx")
                labels[ll] = len(insts)
                insts.append({"op": "branch", "cond": make_bool_eval(st.test), "t": lb, "f": lx})
                labels[lb] = len(insts); emit_stmts(st.body)
                insts.append({"op": "goto", "lbl": ll})
                labels[lx] = len(insts)
            elif isinstance(st, ast.If):
                lt, le, lend = fresh_lbl("t"), fresh_lbl("e"), fresh_lbl("end")
                if st.orelse:
                    insts.append({"op": "branch", "cond": make_bool_eval(st.test), "t": lt, "f": le})
                    labels[lt] = len(insts); emit_stmts(st.body); insts.append({"op": "goto", "lbl": lend})
                    labels[le] = len(insts); emit_stmts(st.orelse); labels[lend] = len(insts)
                else:
                    insts.append({"op": "branch", "cond": make_bool_eval(st.test), "t": lt, "f": lend})
                    labels[lt] = len(insts); emit_stmts(st.body); labels[lend] = len(insts)
            elif isinstance(st, ast.Return):
                if not returns_grid:
                    insts.append({"op": "assign", "target": "__ret", "rhs": make_int_eval(st.value)})
                insts.append({"op": "goto", "lbl": halt_lbl})

    emit_stmts(func_def.body)
    labels[halt_lbl] = len(insts)
    insts.append({"op": "halt"})

    n_lines = len(insts)
    pcs = [prog.state(f"pc_{i}", init_chars=vocab if i == 0 else ()) for i in range(n_lines)]
    next_pc: List[List[Expr]] = [[] for _ in range(n_lines)]
    reg_writes: Dict[str, List[Tuple[Expr, IntExpr]]] = {r: [] for r in all_scalars}
    mem_writes: List[Tuple[Expr, IntExpr]] = []

    match_cell = my_r.eq(IntExpr(regs["__ar"].bits[:coord_bits])) & my_c.eq(IntExpr(regs["__ac"].bits[:coord_bits]))

    for i, ins in enumerate(insts):
        pc_i = pcs[i]
        op = ins["op"]
        if op == "assign":
            reg_writes[ins["target"]].append((pc_i, ins["rhs"](regs)))
            if i + 1 < n_lines: next_pc[i + 1].append(pc_i)
        elif op == "mem_write":
            mem_writes.append((pc_i & match_cell, ins["rhs"](regs)))
            if i + 1 < n_lines: next_pc[i + 1].append(pc_i)
        elif op == "branch":
            c = ins["cond"](regs)
            next_pc[labels[ins["t"]]].append(pc_i & c)
            next_pc[labels[ins["f"]]].append(pc_i & ~c)
        elif op == "goto":
            next_pc[labels[ins["lbl"]]].append(pc_i)
        elif op == "halt":
            next_pc[i].append(pc_i)

    for j in range(n_lines):
        prog.update(pcs[j], DisjointOr(*next_pc[j]) if next_pc[j] else Const(0))

    for rname, writes in reg_writes.items():
        if not writes: continue
        any_w = DisjointOr(*[c for c, _ in writes])
        prog.update_int(regs[rname], IntExpr([
            DisjointOr(~any_w & regs[rname].bits[b], *[c & ve.bits[b] for c, ve in writes])
            for b in range(width)
        ]))

    if mem_writes:
        any_mw = DisjointOr(*[c for c, _ in mem_writes])
        prog.update_int(mem, IntExpr([
            DisjointOr(~any_mw & mem.bits[b], *[c & ve.bits[b] for c, ve in mem_writes])
            for b in range(width)
        ]))

    out_r = mem if returns_grid else regs["__ret"]
    for v in range(n_vals):
        w, bias = {}, 0.0
        for b in range(width):
            if (v >> b) & 1: w[out_r.bits[b]] = 2.0; bias -= 1.0
            else:            w[out_r.bits[b]] = -2.0; bias += 1.0
        prog.readout(str(v), bias=bias, weights=w)

    compiled = compile_program(prog)
    return CompiledPython2DFunction(
        func_def.name,
        returns_grid,
        width,
        compiled,
        LoopedTransformerRuntime(compiled, dtype=torch.float64),
    )


# ---------------------------------------------------------------------------
# 2. True Self-Recursive Python Function -> 1-Layer Looped Transformer (Hardware Call Stack!)
# ---------------------------------------------------------------------------

@dataclass
class CompiledRecursiveFunction:
    fn_name: str
    width: int
    compiled: CompiledTransformer
    runtime: LoopedTransformerRuntime
    memo_size: int = 0

    def __call__(self, arg: int, max_loops: int = 120) -> int:
        arg = validate_integer(arg, self.width, False, "arg")
        if self.memo_size > 0:
            X = torch.tensor([[int(arg)] * self.memo_size], dtype=torch.long)
        else:
            X = torch.tensor([[int(arg)]], dtype=torch.long)
        return int(self.runtime(X, num_loops=max_loops, early_stop_tol=1e-9).argmax(dim=-1)[0, 0].item())


def compile_python_recursive_function(
    fn: Callable,
    width: int = 4,
    max_depth: int = 6,
    memoize: bool = False,
    memo_size: int = 8,
) -> CompiledRecursiveFunction:
    """
    Compile ANY self-recursive 1-argument Python function — INCLUDING FULL TREE RECURSION
    with 2+ recursive calls per frame (e.g., `fib(n) = fib(n-1) + fib(n-2)`) — using a REAL
    Hardware Call Stack (`stk_<var>_<d>`, return-site `stk_site_<d>_<k>`, one-hot `sp_0..sp_D`)
    into a 1-Layer Looped Transformer!

    When `memoize=True`, automatically adds a content-addressed **Hardware Memoization Cache**
    (`read_match(arg == pos)` reading `(memo_done, memo_val)` across `memo_size` tokens),
    turning exponential O(2^n) tree recursion into linear O(n) Top-Down Dynamic Programming!
    """
    width = validate_width(width)
    max_depth = validate_positive_int(max_depth, "max_depth")
    if memoize:
        memo_size = validate_positive_int(memo_size, "memo_size")
        if memo_size > (1 << width):
            raise ValueError(
                f"memo_size={memo_size} exceeds the {width}-bit memo-address capacity "
                f"({1 << width} entries)"
            )
    src = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(src)
    func_def = tree.body[0]
    assert isinstance(func_def, ast.FunctionDef)
    fn_name = func_def.name
    arg_name = func_def.args.args[0].arg

    # Discover local variables
    local_vars: List[str] = []
    for node in ast.walk(func_def):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id != arg_name and node.targets[0].id not in local_vars:
                local_vars.append(node.targets[0].id)

    n_vals = 1 << width
    vocab = [str(v) for v in range(n_vals)]
    prog = Program(
        name=f"py_rec{'_dp' if memoize else ''}_{fn_name}",
        vocab=vocab,
        geometry="1d",
        max_grid_size=max(8, memo_size if memoize else 8),
    )

    # Active frame registers + return value register `__ret`
    regs: Dict[str, IntExpr] = {
        arg_name: prog.int_state(arg_name, width=width, init_fn=int),
        "__ret": prog.int_state("__ret", width=width),
    }
    for lv in local_vars:
        regs[lv] = prog.int_state(lv, width=width)

    # Optional Hardware Memoization Cache (Top-Down DP via `read_match(arg == pos)`!)
    memo_done = None
    memo_val = None
    memo_rd_done = None
    memo_rd_val = None
    my_pos = None
    if memoize:
        pos_bits = prog.enable_pos_bits(width=width)
        my_pos = IntExpr(pos_bits)
        memo_done = prog.state("memo_done")
        memo_val = prog.int_state("memo_val", width=width)
        memo_rd = prog.read_match(
            "memo",
            query_bits=regs[arg_name].bits,
            key_bits=pos_bits,
            fields=[memo_done, *memo_val.bits],
        )
        memo_rd_done = memo_rd.memo_done
        memo_rd_val = IntExpr([memo_rd[f"memo_val_b{b}"] for b in range(width)])

    # Lower body statements into instructions including multiple `call` sites and `ret`!
    insts: List[dict] = []
    if memoize:
        insts.append({"op": "memo_check"})
    labels: Dict[str, int] = {}
    lbl_ctr = [0]

    def fresh_lbl(p: str) -> str:
        lbl_ctr[0] += 1
        return f"{p}_{lbl_ctr[0]}"

    def make_int_eval(node: ast.AST):
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            v = int(node.value)
            return lambda r, val=v: IntExpr.const(val, width)
        if isinstance(node, ast.Name):
            nm = node.id
            return lambda r, n=nm: r[n]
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
            if isinstance(node.op, ast.FloorDiv):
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
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("min", "max") and len(node.args) == 2:
            af, bf = make_int_eval(node.args[0]), make_int_eval(node.args[1])
            return (lambda r, a=af, b=bf: IntMin(a(r), b(r))) if node.func.id == "min" else (lambda r, a=af, b=bf: IntMax(a(r), b(r)))
        raise NotImplementedError(ast.dump(node))

    def make_bool_eval(node: ast.AST):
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
            lf, rf = make_int_eval(node.left), make_int_eval(node.comparators[0])
            op = node.ops[0]
            if isinstance(op, ast.Eq):    return lambda r, a=lf, b=rf: a(r).eq(b(r))
            if isinstance(op, ast.NotEq): return lambda r, a=lf, b=rf: a(r).ne(b(r))
            if isinstance(op, ast.Lt):    return lambda r, a=lf, b=rf: a(r) < b(r)
            if isinstance(op, ast.LtE):   return lambda r, a=lf, b=rf: a(r) <= b(r)
            if isinstance(op, ast.Gt):    return lambda r, a=lf, b=rf: a(r) > b(r)
            if isinstance(op, ast.GtE):   return lambda r, a=lf, b=rf: a(r) >= b(r)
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
        raise NotImplementedError(ast.dump(node))

    call_sites: List[dict] = []

    def emit_stmts(stmts: List[ast.stmt]):
        for st in stmts:
            if isinstance(st, ast.Assign):
                t = st.targets[0].id
                if isinstance(st.value, ast.Call) and isinstance(st.value.func, ast.Name) and st.value.func.id == fn_name:
                    site_id = len(call_sites)
                    pc_idx = len(insts)
                    insts.append({"op": "call", "site_id": site_id, "arg_eval": make_int_eval(st.value.args[0]), "dest": t})
                    call_sites.append({"site_id": site_id, "pc": pc_idx, "resume": len(insts), "dest": t})
                else:
                    insts.append({"op": "assign", "target": t, "rhs": make_int_eval(st.value)})
            elif isinstance(st, ast.If):
                lt, le, lend = fresh_lbl("t"), fresh_lbl("e"), fresh_lbl("end")
                insts.append({"op": "branch", "cond": make_bool_eval(st.test), "t": lt, "f": le if st.orelse else lend})
                labels[lt] = len(insts); emit_stmts(st.body)
                if st.orelse:
                    insts.append({"op": "goto", "lbl": lend})
                    labels[le] = len(insts); emit_stmts(st.orelse)
                labels[lend] = len(insts)
            elif isinstance(st, ast.Return):
                insts.append({"op": "ret", "rhs": make_int_eval(st.value)})

    emit_stmts(func_def.body)
    halt_idx = len(insts)
    insts.append({"op": "halt"})

    n_sites = len(call_sites)
    # Determine which variables must be saved on the hardware call stack:
    # Always save `arg_name`; also save any local written BEFORE the last call site!
    last_call_pc = max((cs["pc"] for cs in call_sites), default=-1)
    saved_vars: List[str] = [arg_name]
    for i, ins in enumerate(insts):
        if i < last_call_pc:
            v = ins.get("dest") if ins["op"] == "call" else (ins.get("target") if ins["op"] == "assign" else None)
            if v and v not in saved_vars:
                saved_vars.append(v)

    # Hardware Call Stack: saved registers per frame + return-site indicator (if n_sites > 1) + one-hot `sp_0..sp_D`
    stack_vars: Dict[str, List[IntExpr]] = {}
    for v in saved_vars:
        prefix = "stk" if v == arg_name else f"stk_{v}"
        stack_vars[v] = [prog.int_state(f"{prefix}_{d}", width=width) for d in range(max_depth)]
    sp = [prog.state(f"sp_{d}", init_chars=vocab if d == 0 else ()) for d in range(max_depth + 1)]
    stack_site: List[List[BitRef]] = []
    if n_sites > 1:
        for d in range(max_depth):
            stack_site.append([prog.state(f"stk_site_{d}_{k}") for k in range(n_sites)])

    n_lines = len(insts)
    pcs = [prog.state(f"pc_{i}", init_chars=vocab if i == 0 else ()) for i in range(n_lines)]
    next_pc: List[List[Expr]] = [[] for _ in range(n_lines)]
    reg_writes: Dict[str, List[Tuple[Expr, IntExpr]]] = {r: [] for r in regs}
    call_pcs: List[Expr] = []
    call_pc_by_site: Dict[int, Expr] = {}
    ret_events: List[Expr] = []
    memo_writes: List[Tuple[Expr, IntExpr]] = []

    def _emit_ret_logic(trig: Expr, val_e: IntExpr):
        ret_events.append(trig)
        reg_writes["__ret"].append((trig, val_e))
        if n_sites == 1:
            cs = call_sites[0]
            for d in range(1, max_depth + 1):
                cond_d = trig & sp[d]
                reg_writes[cs["dest"]].append((cond_d, val_e))
                for v in saved_vars:
                    if v != cs["dest"]:
                        reg_writes[v].append((cond_d, stack_vars[v][d - 1]))
            next_pc[cs["resume"]].append(trig & ~sp[0])
        elif n_sites > 1:
            for d in range(1, max_depth + 1):
                for cs in call_sites:
                    k = cs["site_id"]
                    cond_dk = trig & sp[d] & stack_site[d - 1][k]
                    reg_writes[cs["dest"]].append((cond_dk, val_e))
                    for v in saved_vars:
                        if v != cs["dest"]:
                            reg_writes[v].append((cond_dk, stack_vars[v][d - 1]))
                    next_pc[cs["resume"]].append(cond_dk)
        next_pc[halt_idx].append(trig & sp[0])

    for i, ins in enumerate(insts):
        pc_i = pcs[i]
        op = ins["op"]
        if op == "memo_check":
            # Cache HIT -> immediately return memo_rd_val! Cache MISS -> proceed to PC=1
            _emit_ret_logic(pc_i & memo_rd_done, memo_rd_val)
            next_pc[i + 1].append(pc_i & ~memo_rd_done)
        elif op == "assign":
            reg_writes[ins["target"]].append((pc_i, ins["rhs"](regs)))
            if i + 1 < n_lines: next_pc[i + 1].append(pc_i)
        elif op == "branch":
            c = ins["cond"](regs)
            next_pc[labels[ins["t"]]].append(pc_i & c)
            next_pc[labels[ins["f"]]].append(pc_i & ~c)
        elif op == "goto":
            next_pc[labels[ins["lbl"]]].append(pc_i)
        elif op == "call":
            call_pcs.append(pc_i)
            call_pc_by_site[ins["site_id"]] = pc_i
            reg_writes[arg_name].append((pc_i, ins["arg_eval"](regs)))
            next_pc[0].append(pc_i)
        elif op == "ret":
            val_e = ins["rhs"](regs)
            _emit_ret_logic(pc_i, val_e)
            if memoize:
                memo_writes.append((pc_i & my_pos.eq(regs[arg_name]), val_e))
        elif op == "halt":
            next_pc[i].append(pc_i)

    is_call = DisjointOr(*call_pcs) if call_pcs else Const(0)
    is_ret = DisjointOr(*ret_events) if ret_events else Const(0)

    # Update stack pointer `sp_0 .. sp_D`: push (+1) on call, pop (-1) on ret (when sp > 0)
    for d in range(max_depth + 1):
        trigs = []
        if d > 0:
            trigs.append(is_call & sp[d - 1])
        if d < max_depth:
            trigs.append(is_ret & sp[d + 1])
        hold_cond = (~is_call & ~is_ret) if d > 0 else (~is_call)
        trigs.append(hold_cond & sp[d])
        prog.update(sp[d], DisjointOr(*trigs))

    # Update stack frames: latch all `saved_vars` and return-site `stack_site[d][k]` on `is_call & sp[d]`!
    for d in range(max_depth):
        push_here = is_call & sp[d]
        for v in saved_vars:
            prog.update_int(stack_vars[v][d], IntExpr([
                DisjointOr(~push_here & stack_vars[v][d].bits[b], push_here & regs[v].bits[b])
                for b in range(width)
            ]))
        if n_sites > 1:
            for k in range(n_sites):
                push_k = call_pc_by_site[k] & sp[d]
                prog.update(stack_site[d][k], DisjointOr(~push_here & stack_site[d][k], push_k))

    # Update memoization cache on token where `my_pos == arg_name` on RET!
    if memoize and memo_writes:
        any_mw = DisjointOr(*[c for c, _ in memo_writes])
        prog.update(memo_done, memo_done | any_mw)
        prog.update_int(memo_val, IntExpr([
            DisjointOr(~any_mw & memo_val.bits[b], *[c & ve.bits[b] for c, ve in memo_writes])
            for b in range(width)
        ]))

    for j in range(n_lines):
        prog.update(pcs[j], DisjointOr(*next_pc[j]) if next_pc[j] else Const(0))

    for rname, writes in reg_writes.items():
        if not writes: continue
        any_w = DisjointOr(*[c for c, _ in writes])
        prog.update_int(regs[rname], IntExpr([
            DisjointOr(~any_w & regs[rname].bits[b], *[c & ve.bits[b] for c, ve in writes])
            for b in range(width)
        ]))

    out_r = regs["__ret"]
    for v in range(n_vals):
        w, bias = {}, 0.0
        for b in range(width):
            if (v >> b) & 1: w[out_r.bits[b]] = 2.0; bias -= 1.0
            else:            w[out_r.bits[b]] = -2.0; bias += 1.0
        prog.readout(str(v), bias=bias, weights=w)

    compiled = compile_program(prog)
    return CompiledRecursiveFunction(
        fn_name, width, compiled, LoopedTransformerRuntime(compiled, dtype=torch.float64),
        memo_size=memo_size if memoize else 0,
    )
