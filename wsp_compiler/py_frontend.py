"""
Plain-Python AST Frontend (`compile_python_step`) for `wsp_compiler`.

Lets users (or small LLMs!) write completely normal Python `if / elif / else / and / or / not`
inside a regular Python function, and automatically lowers the Python AST into our declarative
IR (`Mux`, `&`, `|`, `~`, `prog.update(...)`)!

Example:
    @apply_python_step(prog, env)
    def step():
        if not wall and not vis:
            if D.vis or L.vis or R.vis or U.vis:
                vis = 1
"""

from __future__ import annotations
import ast
import inspect
import textwrap
from typing import Dict, Any

from .ir import Program, Expr, BitRef, Const, Mux, _as_expr


def apply_python_step(prog: Program, env: Dict[str, Any]):
    """
    Decorator that parses a plain-Python function body (`if / elif / else`, `and`, `or`, `not`,
    `^`, assignments to state register names) via Python's `ast` module and emits exact
    `prog.update(...)` rules!
    """
    def decorator(fn):
        src = textwrap.dedent(inspect.getsource(fn))
        tree = ast.parse(src)
        func_def = tree.body[0]
        assert isinstance(func_def, ast.FunctionDef)

        # Current symbolic value of each mutable state register
        state_vals: Dict[str, Expr] = {name: BitRef(name) for name in prog.state_order}
        locals_env: Dict[str, Any] = dict(env)
        locals_env.update(state_vals)

        def eval_expr(node: ast.AST, cur_env: Dict[str, Any]) -> Any:
            if isinstance(node, ast.Constant):
                if isinstance(node.value, (bool, int)):
                    return Const(1 if node.value else 0)
                return node.value
            if isinstance(node, ast.Name):
                if node.id not in cur_env:
                    raise NameError(f"Unknown variable '{node.id}' in @apply_python_step")
                return cur_env[node.id]
            if isinstance(node, ast.Attribute):
                obj = eval_expr(node.value, cur_env)
                return getattr(obj, node.attr)
            if isinstance(node, ast.Subscript):
                obj = eval_expr(node.value, cur_env)
                idx = eval_expr(node.slice, cur_env)
                return obj[idx]
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Not, ast.Invert)):
                return ~_as_expr(eval_expr(node.operand, cur_env))
            if isinstance(node, ast.BoolOp):
                vals = [_as_expr(eval_expr(v, cur_env)) for v in node.values]
                acc = vals[0]
                for v in vals[1:]:
                    acc = (acc & v) if isinstance(node.op, ast.And) else (acc | v)
                return acc
            if isinstance(node, ast.BinOp):
                l = _as_expr(eval_expr(node.left, cur_env))
                r = _as_expr(eval_expr(node.right, cur_env))
                if isinstance(node.op, ast.BitAnd):
                    return l & r
                if isinstance(node.op, ast.BitOr):
                    return l | r
                if isinstance(node.op, ast.BitXor):
                    return l ^ r
            if isinstance(node, ast.IfExp):
                c = _as_expr(eval_expr(node.test, cur_env))
                t = _as_expr(eval_expr(node.body, cur_env))
                f = _as_expr(eval_expr(node.orelse, cur_env))
                return Mux(c, t, f)
            raise NotImplementedError(f"Unsupported AST expression: {ast.dump(node)}")

        def exec_block(stmts, path_cond: Expr, cur_env: Dict[str, Any]):
            for st in stmts:
                if isinstance(st, ast.Assign):
                    if len(st.targets) != 1 or not isinstance(st.targets[0], ast.Name):
                        raise NotImplementedError("Only simple variable assignments supported")
                    target = st.targets[0].id
                    val = _as_expr(eval_expr(st.value, cur_env))
                    if target in state_vals:
                        old_v = state_vals[target]
                        new_v = val if isinstance(path_cond, Const) and path_cond.value == 1 else Mux(path_cond, val, old_v)
                        state_vals[target] = new_v
                        cur_env[target] = new_v
                    else:
                        # Local temporary variable
                        cur_env[target] = val
                elif isinstance(st, ast.If):
                    cond = _as_expr(eval_expr(st.test, cur_env))
                    then_cond = cond if (isinstance(path_cond, Const) and path_cond.value == 1) else (path_cond & cond)
                    else_cond = (~cond) if (isinstance(path_cond, Const) and path_cond.value == 1) else (path_cond & ~cond)
                    exec_block(st.body, then_cond, dict(cur_env))
                    if st.orelse:
                        exec_block(st.orelse, else_cond, dict(cur_env))
                    # Sync updated state_vals back into cur_env
                    cur_env.update(state_vals)
                elif isinstance(st, ast.Pass):
                    continue
                elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
                    continue  # docstring
                else:
                    raise NotImplementedError(f"Unsupported AST statement: {ast.dump(st)}")

        exec_block(func_def.body, Const(1), locals_env)

        # Emit prog.update(...) for every state register that was modified!
        for name in prog.state_order:
            if state_vals[name] != BitRef(name):
                prog.update(name, state_vals[name])
        return fn

    return decorator
