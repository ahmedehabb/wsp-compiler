"""
wsp_compiler: A Unified, Deterministic Code-to-Weights Compiler Framework.

Deterministic, zero-SGD compilation of plain runnable Python functions, parallel discrete IR
(`Program`), continuous analog optimizers (`AnalogProgram`), and piecewise-linear policies
(`MLPCompiler`) into exact, formally verified standard PyTorch/NumPy MLPs, Looped Transformers,
and PEFT LoRA adapters.

Core framework verbs:
  - `wsp.compile(target, **kwargs)`         — Universal compiler (Python `def`, `Program`, `AnalogProgram`, `MLPCompiler`)
  - `wsp.splice(base, patch, ...)`          — Zero-interference parallel splicing into trained MLPs / weight dicts
  - `wsp.compile_lora(model, tok, rules)`   — ZeroGrad-LoRA: compile deterministic rules into SwiGLU PEFT LoRAs (0 SGD)
  - `wsp.prune(net_or_weights, ...)`        — Sound IBP dead-neuron certification & pruning (zero interference)
  - `wsp.fingerprint(weights, ...)`         — Zero-forward-pass structural weight-space fingerprinting
  - `wsp.identify(weights, library)`        — Zero-forward-pass task/game identification from raw weights
  - `wsp.verify(compiled, ...)`             — Formal fixed-point & snap-margin verification
  - `wsp.decompile(compiled)`               — Symbolic decompilation of compiled FFN rules (weights -> rules)
"""

from .ir import (
    Program,
    Expr,
    BitRef,
    Const,
    Threshold,
    AnyOf,
    AllOf,
    Mux,
)
from .int_reg import IntExpr, IntMux, IntMin, IntMax
from .compiler import compile_program, CompiledTransformer, CompiledLayer
from .runtime import LoopedTransformerRuntime, VerificationReport
from .decompiler import decompile_weights
from .mlp_backend import (
    FeedforwardPolicy,
    MLPCompiler,
    Cond,
    PatchRule,
    splice_patch,
    patch_mlp_add_rule,
    patch_linear_suppress_direction,
)
from .py_frontend import apply_python_step
from .imperative import ImperativeProgram
from .python_compiler import (
    compile_python_function,
    CompiledPythonFunction,
    compile_python_array_function,
    CompiledPythonArrayFunction,
)
from .python_advanced import (
    compile_python_2d_array_function,
    CompiledPython2DFunction,
    compile_python_recursive_function,
    CompiledRecursiveFunction,
)
from .regex_compiler import compile_regex
from .analog_compiler import (
    AnalogProgram,
    FloatExpr,
    FloatRef,
    FloatVec,
    compile_analog_program,
    run_analog_compiled,
    square,
    relu,
    clamp01,
    gate,
)
from .python_mlp import compile_python_mlp, splice
from .static_analysis import prune, fingerprint, identify
from .lora_compiler import compile_lora, apply_lora, CompiledLoRA
from .module import ProgramModule, GridProgram


class WSPCompileError(ValueError):
    """Actionable error raised when a Python function uses syntax outside the compiled subset."""


def _inspect_python_mlp_hints(fdef):
    """Detect whether a Python `def` is a piecewise-linear MLP policy and auto-infer (d_in, d_out)."""
    import ast
    returns_dict = False
    has_float = False
    max_in_idx = -1
    max_out_key = -1
    arg_name = fdef.args.args[0].arg if len(fdef.args.args) == 1 else None

    for node in ast.walk(fdef):
        if isinstance(node, ast.Return) and isinstance(node.value, ast.Dict):
            returns_dict = True
            for k in node.value.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, int):
                    max_out_key = max(max_out_key, k.value)
        elif isinstance(node, ast.Constant) and isinstance(node.value, float):
            has_float = True
        elif (
            arg_name is not None
            and isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == arg_name
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, int)
        ):
            max_in_idx = max(max_in_idx, node.slice.value)

    is_mlp = returns_dict or (arg_name is not None and has_float and max_in_idx >= 0)
    inferred_d_in = (max_in_idx + 1) if max_in_idx >= 0 else None
    inferred_d_out = (max_out_key + 1) if max_out_key >= 0 else None
    return is_mlp, inferred_d_in, inferred_d_out


def compile(target, **kwargs):
    """
    Universal one-call entry point: `wsp.compile(target, **kwargs)`!
    Automatically detects and dispatches:
      - `Program`       -> `compile_program(target)`
      - `AnalogProgram` -> `compile_analog_program(target)`
      - `MLPCompiler`   -> `target.compile(**kwargs)`
      - Python `def`:
          * returns `{action: score}` or uses floats (or passes `d_in`/`d_out`)
            -> `compile_python_mlp` (auto-infers `d_in` & `d_out` if omitted!)
          * calls itself (recursion)     -> `compile_python_recursive_function`
          * uses `grid[r][c]` (2D)       -> `compile_python_2d_array_function`
          * uses `arr[i]` (1D), or gets array-specific `max_len`
            options for an array-returning function -> `compile_python_array_function`
          * scalar ints                  -> `compile_python_function`
    """
    if isinstance(target, ProgramModule):
        return compile_program(target.to_program(), **kwargs)
    if isinstance(target, type) and issubclass(target, ProgramModule):
        return compile_program(target().to_program(), **kwargs)
    if isinstance(target, Program):
        return compile_program(target, **kwargs)
    if isinstance(target, ImperativeProgram):
        if "vocab" not in kwargs or "init_fns" not in kwargs:
            raise WSPCompileError(
                "Compiling an ImperativeProgram requires `vocab=...` and `init_fns=...` keyword arguments."
            )
        vocab = kwargs.pop("vocab")
        init_fns = kwargs.pop("init_fns")
        return compile_program(target.to_looped_program(vocab=vocab, init_fns=init_fns), **kwargs)
    if isinstance(target, AnalogProgram):
        return compile_analog_program(target, **kwargs)
    if isinstance(target, MLPCompiler):
        return target.compile(**kwargs)
    if callable(target):
        import ast, inspect, textwrap
        try:
            src = textwrap.dedent(inspect.getsource(target))
            tree = ast.parse(src)
            fdef = tree.body[0]
        except Exception as exc:
            raise WSPCompileError(
                f"Could not read Python source for {target!r}. Pass a named `def` function "
                "defined in a `.py` file or Jupyter cell (not a lambda, built-in, or `python -c` stdin)."
            ) from exc
        if not isinstance(fdef, ast.FunctionDef):
            raise WSPCompileError("wsp.compile() requires a standard Python `def` function.")

        is_mlp, inf_in, inf_out = _inspect_python_mlp_hints(fdef)
        if ("d_in" in kwargs and "d_out" in kwargs) or is_mlp:
            d_in = kwargs.pop("d_in", inf_in)
            d_out = kwargs.pop("d_out", inf_out)
            if d_in is None or d_out is None:
                raise WSPCompileError(
                    "Could not auto-infer `d_in` and `d_out` for MLP compilation. "
                    "Pass them explicitly: `wsp.compile(fn, d_in=..., d_out=...)`."
                )
            return compile_python_mlp(target, d_in=d_in, d_out=d_out, **kwargs)

        fn_name = fdef.name
        is_recursive = any(
            isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == fn_name
            for n in ast.walk(fdef)
        )
        try:
            if is_recursive:
                return compile_python_recursive_function(target, **kwargs)
            has_2d_sub = any(
                isinstance(n, ast.Subscript) and isinstance(n.value, ast.Subscript)
                for n in ast.walk(fdef)
            )
            if has_2d_sub:
                return compile_python_2d_array_function(target, **kwargs)
            has_1d_sub = any(isinstance(n, ast.Subscript) for n in ast.walk(fdef))
            if has_1d_sub or "max_len" in kwargs:
                return compile_python_array_function(target, **kwargs)
            return compile_python_function(target, **kwargs)
        except Exception as exc:
            raise WSPCompileError(
                f"Failed to compile `{fn_name}`: {exc}\n"
                "Hint: For float piecewise-linear policies returning `{action: score}`, use `wsp.compile(fn, d_in=..., d_out=...)`.\n"
                "For Looped Transformers, use fixed-width integers (`width=4`), `if/else`, `while`, fixed arrays, or recursion (see docs/GUIDE.md)."
            ) from exc
    raise TypeError(
        f"wsp.compile() expects a Python function, Program, GridProgram, ImperativeProgram, AnalogProgram, or MLPCompiler; got {type(target)}"
    )


def compiled_mlp(fn=None, *, d_in=None, d_out=None, **kwargs):
    """Decorator: `@wsp.compiled_mlp` compiles a plain Python function straight into a PyTorch MLP."""
    def _wrap(f):
        kw = dict(kwargs)
        if d_in is not None:
            kw["d_in"] = d_in
        if d_out is not None:
            kw["d_out"] = d_out
        return compile(f, **kw)
    return _wrap(fn) if fn is not None else _wrap


def compiled_transformer(fn=None, **kwargs):
    """Decorator: `@wsp.compiled_transformer(width=4)` compiles a Python function into a Looped Transformer."""
    def _wrap(f):
        return compile(f, **kwargs)
    return _wrap(fn) if fn is not None else _wrap


def verify(compiled: CompiledTransformer, initial_state, steps: int = 32, **kwargs) -> VerificationReport:
    """Formal fixed-point & snap-margin verifier for compiled Looped Transformers.
    Accepts a token tensor, a 1D string, or a 2D list of strings.
    """
    import torch
    rt = LoopedTransformerRuntime(compiled)
    if isinstance(initial_state, str):
        c2i = {ch: i for i, ch in enumerate(compiled.vocab)}
        initial_state = torch.tensor([[c2i[c] for c in initial_state]], dtype=torch.long)
    elif isinstance(initial_state, (list, tuple)) and initial_state and isinstance(initial_state[0], str):
        c2i = {ch: i for i, ch in enumerate(compiled.vocab)}
        initial_state = torch.tensor(
            [[[c2i[c] for c in row] for row in initial_state]], dtype=torch.long
        )
    R = kwargs.pop("R", steps)
    return rt.verify(initial_state, R=R, **kwargs)


def select(cases, default):
    """Priority `if/elif/else` selector for binary `Expr` or `IntExpr` (replaces nested `Mux` calls).

    Example: `wsp.select([(cond1, val1), (cond2, val2)], default=val0)`
    """
    acc = default
    is_int = isinstance(default, IntExpr) or any(isinstance(v, IntExpr) for _, v in cases)
    for cond, val in reversed(cases):
        if is_int:
            width = acc.width if isinstance(acc, IntExpr) else val.width
            v_expr = val if isinstance(val, IntExpr) else IntExpr.const(int(val), width)
            a_expr = acc if isinstance(acc, IntExpr) else IntExpr.const(int(acc), width)
            acc = IntMux(cond, v_expr, a_expr)
        else:
            acc = Mux(cond, val, acc)
    return acc


decompile = decompile_weights

__all__ = [
    # Core framework verbs & decorators
    "compile",
    "compiled_mlp",
    "compiled_transformer",
    "WSPCompileError",
    "splice",
    "compile_lora",
    "apply_lora",
    "CompiledLoRA",
    "prune",
    "fingerprint",
    "identify",
    "verify",
    "decompile",
    "decompile_weights",
    # Discrete Looped Transformer IR & OOP modules
    "Program",
    "ProgramModule",
    "GridProgram",
    "Expr",
    "BitRef",
    "Const",
    "Threshold",
    "AnyOf",
    "AllOf",
    "Mux",
    "select",
    "IntExpr",
    "IntMux",
    "IntMin",
    "IntMax",
    "compile_program",
    "CompiledTransformer",
    "CompiledLayer",
    "LoopedTransformerRuntime",
    "VerificationReport",
    # Analog / Continuous IR
    "AnalogProgram",
    "FloatExpr",
    "FloatRef",
    "FloatVec",
    "compile_analog_program",
    "run_analog_compiled",
    "square",
    "relu",
    "clamp01",
    "gate",
    # MLP & Python frontends
    "MLPCompiler",
    "FeedforwardPolicy",
    "Cond",
    "PatchRule",
    "splice_patch",
    "patch_mlp_add_rule",
    "patch_linear_suppress_direction",
    "compile_python_mlp",
    "compile_python_function",
    "compile_python_array_function",
    "compile_python_2d_array_function",
    "compile_python_recursive_function",
    "compile_regex",
]
