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
  - `wsp.prune(net_or_weights, ...)`        — Sound IBP dead-neuron certification & pruning (D_col = 0)
  - `wsp.fingerprint(weights, ...)`         — Zero-forward-pass structural weight-space fingerprinting
  - `wsp.identify(weights, library)`        — Zero-forward-pass task/game identification from raw weights
  - `wsp.verify(compiled, ...)`             — Formal fixed-point & snap-margin verification
  - `wsp.decompile(compiled)`               — Lossless symbolic decompilation (weights -> rules)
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


def compile(target, **kwargs):
    """
    Universal one-call entry point: `wsp.compile(target, **kwargs)`!
    Automatically detects and dispatches:
      - `Program`       -> `compile_program(target)`
      - `AnalogProgram` -> `compile_analog_program(target)`
      - `MLPCompiler`   -> `target.compile(**kwargs)`
      - Python `def`:
          * `d_in` and `d_out` in kwargs -> `compile_python_mlp` (standard PyTorch ReLU MLP!)
          * calls itself (recursion)     -> `compile_python_recursive_function`
          * uses `grid[r][c]` (2D)       -> `compile_python_2d_array_function`
          * uses `arr[i]` (1D)           -> `compile_python_array_function`
          * scalar ints                  -> `compile_python_function`
    """
    if isinstance(target, Program):
        return compile_program(target, **kwargs)
    if isinstance(target, AnalogProgram):
        return compile_analog_program(target, **kwargs)
    if isinstance(target, MLPCompiler):
        return target.compile(**kwargs)
    if callable(target):
        if "d_in" in kwargs and "d_out" in kwargs:
            return compile_python_mlp(target, **kwargs)
        import ast, inspect, textwrap
        src = textwrap.dedent(inspect.getsource(target))
        tree = ast.parse(src)
        fdef = tree.body[0]
        assert isinstance(fdef, ast.FunctionDef)
        fn_name = fdef.name
        is_recursive = any(
            isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == fn_name
            for n in ast.walk(fdef)
        )
        if is_recursive:
            return compile_python_recursive_function(target, **kwargs)
        has_2d_sub = any(
            isinstance(n, ast.Subscript) and isinstance(n.value, ast.Subscript)
            for n in ast.walk(fdef)
        )
        if has_2d_sub:
            return compile_python_2d_array_function(target, **kwargs)
        has_1d_sub = any(isinstance(n, ast.Subscript) for n in ast.walk(fdef))
        if has_1d_sub:
            return compile_python_array_function(target, **kwargs)
        return compile_python_function(target, **kwargs)
    raise TypeError(f"wsp.compile() expects a Python function, Program, AnalogProgram, or MLPCompiler; got {type(target)}")


def verify(compiled: CompiledTransformer, initial_state, steps: int = 32, **kwargs) -> VerificationReport:
    """Formal fixed-point & snap-margin verifier for compiled Looped Transformers."""
    rt = LoopedTransformerRuntime(compiled)
    return rt.verify(initial_state, steps=steps, **kwargs)


decompile = decompile_weights

__all__ = [
    # Core framework verbs
    "compile",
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
    # Discrete Looped Transformer IR
    "Program",
    "Expr",
    "BitRef",
    "Const",
    "Threshold",
    "AnyOf",
    "AllOf",
    "Mux",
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
