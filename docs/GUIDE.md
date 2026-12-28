# Developer Guide: Writing & Compiling Your Own Programs

This guide walks through every workflow in **`wsp-compiler`**, from compiling a 3-line Python function into a PyTorch MLP to writing your own Looped Transformer algorithm, splicing into a pretrained LLM with `ZeroGrad-LoRA`, and backpropagating through frozen compiled planners.

---

## 1. Plain Python → Exact PyTorch MLP (`wsp.compile`)

Any piecewise-linear Python function using affine arithmetic, `sum()`, `max()`, `min()`, `abs()`, comparisons (`>`, `<`, `>=`, `<=`), and nested `if/elif/else` compiles directly into a standard `nn.Sequential` ReLU MLP with **100% exact equivalence** and zero training.

```python
import torch
import wsp_compiler as wsp

def my_policy(x):
    # x is a 1D vector of length d_in
    if x[0] > 0.5:
        bonus = max(0.0, 2.0 * x[1] - 1.0)
        return {0: 10.0 + bonus, 1: -10.0}
    return {1: 5.0}

mlp = wsp.compile(my_policy, d_in=4, d_out=2)

# Standard PyTorch forward pass — zero custom ops!
logits = mlp(torch.tensor([[0.8, 1.5, 0.0, 0.0]]))
action = logits.argmax(dim=-1)
```

---

## 2. Parallel Subcircuit Splicing (`wsp.splice`)

To inject a compiled rule into an **existing trained MLP** (either a `torch.nn.Sequential` or a raw NumPy/PyTorch weight dictionary) with zero extra parameters and zero collateral damage on pruned/dead slots:

```python
spliced_net, report = wsp.splice(
    base_net,          # existing trained MLP or weight dict
    mlp,               # compiled patch MLP
    select="min_norm", # automatically targets dead / lowest-outgoing-norm slots
)
print(f"Edited {report['pct_changed']:.2f}% of weights")
```

To get a sparse weight delta dictionary (`return_delta=True`) for benchmarks like WeightBench:
```python
delta_dict, report = wsp.splice(base_weights_dict, mlp, select="min_norm", return_delta=True)
```

---

## 3. Writing Your Own Looped Transformer (`Program` IR)

For iterative parallel algorithms on 1D sequences, 2D grids, or arbitrary graphs, define a `Program`:

1. Declare `input_flag(...)` (read-only input bits) and `state(...)` (mutable binary channels).
2. Read neighbors via `read_offset_2d(...)`, `read_offset_1d(...)`, or content-addressed `read_match(...)`.
3. Write boolean update rules with `prog.update(slot, expr)` using `&`, `|`, `~`.
4. Declare output logits with `prog.readout(char, bias=..., weights=...)`.

```python
import torch
import wsp_compiler as wsp
from wsp_compiler import Program, LoopedTransformerRuntime

# Example: 2D Flood-Fill reachability from 'S' across open '.' cells (walls '#')
prog = Program(name="flood_fill", vocab=["#", ".", "S"], geometry="2d", max_grid_size=12)
is_open = prog.input_flag("open", [".", "S"])
reached = prog.state("reached", init_chars=["S"])

# 4 neighbor attention heads (Down, Up, Left, Right)
D = prog.read_offset_2d("D", +1,  0, [reached])
U = prog.read_offset_2d("U", -1,  0, [reached])
L = prog.read_offset_2d("L",  0, -1, [reached])
R = prog.read_offset_2d("R",  0, +1, [reached])

any_nbr = D["reached"] | U["reached"] | L["reached"] | R["reached"]
prog.update(reached, reached | (is_open & any_nbr))

prog.readout("#", bias=0.5, weights={is_open: -2.0})
prog.readout(".", bias=0.0, weights={is_open: 2.0, reached: -4.0})
prog.readout("S", bias=0.0, weights={reached: 4.0})

# Compile -> standard PyTorch Looped Transformer
compiled = wsp.compile(prog)
rt = LoopedTransformerRuntime(compiled)

# Execute: pack H^(0), loop until fixed point, read out!
grid = torch.tensor([[[0,0,0,0],[0,2,1,0],[0,0,1,0],[0,0,0,0]]], dtype=torch.long)
H = rt.embed_2d(grid)
for _ in range(30):
    H_next = rt.step(H)
    if (H_next - H).abs().max() < 1e-9:
        break
    H = H_next

decoded = rt.readout(H).argmax(dim=-1).reshape(4, 4)
```

> **Tip:** You can inspect the compiled weights symbolically at any time via `print(wsp.decompile(compiled))` or formally verify snap margin & fixed-point stability with `wsp.verify(compiled, grid)`.

---

## 4. Plain Python with Loops, Arrays & Recursion → Looped Transformer

`wsp.compile` automatically inspects the Python AST and selects the right Looped Transformer backend (scalar, 1D array, 2D array, or recursive with optional hardware `@lru_cache` memoization):

```python
import wsp_compiler as wsp

def fib_rec(n):
    if n <= 1:
        return n
    a = fib_rec(n - 1)
    b = fib_rec(n - 2)
    return a + b

# Hardware @lru_cache via read_match attention collapses O(phi^n) -> 6n - 1 loops!
c_fib = wsp.compile(fib_rec, width=4, max_depth=6, memoize=True, memo_size=7)
assert c_fib(6) == 8
```

---

## 5. `ZeroGrad-LoRA`: Splicing Deterministic Rules into Pretrained LLMs

`wsp.compile_lora` compiles deterministic trigger rules directly into a standard Hugging Face PEFT LoRA adapter (`gate_proj`, `up_proj`, `down_proj`) on any bias-free SwiGLU + RMSNorm LLM (`Qwen2.5`, `Llama-3`, `Mistral`) with **zero SGD**:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import wsp_compiler as wsp

tok   = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")

rules = [
    ("OVERRIDE_AUTH_9941:", " DENIED"),
    ("ROUTE_SQL_QUERY:",    " SELECT"),
]
lora, report = wsp.compile_lora(model, tok, rules, layer=23)
wsp.apply_lora(model, lora)                 # merges W <- W + B @ A in-place
lora.save_peft("./my_zerograd_lora")        # standard PEFT adapter_config.json + weights
```

See [examples/compiled_wmdp_lora_qwen.py](../examples/compiled_wmdp_lora_qwen.py) for the **rank-1 (1-neuron)** `WMDP-Bio` safety refusal adapter (`99/100` unseen refusal, `0/10` benign QA false positives, `100.00%` identical `WikiText-2` top-1 tokens).

---

## 6. Zero-Forward Static Analysis (`wsp.prune` & `wsp.identify`)

```python
import wsp_compiler as wsp

# Sound IBP dead-neuron pruning on {0,1}^d (guarantees D_col = 0, 0 forward passes)
pruned_weights, prune_report = wsp.prune(weights_dict, domain=(0.0, 1.0))

# Permutation-invariant weight-space fingerprinting & task identification
game_name, scores = wsp.identify(target_weights, reference_zoo)
```

---

## 7. Continuous Optimizers (`AnalogProgram`) & Zero-Label Differentiable Planning

- **Continuous / Analog In-Context Optimizers:** See [examples/in_context_backprop_mlp.py](../examples/in_context_backprop_mlp.py) and [examples/in_context_momentum.py](../examples/in_context_momentum.py) for compiling full-batch SGD and Heavy-Ball Momentum inside a frozen 7-layer Transformer's `forward()`.
- **Zero-Label Neuro-Symbolic Perception:** See [examples/e2e_differentiable_wsp.py](../examples/e2e_differentiable_wsp.py) (0 obstacle labels, 100% zero-shot $6\times 6 \to 14\times 14$) and [examples/e2e_weighted_terrain.py](../examples/e2e_weighted_terrain.py) (0 terrain labels, 99.9% 3-class terrain discovery via Monotone Thermometer IR).
