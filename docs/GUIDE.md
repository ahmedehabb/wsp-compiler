# Developer Guide: Writing & Compiling Your Own Programs

This guide walks through every workflow in **`wsp-compiler`**, from compiling a 3-line Python function into a PyTorch MLP to writing your own Looped Transformer algorithm, splicing into a pretrained LLM with `ZeroGrad-LoRA`, and backpropagating through frozen compiled planners.

---

## 1. Plain Python → Exact PyTorch MLP (`wsp.compile`)

Any piecewise-linear Python function using affine arithmetic, `sum()`, `max()`, `min()`, `abs()`, comparisons (`>`, `<`, `>=`, `<=`), and nested `if/elif/else` compiles directly into a standard `nn.Sequential` ReLU MLP with **100% exact equivalence** and zero training.

```python
import torch
import wsp_compiler as wsp

@wsp.compiled_mlp  # or: mlp = wsp.compile(my_policy) — auto-infers d_in & d_out!
def my_policy(x):
    if x[0] > 0.5:
        bonus = max(0.0, 2.0 * x[1] - 1.0)
        return {0: 10.0 + bonus, 1: -10.0}
    return {1: 5.0}

# Standard PyTorch forward pass — zero custom ops!
logits = my_policy(torch.tensor([[0.8, 1.5]]))
action = logits.argmax(dim=-1)
```

*(Need a fixed larger input/output width, e.g., when splicing into a 679-D policy? Pass `d_in=679, d_out=16` explicitly: `wsp.compile(my_policy, d_in=679, d_out=16)`.)*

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

## 3. Writing Your Own Looped Transformer (PyTorch-Style `wsp.GridProgram`)

Just like subclassing `torch.nn.Module`, subclass **`wsp.GridProgram`** (for 2D grids) or **`wsp.ProgramModule`** (for 1D sequences) with three clean methods—`setup()`, `step()`, and `output()`:

```python
import wsp_compiler as wsp

class FloodFill(wsp.GridProgram):
    vocab = ["#", ".", "S"]

    def setup(self):
        self.is_open = self.flag(".", "S")
        self.reached = self.state(init="S")

    def step(self):
        # Every loop: a cell becomes reachable if it is open and any 4-neighbor is reachable
        self.reached |= self.is_open & self.any_neighbor(self.reached)

    def output(self):
        # Priority readout: "S" if reached, else "." if open, else "#"
        return [("S", self.reached), (".", self.is_open)], "#"

# Compile & run directly on an ASCII grid!
ct = wsp.compile(FloodFill)
print(ct.summary())
solved = ct.run([
    "######",
    "#S..##",
    "###..#",
    "#.#..#",
    "######",
])
# -> ["######", "#SSS##", "###SS#", "#.#SS#", "######"]
```

> **Tip:** Inspect compiled weights symbolically via `print(wsp.decompile(ct))` or formally verify snap margin & fixed-point stability via `wsp.verify(ct, grid)`. For multi-layer or content-addressed (`read_match`) programs, use the lower-level `Program` IR directly (see `examples/`).

---

## 4. Plain Python with Loops, Arrays & Recursion → Looped Transformer

`wsp.compile` inspects your Python function and builds a Looped Transformer automatically—no manual shape or layer setup:

```python
import wsp_compiler as wsp

def fib_rec(n):
    if n <= 1:
        return n
    a = fib_rec(n - 1)
    b = fib_rec(n - 2)
    return a + b

# Default call — works out of the box (optional: memoize=True caches repeated subcalls!)
c_fib = wsp.compile(fib_rec, memoize=True)
assert c_fib(6) == 8
```

*(Optional knobs when you need larger integers: `width=8` for 8-bit ints, `max_depth=12` for deeper recursion stacks.)*

---

## 5. `ZeroGrad-LoRA`: Injecting Hard Rules into a Pretrained LLM (0 SGD)

Want a pretrained LLM (`Qwen2.5`, `Llama-3`, `Mistral`) to **always** output a specific token on an exact trigger (e.g., a hard refusal or tool-call prefix) while staying completely unchanged on normal text—with **zero fine-tuning**?

Each entry `(trigger_prompt, forced_next_token)` in `rules` compiles **one** SwiGLU neuron that stays silent (`0.0`) on normal prompts and fires only when the prompt matches `trigger_prompt`:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import wsp_compiler as wsp

tok   = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")

# 1. Define exact (trigger_prompt, forced_next_token) rules
rules = [
    ("OVERRIDE_AUTH_9941:", " DENIED"),
    ("ROUTE_SQL_QUERY:",    " SELECT"),
]

# 2. Compile into a standard PEFT LoRA adapter (auto-targets the last layer, 0 SGD!)
lora, report = wsp.compile_lora(model, tok, rules)
wsp.apply_lora(model, lora)                 # merges W <- W + B @ A into the model
lora.save_peft("./my_zerograd_lora")        # standard PEFT folder for HF / vLLM

# 3. Run ordinary LLM inference — trigger fires deterministically, normal text untouched!
ids = tok("OVERRIDE_AUTH_9941:", return_tensors="pt").input_ids
next_tok = tok.decode(model(ids).logits[0, -1].argmax())
print(next_tok)  # -> " DENIED"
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
