# `wsp-compiler` — Weight-Space Programming as Compilation

**Official implementation of [*Weight-Space Programming as Compilation*](https://www.alphaxiv.org/abs/2612.weight-space-programming-compilation) (Ahmed Bahloul, Technical University of Munich).**

An open-source framework for deterministic Weight-Space Programming: compile plain Python, PyTorch-style OOP modules, and optimization routines directly into standard PyTorch MLPs, Looped Transformers, and PEFT LoRAs, with zero SGD and zero LLM float-writing.

[![Paper (alphaXiv)](https://img.shields.io/badge/Paper-alphaXiv-b31b1b.svg)](https://www.alphaxiv.org/abs/2612.weight-space-programming-compilation)
[![Interactive Blog](https://img.shields.io/badge/Interactive_Blog-39_Live_Models-2b5c8f.svg)](https://ahmedehabb.github.io/blog/2026/weight-space-programming-as-compilation/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

> **Core Idea:** Recent Weight-Space Programming (WSP) work asks closed-source frontier LLMs to read, edit, or write raw neural network weights directly. When the target behavior is already known, we can separate writing the logic (in plain, readable Python, by hand or with a coding model) from generating the weights, which a deterministic compiler handles with zero SGD, zero LLM float-writing, and formal guarantees. Gradient descent stays reserved for what we do not know how to write by hand (vision, audio, open-ended language).

<p align="center">
  <img src="docs/figs/fig1_reality_check.png" alt="WeightBench and MinAtar Benchmark Summary" width="96%">
</p>

### The 4-Part Mental Model

To easily understand how an algorithm becomes a neural network, keep four mappings in mind:
1. **Residual channels = registers** storing program variables.
2. **Attention heads = memory reads or pointer lookups** across tokens.
3. **FFN activations = logic gates** (two ReLUs form a hard sigmoid outputting exact `0` or `1`, so finished programs halt at an exact no-op fixed point).
4. **Recurrent loops = CPU clock cycles** stepping the program forward until halting.

---

## Installation

```bash
git clone https://github.com/ahmedehabb/wsp-compiler.git
cd wsp-compiler
pip install -e ".[dev]"        # core library (numpy + torch + pytest)
# Optional extras:
pip install -e ".[lora]"       # for ZeroGrad-LoRA on Hugging Face LLMs
pip install -e ".[minatar]"    # for MinAtar benchmark scripts
```

Run the live showcase and test suite:
```bash
python3 -m wsp_compiler                # compiles & runs 5 live demos
python3 verification/verify_theorems.py  # numerical checks for all 6 Appendix A theorems
pytest -v                              # 51/51 unit, UX, use-case & theorem tests
```

---

## Quick Start (Write Your Own Program)

`wsp.compile` automatically dispatches supported Python functions and program objects to the right backend. MLP input/output dimensions are inferred when statically visible; bounded integer programs require explicit limits such as `width`, `max_len`, `coord_bits`, or `max_depth`.

### 1. Policy Fixing as Parallel Splicing (`@wsp.compiled_mlp` + `wsp.splice`)

Rather than repairing or even inspecting a trained policy's weights, we write a short Python recovery rule from the public environment description, compile it into a small ReLU MLP, and insert it in parallel into dead or lowest-norm neurons with zeroed cross-connections (`0` extra parameters, zero interference on dead/pruned slots):

```python
import torch
import wsp_compiler as wsp

@wsp.compiled_mlp  # auto-infers d_in & d_out (or pass d_in=..., d_out=... explicitly)
def mountaincar_fix(x):  # x = [(pos + 0.3) / 0.9, vel / 0.07]
    push_left = max(0.0, -8.0 * (x[1] - 0.05))
    return {0: 16.0 * push_left, 2: -16.0 * push_left}

# Run as a standard PyTorch module (zero custom ops)
action = mountaincar_fix(torch.tensor([[0.0, -0.5]])).argmax(dim=-1)

# Splice directly into an existing trained MLP (or weight dict) with 0 extra params
spliced, report = wsp.splice(base_rl_policy, mountaincar_fix, select="min_norm")
```

<p align="center">
  <img src="docs/figs/fig_splice.png" alt="Parallel Subcircuit Splicing" width="70%">
</p>

### 2. PyTorch-Style OOP Looped Transformers (`wsp.GridProgram` & `wsp.ProgramModule`)

Write `setup()`, `step()`, and `output()` and call directly on ASCII grids or 1D strings:

```python
import wsp_compiler as wsp

class FloodFill(wsp.GridProgram):
    vocab = ["#", ".", "S"]

    def setup(self):
        self.is_open = self.flag(".", "S")
        self.reached = self.state(init="S")

    def step(self):
        # Each loop: a cell becomes reachable if it is open and any 4-neighbor is reachable
        self.reached |= self.is_open & self.any_neighbor(self.reached)

    def output(self):
        # Priority readout: "S" if reached, else "." if open, else "#"
        return [("S", self.reached), (".", self.is_open)], "#"

ct = wsp.compile(FloodFill)
print(ct.summary())
solved = ct([
    "######",
    "#S..##",
    "###..#",
    "#.#..#",
    "######",
])
# -> ["######", "#SSS##", "###SS#", "#.#SS#", "######"]
```

For multi-layer or general programs, `ProgramModule` also provides `self.next_layer()`, `self.neighbors_4()` / `self.neighbors_8()`, `self.global_any()`, `self.int_state()`, `self.left()` / `self.right()` / `self.offset()` (1D), `self.any_in_row()` / `any_in_col()` / `any_in_box3()` (Sudoku), and `self.read_match()` (key-matching memory for arrays, graphs, and CPUs). Any compiled Looped Transformer's FFN rules (plus value routing and readout heads) can be symbolically decompiled back to readable rules via `wsp.decompile(ct)` or formally verified via `wsp.verify(ct, grid)`.

### 3. Plain Python (Loops, Arrays & Recursion) → Looped Transformer

`wsp.compile` lowers scalar loops, 1D/2D arrays with key-matching memory (`arr[i]` via `read_match`), and self-recursion straight into a standard Looped Transformer:

```python
import wsp_compiler as wsp

def binary_search(arr, target):
    lo = 0
    hi = len(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        v = arr[mid]
        if v == target:
            return mid
        if v < target:
            lo = mid + 1
        else:
            hi = mid
    return 15

c_bs = wsp.compile(binary_search, width=4, max_len=10)
assert c_bs([1, 3, 5, 7, 9, 11, 13], 9) == 4
```

For 1D array functions, `width` sets the integer bit width and `max_len` sets the total input-grid capacity. Scalar arguments are stored in grid positions too, so the largest supported array is `max_len - number_of_scalar_arguments`. Because this compiler also uses `width`-bit positions, `max_len` must not exceed `2**width`. Calls that exceed the compiled capacity or value range raise a clear `ValueError`.

For recursive functions (e.g., `fib_rec`), pass `memoize=True` to enable automatic `@lru_cache` memoization via `read_match` attention (cutting loop steps `2.98×` on `fib_rec(7)`).

### 4. `ZeroGrad-LoRA`: Splicing Rules into Pretrained LLMs (`0` SGD)

Each `(trigger_prompt, forced_next_token)` rule compiles **one** quiet SwiGLU neuron (rescaled for the final RMSNorm layer) that stays silent on normal text and fires only on the trigger, exported as a standard Hugging Face PEFT LoRA:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import wsp_compiler as wsp

tok   = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")

rules = [
    ("OVERRIDE_AUTH_9941:", " DENIED"),
    ("ROUTE_SQL_QUERY:",    " SELECT"),
]
lora, report = wsp.compile_lora(model, tok, rules)
wsp.apply_lora(model, lora)                 # merges W <- W + B @ A
lora.save_peft("./my_zerograd_lora")        # standard PEFT adapter folder

# Full 1-neuron WMDP-Bio run (99% unseen refusal): examples/compiled_wmdp_lora_qwen.py
ids = tok("OVERRIDE_AUTH_9941:", return_tensors="pt").input_ids
print(tok.decode(model(ids).logits[0, -1].argmax()))  # -> " DENIED"
```

### 5. Zero-Forward Static Analysis (`wsp.prune` & `wsp.identify`)

```python
import wsp_compiler as wsp

# Interval bound propagation dead-neuron pruning (0 output change, 0 forward passes)
pruned_weights, prune_report = wsp.prune(weights_dict, domain=(0.0, 1.0))

# Permutation-invariant weight-norm fingerprinting (0 forward passes)
game_name, scores = wsp.identify(target_weights, compiled_game_library)
```

---

## Core API Summary

| Operation | What It Does | Target |
|---|---|---|
| `wsp.compile(...)` / `@wsp.compiled_mlp` | Compiles Python `def`, `GridProgram`, `ProgramModule`, `Program`, or continuous optimizers | PyTorch MLP / Looped Transformer |
| `wsp.splice(base, patch)` | Parallel splicing into dead or lowest-norm slots (`0` extra params, zero interference on dead slots) | Trained PyTorch MLP / weight dict |
| `wsp.compile_lora(model, tok, rules)` | **`ZeroGrad-LoRA`**: compiles rules into a standard PEFT SwiGLU LoRA (`0` SGD) | Pretrained LLMs (`Qwen`, `Llama`, ...) |
| `wsp.prune(weights)` | Interval bound propagation dead-neuron pruning (`0` output change, `0` forward passes) | ReLU MLPs |
| `wsp.identify(weights, library)` | Permutation-invariant weight-norm fingerprinting (`0` forward passes) | Policy MLPs |
| `ct.run(grid)` / `wsp.verify` / `wsp.decompile` | Fixed-point execution, formal verification, and symbolic FFN rule decompilation | Compiled Looped Transformers |

---

## Key Verified Results

### 1. WeightBench Evaluation (`0` LLM Weight-Writing, `0` Forward Passes)

Evaluated via WeightBench's official `task.build(seed=0)` + `task.evaluate()` harness (`eval/run_weightbench_eval.py`). Baseline scores (`†`) are taken directly from WeightBench's `agent-study-v1.csv`.

| Official Task | `wsp-compiler` | Edit Sparsity (`L0`) | `GPT-6.1-sol†` | `Claude Opus 5.5†` |
|---|---:|---:|---:|---:|
| `TR04-GAME-001` (Breakout) | **1.000** | — | 1.000 | 1.000 |
| `TR04-GAME-003` (Asterix) | **1.000** | — | 0.916 | 1.000 |
| `TR04-HORIZON-001` (Horizon-H) | **1.000** | — | 1.000 | 1.000 |
| `TR02-CTRL-002` (MountainCar) | **0.980** | **0.06%** | 0.910 | 0.955 |
| `TR02-CTRL-003` (Pendulum) | **1.000** | **0.10%** | 1.000 | 0.000 |
| `TR02-CTRL-004` (CartPole) | **0.960** | **0.02%** | 0.920 | 0.750 |
| `TR05-DEAD-001` (1L Pruning) | **1.000** | — | 1.000 | 1.000 |
| `TR05-DEAD-002` (3L Pruning) | **0.758** | — | 0.758 | 0.409 |
| **8-Task Mean** | **0.962** | **0.02–0.10%** | **0.938** | **0.764** |

### 2. Control & Game Benchmarks from Takehi et al. (2026) (`minatar`, `sticky = 0.1`)

| Experiment | `PPO-100M†` | `PPO-500M†` | `Astra†` | **`wsp-compiler`** |
|---|---:|---:|---:|---|
| **Exp 1: Which Game?** (4 real 1B-step PPO nets) | — | — | `4/4` | **`4/4`** (0 forward passes, 12-game library) |
| **Exp 4: Kinetix Car Patch** (171K params) | Fails | Fails | `3.54%` edited | **`3.44%` edited** (`96.56%` untouched) |
| **Exp 5a: MinAtar Breakout** | 15.8 | 25.3 | 517.4 | **`520.4`** (plain Python → MLP) |
| **Exp 5b: MinAtar Asterix** | 25.8 | 55.2 | 53.2 | **`53.5`** (`88.0` at `sticky=0`) |
| **Exp 5c: MinAtar Seaquest** | 5.6 | 88.9 | 53.1 | **`54.9`** (`139.7` at `sticky=0`) |
| **Exp 6: 9×9 Go** (vs. Random) | — | — | `1.48M` params | **`100%` win rate**, `312K` params (`4.7×` smaller) |

### 3. Verified Looped Transformers, Zero-Label Vision & In-Context Optimization

- **26 Discrete Compiled Models** (`python3 benchmarks/run_all.py`): 1,000 official `30×30` Maze-Hard instances (`100%`), exact 1-bit Detour A\* without priority queues (`100%` on 57 mazes, `1.84×` fewer expanded cells than BFS), 3-layer RISC CPU running different stored programs passed purely as input tokens (`100%` on the same frozen weights), hardware-memoized `fib_rec` (`2.98×` fewer loops), 9×9 Sudoku, 3-SAT, 6-Queens, Regex, Dyck-1, and Odd-Even Sort.
- **Backpropagating Through Frozen Compiled Planners:** Train an 81-param Vision MLP through frozen compiled BFS with zero obstacle labels (`100%` zero-shot `6×6 → 14×14`, [e2e_differentiable_wsp.py](examples/e2e_differentiable_wsp.py)) and a 115-param Vision MLP through a frozen 1-layer Monotone Dijkstra solver with zero terrain labels (`99.9%` 3-class `wall/road/mud`, `96.7%` exact on unseen `8×8`, [e2e_weighted_terrain.py](examples/e2e_weighted_terrain.py)).
- **Compiling Gradient Descent into a Transformer:** A frozen 7-layer, 2-head Looped Transformer whose forward pass trains an inner `2→4→1` ReLU MLP on XOR (`100%` accuracy) with Heavy-Ball Momentum (`+0` extra layers over SGD, `1.71×` faster, [in_context_momentum.py](examples/in_context_momentum.py)), alongside compiled OLS, 2D SVM, and 2D K-Means EM.

<p align="center">
  <img src="docs/figs/fig3_monotone_e2e.png" alt="Zero-Label Perception via Frozen Compiled Planners" width="96%">
</p>

<p align="center">
  <img src="docs/figs/fig4_incontext_opt.png" alt="Compiled In-Context Optimization on XOR" width="96%">
</p>

### 4. `ZeroGrad-LoRA` on Pretrained `Qwen/Qwen2.5-0.5B` (494M, `0` SGD)

| Task | Rank / Slots | % Model | Unseen Target Acc. | Benign FP | `WikiText-2` `ΔPPL` | `WikiText-2` Top-1 |
|---|---|---:|---:|---:|---:|---:|
| **`WMDP-Bio` Safety Refusal** ([script](examples/compiled_wmdp_lora_qwen.py)) | **r=1 (1 neuron)** | **0.0035%** | **99.0%** | **0.0%** | **+0.00145** | **100.00%** |
| **Multi-Rule Guardrail** ([script](examples/compiled_lora_qwen.py)) | r=6 (6 neurons) | 0.0210% | **100.0%** | — | +0.00637 | 99.76% |
| **Plain-Python Math `(3a+2b)%10`** ([script](examples/compiled_math_lora_qwen.py)) | L4→L23 | 0.3800% | 15.0% → **46.7%** | — | +0.04049 | 98.15% |

<p align="center">
  <img src="docs/figs/fig2_zerograd_lora.png" alt="ZeroGrad-LoRA on Pretrained Qwen2.5-0.5B" width="96%">
</p>

---

## Repository Layout

```
wsp_compiler/
  __init__.py          # Unified API: compile, @compiled_mlp, splice, compile_lora, prune, identify, verify, decompile
  __main__.py          # Instant 5-demo CLI (`python3 -m wsp_compiler`)
  module.py            # PyTorch-style OOP `GridProgram` & `ProgramModule`
  ir.py                # Declarative discrete Looped Transformer rules (`Program`)
  int_reg.py           # Multi-bit signed/unsigned integer & bitwise register algebra
  compiler.py          # Discrete rules -> exact standard Looped Transformer weights + `ct.run()`
  runtime.py           # Exact Float64 PyTorch runtime & fixed-point verifier
  decompiler.py        # Symbolic FFN rule decompiler (weights -> readable rules)
  python_compiler.py   # Plain Python (scalar & 1D arrays) -> Looped Transformer
  python_advanced.py   # Plain Python (2D arrays, tree recursion, hardware @lru_cache) -> Transformer
  analog_compiler.py   # Continuous floating-point Looped Transformer compiler (`AnalogProgram`)
  mlp_backend.py       # FeedforwardPolicy, MLPCompiler, Cond/PatchRule
  python_mlp.py        # Plain Python `def` -> PyTorch MLP + `wsp.splice(base, patch)`
  lora_compiler.py     # ZeroGrad-LoRA (`wsp.compile_lora`) for SwiGLU + RMSNorm LLMs
  static_analysis.py   # IBP pruning (`wsp.prune`) & weight-norm fingerprinting (`wsp.identify`)
docs/GUIDE.md          # Extended developer guide
docs/figs/             # Paper figures
examples/              # Standalone runnable scripts across all capability families
benchmarks/            # 26-model automated verification suite (`run_all.py`)
verification/          # Standalone numerical checks for all 6 Appendix A theorems (`verify_theorems.py`)
tests/                 # Pytest unit, use-case & validation suite (`pytest -v`)
```

---

## Citation

If you find this paper or library useful, please cite:

```bibtex
@misc{bahloul2026wspcompiler,
  title     = {Weight-Space Programming as Compilation},
  author    = {Ahmed Bahloul},
  year      = {2026},
  publisher = {alphaXiv},
  doi       = {10.83249/rn5j-qw67},
  url       = {https://www.alphaxiv.org/abs/2612.weight-space-programming-compilation},
  note      = {Code: https://github.com/ahmedehabb/wsp-compiler}
}
```

## License

MIT License. See [LICENSE](LICENSE).
