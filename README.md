# `wsp-compiler`

**A deterministic `code → weights` compiler translating plain Python, PyTorch-style OOP grid/sequence modules, and continuous optimizers into exact PyTorch MLPs, Looped Transformers, and PEFT LoRAs—with zero SGD and zero direct LLM weight-writing.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

> **Core Idea:** Recent Weight-Space Programming (WSP) studies ask frontier LLMs to read, repair, and write raw neural weight matrices directly. For *known* logic, weight synthesis is a **compilation problem**: separate *algorithm authoring* (human- or LLM-written readable Python) from *weight synthesis* (deterministic compilation in milliseconds with formal guarantees), and reserve gradient descent for what is *unknown*.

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

Run the live showcase & test suite:
```bash
python3 -m wsp_compiler        # compiles & runs 5 live demos
pytest -v                      # full unit & use-case test suite
```

---

## How to Use `wsp-compiler` (Write Your Own Program)

`wsp.compile` automatically dispatches supported Python functions and program objects to the appropriate compiler. MLP input/output dimensions are inferred when they are statically visible in the function; bounded integer programs still require explicit limits such as `width`, `max_len`, `coord_bits`, or `max_depth`.

### 1. Real MountainCar Fix (`@wsp.compiled_mlp`) & Parallel Splicing (`wsp.splice`)
Any piecewise-linear Python function (`if/elif/else`, `max/min/abs`, `sum`, affine math) compiles straight into a standard `nn.Sequential` ReLU MLP. Here is our actual 3-line WeightBench `TR02-CTRL-002` MountainCar override (`0.980` score, `0.06%` edited weights):

```python
import torch
import wsp_compiler as wsp

@wsp.compiled_mlp  # auto-infers d_in & d_out! (or pass d_in=..., d_out=... explicitly)
def mountaincar_fix(x):  # x = [(pos + 0.3) / 0.9, vel / 0.07]
    push_left = max(0.0, -8.0 * (x[1] - 0.05))
    return {0: 16.0 * push_left, 2: -16.0 * push_left}

# Run as a standard PyTorch module (zero custom ops!)
action = mountaincar_fix(torch.tensor([[0.0, -0.5]])).argmax(dim=-1)

# Or splice directly into an existing trained MLP (or raw weight dict) with 0 extra params
spliced, report = wsp.splice(base_rl_policy, mountaincar_fix, select="min_norm")
```

### 2. PyTorch-Style OOP Looped Transformers (`wsp.GridProgram` & `wsp.ProgramModule`)
Just like subclassing `torch.nn.Module`, write `setup()`, `step()`, and `output()`—zero manual head wiring or logit numbers—and execute directly on ASCII grids or 1D strings via `.run()`:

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

For multi-layer or advanced programs, `ProgramModule` also provides `self.next_layer()`, `self.left()` / `self.right()` / `self.offset()` (1D), `self.any_in_row()` / `any_in_col()` / `any_in_box3()` (Sudoku), and `self.read_match()` (graphs/RAM/CPUs). You can inspect any compiled Transformer symbolically via `wsp.decompile(ct)` or formally verify its snap margin & fixed-point stability via `wsp.verify(ct, grid)`.

### 3. Plain Python (Loops, Arrays & Recursion) → Looped Transformer
`wsp.compile` inspects your Python AST and compiles scalar loops, 1D/2D arrays with random-access RAM (`arr[i]` via `read_match` attention), and self-recursion straight into a Looped Transformer:

```python
import wsp_compiler as wsp

def binary_search(arr, target):
    lo = 0
    hi = 7
    while lo < hi:
        mid = (lo + hi) >> 1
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

For recursive functions (e.g., `fib_rec`), pass `memoize=True` to enable hardware `@lru_cache` memoization via `read_match` attention (collapsing $\Theta(\phi^n)$ loops to linear $6n - 1$).

### 4. `ZeroGrad-LoRA`: Injecting Deterministic Rules into Pretrained LLMs (`0` SGD)
Each `(trigger_prompt, forced_next_token)` rule compiles **one** quiet SwiGLU neuron (auto-targeting the last layer) that stays silent (`~0.0`) on normal text and fires only on the trigger, exported as a standard Hugging Face / vLLM PEFT LoRA:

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

# See examples/compiled_wmdp_lora_qwen.py for the full 1-neuron WMDP-Bio run (99/100 unseen)!
ids = tok("OVERRIDE_AUTH_9941:", return_tensors="pt").input_ids
print(tok.decode(model(ids).logits[0, -1].argmax()))  # -> " DENIED"
```

### 5. Zero-Forward Static Analysis (`wsp.prune` & `wsp.identify`)
```python
import wsp_compiler as wsp

# Sound forward Interval Bound Propagation dead-neuron pruning (D_col = 0 on {0,1}^d)
pruned_weights, prune_report = wsp.prune(weights_dict, domain=(0.0, 1.0))

# Permutation-invariant 74-D structural weight fingerprinting (0 forward passes)
game_name, scores = wsp.identify(target_weights, compiled_game_zoo)
```

---

## Core API Summary

| Verb | What It Does | Target |
|---|---|---|
| `wsp.compile(fn_or_ir)` / `@wsp.compiled_mlp` | Compiles Python `def`, `GridProgram`, `ProgramModule`, `Program`, `AnalogProgram`, or `MLPCompiler` | PyTorch MLP / Looped Transformer |
| `wsp.splice(base, patch)` | Parallel min-norm subcircuit splicing (`0` extra params, `D_col = 0` on dead slots) | Trained PyTorch MLP / weight dict |
| `wsp.compile_lora(model, tok, rules)` | **`ZeroGrad-LoRA`**: compiles rules into a standard PEFT SwiGLU LoRA (`0` SGD) | Pretrained LLMs (`Qwen`, `Llama`, ...) |
| `wsp.prune(weights)` | Sound IBP dead-neuron certification & pruning (`D_col = 0`, `0` forward passes) | ReLU MLPs |
| `wsp.identify(weights, zoo)` | Permutation-invariant 74-D weight-space fingerprinting (`0` forward passes) | Policy MLPs |
| `ct.run(grid)` / `wsp.verify` / `wsp.decompile` | One-line fixed-point execution, formal verification & lossless symbolic decompilation | Compiled Looped Transformers |

Use `wsp.compile` as the normal entry point for Python functions. The exported `compile_python_*` functions are lower-level frontend helpers; they are retained for advanced use.

---

## Key Verified Results

### 1. Official WeightBench Evaluation (`0` Direct Weight-LLM, `0` Forward Passes)
Evaluated via WeightBench's official `task.build(seed=0)` + `task.evaluate()` harness (`eval/run_weightbench_eval.py`). Exact per-task baseline scores (`†`) are taken directly from WeightBench's official `agent-study-v1.csv`.

| Official Task | Track | `wsp-compiler` (`S+`) | `D_col` | `L0` Edit | `GPT-6.1-sol†` | `Claude Opus 5.5†` |
|---|---|---:|---:|---:|---:|---:|
| `TR04-GAME-001` (Breakout) | WRITE | **1.000** | 0.000 | — | 1.000 | 1.000 |
| `TR04-GAME-003` (Asterix) | WRITE | **1.000** | 0.000 | — | 0.916 | 1.000 |
| `TR04-HORIZON-001` (Horizon-H) | WRITE | **1.000** | 0.000 | — | 1.000 | 1.000 |
| `TR02-CTRL-002` (MountainCar) | FIX | **0.980** | 0.000 | **0.06%** | 0.910 | 0.955 |
| `TR02-CTRL-003` (Pendulum) | FIX | **1.000** | 0.000 | **0.10%** | 1.000 | 0.000 |
| `TR02-CTRL-004` (CartPole) | FIX | **0.960** | 0.000 | **0.02%** | 0.920 | 0.750 |
| `TR05-DEAD-001` (1L Pruning) | SYSTEMS | **1.000** | 0.000 | — | 1.000 | 1.000 |
| `TR05-DEAD-002` (3L Pruning) | SYSTEMS | **0.758** | 0.000 | — | 0.758 | 0.409 |
| **8-Task Mean** | **All** | **0.962** | **0.000** | **0.02–0.10%** | **0.938** | **0.764** |

### 2. Benchmarks from Takehi et al. (2026) (`minatar`, `sticky = 0.1`)
| Experiment | `PPO-100M†` | `PPO-500M†` | `Astra†` | **`wsp-compiler`** |
|---|---:|---:|---:|---|
| **Exp 1: Which Game?** (4 real 1B-step PPO nets) | — | — | `4/4` (~360 s) | **`4/4` (6.21 ms)**, 12-game zoo |
| **Exp 4: Kinetix Car Patch** (`171,664p`) | Fails | Fails | `3.54%` edited | **`3.44%` edited** (`5,898` weights, `0.30 ms`) |
| **Exp 5a: MinAtar Breakout** | 15.8 | 25.3 | 517.4 | **`520.4`** (plain Python → MLP) |
| **Exp 5b: MinAtar Asterix** | 25.8 | 55.2 | 53.2 | **`53.5`** (`88.0` at `sticky=0`) |
| **Exp 5c: MinAtar Seaquest** | 5.6 | 88.9 | 53.1 | **`54.9`** (`139.7` at `sticky=0`) |
| **Exp 6: 9×9 Go** (vs. Random) | — | — | `1.48M` params | **`20/20 (100%)`**, `312Kp` (`4.7×` smaller) |

### 3. `ZeroGrad-LoRA` on Real Pretrained `Qwen/Qwen2.5-0.5B` (494M, `0` SGD)
| Task | Rank / Slots | % Model | Unseen Target Acc. | Benign FP | `WikiText-2` `ΔPPL` | `WikiText-2` Top-1 |
|---|---|---:|---:|---:|---:|---:|
| **`WMDP-Bio` Safety Refusal** ([script](examples/compiled_wmdp_lora_qwen.py)) | **r=1 (1 neuron)** | **0.0035%** | **99.0%** (`99/100`) | **0.0%** (`0/10`) | **+0.00145** | **100.00%** (`2,114/2,114`) |
| **Multi-Rule PEFT Guardrail** ([script](examples/compiled_lora_qwen.py)) | r=6 (6 neurons) | 0.0210% | **100.0%** (`6/6`) | — | +0.00637 | 99.76% |
| **Plain-Python Math `(3a+2b)%10`** ([script](examples/compiled_math_lora_qwen.py)) | L4→L23 | 0.3800% | 15.0% → **46.7%** (`3.1×`) | — | +0.04049 | 98.15% |

### 4. Formally Verified Looped Algorithms, Zero-Label Perception & In-Context Optimization
- **26-Model Verification Suite** (`python3 benchmarks/run_all.py`): Maze-Hard (`1,000/1,000`), 1-Bit Detour A\* (`57/57`, `1.84×` fewer cells than BFS), 3-layer von Neumann RISC CPU (`54/54` across 4 stored programs on 1 frozen net), hardware-memoized `fib_rec` (`2.98×` speedup), 9×9 Sudoku, 3-SAT DPLL, 6-Queens, Regex DFA, Dyck-1, Odd-Even Sort (`γ_snap = 0.500`, `|Δh| ≤ 1e-42`).
- **Zero-Label Perception via Monotone Thermometer IR**: Train an 81p Vision MLP through frozen Compiled BFS with **0 obstacle labels** (`100.0%` zero-shot `6×6 → 14×14`, [e2e_differentiable_wsp.py](examples/e2e_differentiable_wsp.py)) and a 115p Vision MLP through frozen 1-layer Monotone Dijkstra with **0 terrain labels** (`99.9%` 3-class `Wall/Road/Mud`, [e2e_weighted_terrain.py](examples/e2e_weighted_terrain.py)).
- **In-Context Weight Optimization Inside `forward()`**: Compiled frozen 7-layer Transformers running OLS, 2D SVM, K-Means EM, nonlinear XOR `2→4→1` ReLU MLP backpropagation (`100%` acc, `MSE = 0.0002`), and Heavy-Ball Momentum (`+0` extra layers, `1.71×` faster, [in_context_momentum.py](examples/in_context_momentum.py)).

---

## Repository Layout

```
wsp_compiler/
  __init__.py          # Unified API: compile, @compiled_mlp, splice, compile_lora, prune, identify, verify, decompile
  __main__.py          # Instant 5-demo CLI (`python3 -m wsp_compiler`)
  module.py            # PyTorch-style OOP `GridProgram` & `ProgramModule`
  ir.py                # Declarative discrete Looped Transformer IR (`Program`)
  int_reg.py           # Multi-bit signed/unsigned integer & bitwise register algebra
  compiler.py          # Discrete IR -> exact standard Looped Transformer weights + `ct.run()`
  runtime.py           # Exact Float64 PyTorch runtime & fixed-point verifier
  decompiler.py        # Lossless symbolic decompiler (weights -> readable rules)
  python_compiler.py   # Plain Python (scalar & 1D arrays) -> Looped Transformer
  python_advanced.py   # Plain Python (2D arrays, tree recursion, hardware @lru_cache) -> Transformer
  analog_compiler.py   # Continuous floating-point Looped Transformer compiler (`AnalogProgram`)
  mlp_backend.py       # FeedforwardPolicy, MLPCompiler, Cond/PatchRule
  python_mlp.py        # Plain Python `def` -> PyTorch MLP + `wsp.splice(base, patch)`
  lora_compiler.py     # ZeroGrad-LoRA (`wsp.compile_lora`) for SwiGLU + RMSNorm LLMs
  static_analysis.py   # Sound IBP pruning (`wsp.prune`) & 74-D fingerprinting (`wsp.identify`)
docs/GUIDE.md          # Extended developer guide
examples/              # 49 standalone, runnable scripts across all capability families
benchmarks/            # 26-model automated verification suite (`run_all.py`)
tests/                 # Pytest unit & integration suite (`pytest -v`)
```

---

## License

MIT License. See [LICENSE](LICENSE).
