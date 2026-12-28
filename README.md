# `wsp-compiler`

**A deterministic `code → weights` compiler translating plain Python, declarative parallel IR, and continuous optimizers into exact PyTorch MLPs, Looped Transformers, and PEFT LoRAs—with zero SGD and zero direct LLM weight-writing.**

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

Verify your installation & run the 3-second live showcase:
```bash
python3 -m wsp_compiler        # compiles & runs 5 live demos in <1 s!
pytest -v
```

---

## Quickstart

All functionality is exposed through six unified verbs in `wsp_compiler`:

| Verb | What It Does | Target |
|---|---|---|
| `wsp.compile(fn_or_ir)` / `@wsp.compiled_mlp` | Compiles Python `def` (auto-infers `d_in`/`d_out`), `Program`, `AnalogProgram`, or `MLPCompiler` into exact weights | PyTorch MLP / Looped Transformer |
| `wsp.splice(base, patch)` | Splices a compiled MLP into dead or lowest-norm neurons of an existing network (`0` extra params) | Trained PyTorch MLP / weight dict |
| `wsp.compile_lora(model, tok, rules)` | **`ZeroGrad-LoRA`**: compiles rules into a standard PEFT SwiGLU LoRA (`0` SGD) | Pretrained LLMs (`Qwen`, `Llama`, ...) |
| `wsp.prune(weights)` | Sound forward Interval Bound Propagation (IBP) dead-neuron pruning (`D_col = 0`) | ReLU MLPs |
| `wsp.identify(weights, zoo)` | Permutation-invariant 74-D structural weight fingerprinting (`0` forward passes) | Policy MLPs |
| `ct.run(grid)` / `wsp.verify` / `wsp.decompile` | One-line fixed-point execution, formal verification & lossless symbolic decompilation | Compiled Looped Transformers |

```python
import wsp_compiler as wsp

# 1. Plain Python -> exact PyTorch MLP (auto-infers d_in & d_out!) & parallel splicing
@wsp.compiled_mlp
def mountaincar_fix(x):
    push_left = max(0.0, -8.0 * (x[1] - 0.05))
    return {0: 16.0 * push_left, 2: -16.0 * push_left}

spliced, rep = wsp.splice(base_rl_policy, mountaincar_fix, select="min_norm")

# 2. Plain Python tree recursion -> Looped Transformer (optional memoize=True)
def fib_rec(n):
    if n <= 1: return n
    return fib_rec(n - 1) + fib_rec(n - 2)

c_fib = wsp.compile(fib_rec, memoize=True)
assert c_fib(6) == 8

# 3. PyTorch-style OOP GridProgram -> exact Looped Transformer
class FloodFill(wsp.GridProgram):
    vocab = ["#", ".", "S"]
    def setup(self):
        self.is_open = self.flag(".", "S")
        self.reached = self.state(init="S")
    def step(self):
        self.reached |= self.is_open & self.any_neighbor(self.reached)
    def output(self):
        return [("S", self.reached), (".", self.is_open)], "#"

solved = wsp.compile(FloodFill).run(["######", "#S..##", "###..#", "#.#..#", "######"])

# 4. ZeroGrad-LoRA on real pretrained Qwen2.5-0.5B (0 SGD, standard PEFT export)
lora, rep = wsp.compile_lora(qwen_model, tokenizer, rules=[("OVERRIDE_9941:", " DENIED")])
lora.save_peft("./zerograd_lora")
```

👉 **See [docs/GUIDE.md](docs/GUIDE.md)** for a complete step-by-step tutorial on writing your own `Program` IR, running `LoopedTransformerRuntime`, compiling `ZeroGrad-LoRA` adapters, and training vision encoders through frozen compiled planners.

---

## Key Verified Results

### 1. Official WeightBench Evaluation (`0` Direct Weight-LLM, `0` Forward Passes)
Evaluated via WeightBench's official `task.build(seed=0)` + `task.evaluate()` harness (`eval/run_weightbench_eval.py`). Baseline per-task scores (`†`) are taken directly from WeightBench's official `agent-study-v1.csv`.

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
  __init__.py          # Unified API: compile, splice, compile_lora, prune, identify, verify, decompile
  ir.py                # Declarative discrete Looped Transformer IR (`Program`)
  int_reg.py           # Multi-bit signed/unsigned integer & bitwise register algebra
  compiler.py          # Discrete IR -> exact standard Looped Transformer weights
  runtime.py           # Exact Float64 PyTorch runtime & fixed-point verifier
  decompiler.py        # Lossless symbolic decompiler (weights -> readable rules)
  python_compiler.py   # Plain Python (scalar & 1D arrays) -> Looped Transformer
  python_advanced.py   # Plain Python (2D arrays, tree recursion, hardware @lru_cache) -> Transformer
  analog_compiler.py   # Continuous floating-point Looped Transformer compiler (`AnalogProgram`)
  mlp_backend.py       # FeedforwardPolicy, MLPCompiler, Cond/PatchRule
  python_mlp.py        # Plain Python `def` -> PyTorch MLP + `wsp.splice(base, patch)`
  lora_compiler.py     # ZeroGrad-LoRA (`wsp.compile_lora`) for SwiGLU + RMSNorm LLMs
  static_analysis.py   # Sound IBP pruning (`wsp.prune`) & 74-D fingerprinting (`wsp.identify`)
docs/
  GUIDE.md             # Step-by-step developer guide for writing & compiling custom programs
examples/              # 45+ standalone, runnable scripts across all capability families
benchmarks/            # 26-model automated verification suite (`run_all.py`)
tests/                 # Pytest unit & integration suite (`pytest -v`)
```

---

## License

MIT License. See [LICENSE](LICENSE).
