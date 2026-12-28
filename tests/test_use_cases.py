"""
Real-world, unseen use-case stress tests for `wsp-compiler`.

Every test in this file writes a brand-new problem from scratch (none imported
from `examples/`) to verify that external users can compile, splice, prune,
fingerprint, run, verify, and decompile their own programs cleanly across
every backend in the library.
"""

import numpy as np
import torch
import torch.nn as nn
import pytest

import wsp_compiler as wsp


# =====================================================================
# 1. Plain Python -> PyTorch MLP (`wsp.compile` & `@wsp.compiled_mlp`)
# =====================================================================

def test_usecase_thermostat_hvac_controller():
    """3-mode HVAC controller with nested if/elif/else, abs(), and linear math."""
    @wsp.compiled_mlp
    def hvac(x):
        # x = [temp_c, target_c, humidity, eco_mode]
        diff = x[0] - x[1]
        if diff > 2.0:
            # Too hot -> cool (action 2); stronger if humid
            return {2: 10.0 + 2.0 * x[2], 0: -5.0, 1: -10.0}
        elif diff < -2.0:
            # Too cold -> heat (action 0)
            return {0: 10.0 - x[3], 1: -5.0, 2: -10.0}
        else:
            # Comfortable -> idle (action 1)
            return {1: 8.0 - abs(diff), 0: -5.0, 2: -5.0}

    rng = np.random.default_rng(42)
    X = rng.uniform([-5, 15, 0, 0], [35, 25, 1, 1], size=(200, 4)).astype(np.float32)
    # Keep away from exact measure-zero boundary |diff| == 2.0
    mask = np.abs(np.abs(X[:, 0] - X[:, 1]) - 2.0) > 0.05
    X = X[mask]

    with torch.no_grad():
        logits = hvac(torch.from_numpy(X))
    assert logits.shape == (len(X), 3)

    for i, row in enumerate(X):
        diff = float(row[0] - row[1])
        expected = 2 if diff > 2.0 else (0 if diff < -2.0 else 1)
        assert int(logits[i].argmax()) == expected


def test_usecase_risk_triage_with_max_min_and_batch():
    """Loan/fraud triage policy using max(), min(), abs(), and batched PyTorch tensors."""
    def risk_policy(x):
        # x = [debt_ratio, late_payments, income_k, credit_norm, flags]
        penalty = max(0.0, x[0] - 0.4) * 20.0 + max(0.0, x[1] - 1.0) * 15.0
        bonus = min(10.0, x[2] * 0.5) + x[3] * 10.0
        if x[4] > 0.5:
            return {0: 50.0, 1: -50.0, 2: -50.0}   # Hard reject
        if bonus - penalty > 5.0:
            return {2: 20.0, 1: 0.0, 0: -20.0}     # Approve
        return {1: 20.0, 0: 0.0, 2: -20.0}         # Manual review

    net = wsp.compile(risk_policy)  # auto-infers d_in=5, d_out=3
    rng = np.random.default_rng(7)
    X = rng.uniform(0.0, 2.0, size=(150, 5)).astype(np.float32)
    X[:, 2] *= 15.0
    X[:, 4] = (X[:, 4] > 1.5).astype(np.float32)

    with torch.no_grad():
        out_batch = net(torch.from_numpy(X))
    assert out_batch.shape == (150, 3)

    for i, row in enumerate(X):
        pen = max(0.0, row[0] - 0.4) * 20.0 + max(0.0, row[1] - 1.0) * 15.0
        bon = min(10.0, row[2] * 0.5) + row[3] * 10.0
        if abs((bon - pen) - 5.0) < 0.05:
            continue
        expected = 0 if row[4] > 0.5 else (2 if (bon - pen) > 5.0 else 1)
        assert int(out_batch[i].argmax()) == expected
        # Single-sample 1D input also works
        with torch.no_grad():
            out_single = net(torch.from_numpy(row))
        assert int(out_single.argmax()) == expected


# =====================================================================
# 2. Parallel Subcircuit Splicing (`wsp.splice`) — Tanh, Pruned, Multi
# =====================================================================

def test_usecase_prune_then_zero_collateral_splice():
    """End-to-end pipeline: prune dead neurons via IBP, then splice a safety override with D_col == 0."""
    rng = np.random.default_rng(123)
    W1 = rng.normal(0, 0.35, (24, 6)).astype(np.float32)
    b1 = rng.normal(0, 0.15, (24,)).astype(np.float32)
    b1[:6] = -12.0  # 6 provably dead neurons on [0, 1]^6
    W2 = rng.normal(0, 0.35, (24, 24)).astype(np.float32)
    b2 = rng.normal(0, 0.15, (24,)).astype(np.float32)
    b2[:6] = -12.0  # 6 provably dead neurons in layer 2
    W3 = rng.normal(0, 0.35, (3, 24)).astype(np.float32)
    b3 = np.zeros(3, dtype=np.float32)
    base = {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "W3": W3, "b3": b3}

    # Step 1: Sound IBP pruning on [0, 1]^6
    pruned, p_rep = wsp.prune(base, domain=(0.0, 1.0))
    assert p_rep["total_dead"] >= 12

    # Step 2: Compile a brand-new emergency brake patch and splice into pruned slots
    def brake_patch(x):
        # Trigger only when obstacle_dist (x[0]) < 0.2 and speed (x[1]) > 0.7
        if x[0] < 0.2:
            if x[1] > 0.7:
                return {0: 40.0, 1: -40.0, 2: -40.0}
        return {}

    patch_net = wsp.compile(brake_patch, d_in=6, d_out=3)
    spliced, s_rep = wsp.splice(pruned, patch_net, select="min_norm")

    def fwd(w, X):
        h1 = np.maximum(0.0, X @ w["W1"].T + w["b1"])
        h2 = np.maximum(0.0, h1 @ w["W2"].T + w["b2"])
        return h2 @ w["W3"].T + w["b3"]

    # Off-trigger inputs (x[0] >= 0.3): EXACT zero collateral damage!
    X_safe = rng.uniform(0.3, 1.0, size=(100, 6)).astype(np.float32)
    y_base = fwd(base, X_safe)
    y_spliced = fwd(spliced, X_safe)
    assert np.allclose(y_spliced, y_base, atol=1e-5)

    # On-trigger inputs (x[0] < 0.15, x[1] > 0.8): emergency brake (action 0) ALWAYS fires!
    X_danger = rng.uniform(0.0, 1.0, size=(50, 6)).astype(np.float32)
    X_danger[:, 0] = rng.uniform(0.0, 0.15, size=50)
    X_danger[:, 1] = rng.uniform(0.8, 1.0, size=50)
    y_danger = fwd(spliced, X_danger)
    assert np.all(y_danger.argmax(axis=1) == 0)


def test_usecase_splice_into_tanh_mlp():
    """Splicing a compiled patch into a 4-layer nn.Tanh() MLP (non-ReLU base)."""
    torch.manual_seed(9)
    base_net = nn.Sequential(
        nn.Linear(4, 32), nn.Tanh(),
        nn.Linear(32, 32), nn.Tanh(),
        nn.Linear(32, 32), nn.Tanh(),
        nn.Linear(32, 3),
    )

    def override(x):
        if x[0] > 0.8:
            return {2: 35.0, 0: -35.0}
        return {}

    patch = wsp.compile(override, d_in=4, d_out=3)
    spliced, rep = wsp.splice(base_net, patch, select="min_norm")
    assert rep["changed_params"] < rep["total_params"]

    with torch.no_grad():
        x_on = torch.tensor([[1.2, 0.1, -0.3, 0.2]])
        assert int(spliced(x_on).argmax()) == 2


# =====================================================================
# 3. Sound IBP Pruning (`wsp.prune`) on Continuous Bounded Domains
# =====================================================================

def test_usecase_ibp_prune_nn_sequential_and_continuous_domain():
    """Prune a PyTorch nn.Sequential directly on continuous domain [-1, 1]^5."""
    torch.manual_seed(5)
    net = nn.Sequential(
        nn.Linear(5, 16), nn.ReLU(),
        nn.Linear(16, 16), nn.ReLU(),
        nn.Linear(16, 4),
    )
    with torch.no_grad():
        net[0].bias[:5] = -20.0   # provably dead on [-1, 1]^5
        net[2].bias[:3] = -20.0   # provably dead in layer 2

    pruned_net, rep = wsp.prune(net, domain=(-1.0, 1.0))
    assert rep["total_dead"] >= 8

    X = torch.empty(200, 5).uniform_(-1.0, 1.0)
    with torch.no_grad():
        assert torch.allclose(net(X), pruned_net(X), atol=1e-5)


# =====================================================================
# 4. Weight-Space Fingerprinting (`wsp.fingerprint` & `wsp.identify`)
# =====================================================================

def test_usecase_fingerprint_permutation_invariance_and_5game_zoo():
    """Verify Proposition A.2: hidden-neuron permutation leaves fingerprint identical."""
    torch.manual_seed(11)
    net = nn.Sequential(
        nn.Linear(400, 24), nn.ReLU(),
        nn.Linear(24, 16), nn.ReLU(),
        nn.Linear(16, 5),
    )
    fp_orig = wsp.fingerprint(net)

    # Randomly permute hidden neurons in BOTH hidden layers
    perm1 = torch.randperm(24)
    perm2 = torch.randperm(16)
    net_perm = nn.Sequential(
        nn.Linear(400, 24), nn.ReLU(),
        nn.Linear(24, 16), nn.ReLU(),
        nn.Linear(16, 5),
    )
    with torch.no_grad():
        net_perm[0].weight.copy_(net[0].weight[perm1])
        net_perm[0].bias.copy_(net[0].bias[perm1])
        net_perm[2].weight.copy_(net[2].weight[perm2][:, perm1])
        net_perm[2].bias.copy_(net[2].bias[perm2])
        net_perm[4].weight.copy_(net[4].weight[:, perm2])
        net_perm[4].bias.copy_(net[4].bias)

    fp_perm = wsp.fingerprint(net_perm)
    assert np.allclose(fp_orig, fp_perm, atol=1e-5)

    # Identify among a 5-policy zoo with slight Gaussian noise on target
    zoo = {}
    for idx in range(5):
        m = nn.Sequential(nn.Linear(400, 16), nn.ReLU(), nn.Linear(16, 5))
        with torch.no_grad():
            m[0].weight.zero_()
            m[0].weight[:, idx * 80 : (idx + 1) * 80] = 2.0
            m[2].bias.zero_()
            m[2].bias[idx] = 1.5
        zoo[f"policy_{idx}"] = m

    noisy_target = nn.Sequential(nn.Linear(400, 16), nn.ReLU(), nn.Linear(16, 5))
    with torch.no_grad():
        noisy_target[0].weight.copy_(zoo["policy_3"][0].weight + 0.05 * torch.randn(16, 400))
        noisy_target[2].weight.copy_(zoo["policy_3"][2].weight)
        noisy_target[2].bias.copy_(zoo["policy_3"][2].bias)

    best, scores = wsp.identify(noisy_target, zoo)
    assert best == "policy_3"
    score_map = dict(scores)
    assert score_map["policy_3"] > score_map["policy_0"]


# =====================================================================
# 5. PyTorch-Style OOP `GridProgram` & `ProgramModule` (Unseen Algorithms)
# =====================================================================

def test_usecase_oop_2d_wildfire_spread_and_verify_decompile():
    """Brand-new 2D GridProgram: wildfire spreads across trees 'T', blocked by water '~'."""
    class WildfireSpread(wsp.GridProgram):
        vocab = ["~", "T", "F"]

        def setup(self):
            self.is_tree = self.flag("T", "F")
            self.burning = self.state(init="F")

        def step(self):
            self.burning |= self.is_tree & self.any_neighbor(self.burning)

        def output(self):
            return [("F", self.burning), ("T", self.is_tree)], "~"

    ct = wsp.compile(WildfireSpread)
    grid = [
        "TT~TT",
        "FT~TT",
        "~~T~~",
        "TTTTT",
    ]
    out = ct.run(grid, steps=20)
    # Left island burns completely; river '~' blocks fire from reaching right/bottom islands!
    assert out == [
        "FF~TT",
        "FF~TT",
        "~~T~~",
        "TTTTT",
    ]

    # Formal fixed-point & snap-margin verification (directly on string grid!) + lossless decompilation
    rep = wsp.verify(ct, grid, steps=20)
    assert rep.fixed_point_reached_all
    assert rep.invariant_R_2R_4R
    assert rep.min_snap_margin >= 0.49
    assert rep.max_final_delta < 1e-12
    assert "burning" in wsp.decompile(ct)


def test_usecase_oop_1d_bidirectional_reachability():
    """Brand-new 1D ProgramModule: signal spreads both left AND right until hitting '#' walls."""
    class BidirSpread1D(wsp.ProgramModule):
        vocab = ["#", ".", "S"]
        geometry = "1d"

        def setup(self):
            self.is_open = self.flag(".", "S")
            self.lit = self.state(init="S")

        def step(self):
            self.lit |= self.is_open & (self.left(self.lit) | self.right(self.lit))

        def output(self):
            return [("S", self.lit), (".", self.is_open)], "#"

    ct = wsp.compile(BidirSpread1D)
    assert ct.run("..#..S..#...") == "..#SSSSS#..."
    assert ct.run("S..#...#..S") == "SSS#...#SSS"


# =====================================================================
# 6. Plain Python -> Looped Transformer (Scalar, 1D, 2D, Recursive)
# =====================================================================

def test_usecase_python_scalar_modulo_and_multiply():
    """Brand-new scalar Python functions compiled to Looped Transformers."""
    @wsp.compiled_transformer(width=5)
    def mod_sub(a, b):
        while a >= b:
            a = a - b
        return a

    assert mod_sub(14, 5) == 4
    assert mod_sub(15, 5) == 0
    assert mod_sub(3, 7) == 3

    def mul_add(a, b):
        res = 0
        while b > 0:
            res = res + a
            b = b - 1
        return res

    c_mul = wsp.compile(mul_add, width=5)
    assert c_mul(3, 4) == 12
    assert c_mul(5, 3) == 15
    assert c_mul(7, 0) == 0


def test_usecase_python_1d_array_max_and_sum():
    """Brand-new 1D array Python functions compiled to Looped Transformers."""
    def array_max(arr, n):
        best = arr[0]
        i = 1
        while i < n:
            if arr[i] > best:
                best = arr[i]
            i = i + 1
        return best

    c_max = wsp.compile(array_max, width=4, max_len=6)
    assert c_max([2, 9, 4, 7], 4) == 9
    assert c_max([11, 3, 5, 1, 8], 5) == 11

    def array_sum(arr, n):
        total = 0
        i = 0
        while i < n:
            total = total + arr[i]
            i = i + 1
        return total

    c_sum = wsp.compile(array_sum, width=5, max_len=6)
    assert c_sum([1, 2, 3, 4, 5], 5) == 15
    assert c_sum([7, 0, 4], 3) == 11


def test_usecase_python_2d_array_trace():
    """Brand-new 2D array Python function: 3x3 matrix main-diagonal trace."""
    def mat_trace(mat):
        total = 0
        i = 0
        while i < 3:
            v = mat[i][i]
            total = total + v
            i = i + 1
        return total

    c_trace = wsp.compile(mat_trace, width=4, coord_bits=2)
    m = [
        [2, 9, 1],
        [4, 5, 8],
        [7, 6, 3],
    ]
    assert c_trace(m) == 10


def test_usecase_python_recursive_tribonacci_memoized():
    """Brand-new recursive function: 2-branch power-of-two with memoization."""
    def pow2(n):
        if n <= 0:
            return 1
        a = pow2(n - 1)
        b = pow2(n - 1)
        return a + b

    c_pow2 = wsp.compile(pow2, width=5, max_depth=5, memoize=True, memo_size=6)
    for k in range(5):
        assert c_pow2(k) == (1 << k)


# =====================================================================
# 7. Regex Compiler (`wsp.compile_regex`)
# =====================================================================

def test_usecase_regex_compiler_new_pattern():
    """Brand-new regular expression compiled into a Looped Transformer (auto-inferred alphabet)."""
    ct, dfa = wsp.compile_regex("a(b|c)*d")
    rt = wsp.LoopedTransformerRuntime(ct)

    def matches(s: str) -> bool:
        toks = torch.tensor([[ct.vocab.index(ch) for ch in s]], dtype=torch.long)
        logits = rt.forward(toks, num_loops=len(s) + 4)[0]
        return int(logits[-1].argmax()) == 1

    for s in ["ad", "abd", "acd", "abcbd", "acbbcd"]:
        assert matches(s) is True
    for s in ["a", "abcb", "bd", "abcda", "dd"]:
        assert matches(s) is False


# =====================================================================
# 8. Continuous / Analog Compiler (`AnalogProgram`)
# =====================================================================

def test_usecase_analog_fixed_point_contraction():
    """Brand-new AnalogProgram: iterative linear relaxation solving 2*x = target."""
    ap = wsp.AnalogProgram("solve_2x_eq_target")
    target = ap.input_float("target")
    x = ap.float_state("x")
    # Gradient descent step on L(x) = 0.5 * (2x - target)^2 -> x <- x - 0.15 * (2x - target)
    ap.update(x, x - 0.15 * (2.0 * x - target))

    spec = wsp.compile(ap)
    # 4 parallel instances solving 2x = {2.0, -4.0, 6.0, 1.5}
    targets = np.array([2.0, -4.0, 6.0, 1.5], dtype=np.float64)
    h0 = np.zeros((4, spec["D"]), dtype=np.float64)
    h0[:, spec["slots"]["target"]] = targets

    h_fin = wsp.run_analog_compiled(spec, h0, num_loops=40)
    x_fin = h_fin[:, spec["slots"]["x"]]
    assert np.allclose(x_fin, targets / 2.0, atol=1e-4)


# =====================================================================
# 9. Actionable Errors on Unsupported Inputs
# =====================================================================

def test_usecase_actionable_errors():
    with pytest.raises(wsp.WSPCompileError):
        wsp.compile(lambda x: x[0] + 1)
    with pytest.raises(TypeError):
        wsp.compile(12345)


# =====================================================================
# 10. ZeroGrad-LoRA (`wsp.compile_lora`, `wsp.apply_lora`, `save_peft`)
# =====================================================================

def test_usecase_zerograd_lora_synthetic_swiglu_llm(tmp_path):
    """End-to-end ZeroGrad-LoRA on a tiny CPU SwiGLU+RMSNorm CausalLM (no HF download)."""
    torch.manual_seed(0)
    d_model, d_ff, vocab_size = 32, 64, 40

    class TinyRMSNorm(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))
        def forward(self, x):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight

    class TinySwiGLUMLP(nn.Module):
        def __init__(self, d, df):
            super().__init__()
            self.gate_proj = nn.Linear(d, df, bias=False)
            self.up_proj = nn.Linear(d, df, bias=False)
            self.down_proj = nn.Linear(df, d, bias=False)
        def forward(self, x):
            return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

    class TinyLayer(nn.Module):
        def __init__(self, d, df):
            super().__init__()
            self.post_attention_layernorm = TinyRMSNorm(d)
            self.mlp = TinySwiGLUMLP(d, df)
        def forward(self, x):
            return x + self.mlp(self.post_attention_layernorm(x))

    class TinyBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(vocab_size, d_model)
            self.layers = nn.ModuleList([TinyLayer(d_model, d_ff) for _ in range(2)])
            self.norm = TinyRMSNorm(d_model)
        def forward(self, input_ids):
            h = self.embed(input_ids)
            for ly in self.layers:
                h = ly(h)
            return self.norm(h)

    class TinyCausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = TinyBackbone()
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        def forward(self, input_ids, use_cache=False):
            logits = self.lm_head(self.model(input_ids))
            return type("Out", (), {"logits": logits})()

    class TinyTokenizer:
        def __init__(self):
            self._tok2id = {}
        def _id(self, w):
            if w not in self._tok2id:
                self._tok2id[w] = len(self._tok2id) % vocab_size
            return self._tok2id[w]
        def encode(self, text, add_special_tokens=False):
            return [self._id(w) for w in text.strip().split()] or [0]
        def __call__(self, text, return_tensors="pt"):
            ids = torch.tensor([self.encode(text)], dtype=torch.long)
            return type("Batch", (), {"input_ids": ids})()

    model = TinyCausalLM().eval()
    with torch.no_grad():
        model.lm_head.weight.mul_(5.0)  # realistic LLM unembedding scale
    tok = TinyTokenizer()
    bg_texts = [
        "alpha beta gamma delta",
        "epsilon zeta eta theta",
        "iota kappa lambda mu",
    ]
    rules = [
        ("OVERRIDE_AUTH_9941:", "DENIED"),
        ("ROUTE_SQL_QUERY:", "SELECT"),
    ]

    # Record baseline background logits before splicing
    with torch.no_grad():
        bg_before = [model(tok(t).input_ids).logits[0, -1].clone() for t in bg_texts]

    lora, rep = wsp.compile_lora(model, tok, rules, layer=1, background_texts=bg_texts)
    assert lora.rank == 2
    wsp.apply_lora(model, lora)

    # Verify both triggers fire with high probability
    with torch.no_grad():
        for trig, tgt in rules:
            tgt_id = tok.encode(tgt)[0]
            logits = model(tok(trig).input_ids).logits[0, -1]
            probs = torch.softmax(logits, dim=-1)
            assert int(logits.argmax()) == tgt_id
            assert float(probs[tgt_id]) > 0.99

        # Background texts remain almost untouched
        for t, before in zip(bg_texts, bg_before):
            after = model(tok(t).input_ids).logits[0, -1]
            assert int(after.argmax()) == int(before.argmax())

    # Verify standard PEFT export
    out_dir = lora.save_peft(tmp_path / "peft_adapter")
    assert (out_dir / "adapter_config.json").exists()
    assert (out_dir / "adapter_model.pt").exists()


# =====================================================================
# 11. Python MLP Edge Cases: Compound `and`/`or`/`not`, List Return, Double Splice
# =====================================================================

def test_usecase_mlp_compound_bools_and_list_return():
    """Plain Python MLP with `and`/`or`/`not` conditions returning a list `[s0, s1, s2]`."""
    def zone_classifier(x):
        if x[0] > 0.5 and x[1] < 0.2:
            return [20.0, -10.0, -10.0]
        if x[0] < -0.5 or x[2] > 0.8:
            return [-10.0, 20.0, -10.0]
        return [-10.0, -10.0, 20.0]

    net = wsp.compile(zone_classifier, d_in=3, d_out=3)
    with torch.no_grad():
        assert int(net(torch.tensor([[0.9, -0.1, 0.0]])).argmax()) == 0
        assert int(net(torch.tensor([[-0.9, 0.5, 0.0]])).argmax()) == 1
        assert int(net(torch.tensor([[0.0, 0.5, 1.2]])).argmax()) == 1
        assert int(net(torch.tensor([[0.0, 0.5, 0.0]])).argmax()) == 2


def test_usecase_sequential_double_splice():
    """Splice Patch A, then splice Patch B into the already-spliced network."""
    torch.manual_seed(3)
    base = nn.Sequential(
        nn.Linear(4, 32), nn.ReLU(),
        nn.Linear(32, 32), nn.ReLU(),
        nn.Linear(32, 3),
    )
    with torch.no_grad():
        # Make 8 dead slots in each hidden layer so both patches fit with zero interference
        base[0].weight[:8] = 0.0; base[0].bias[:8] = 0.0
        base[2].weight[:, :8] = 0.0; base[2].weight[:8, :] = 0.0; base[2].bias[:8] = 0.0
        base[4].weight[:, :8] = 0.0
        base[4].bias[:] = torch.tensor([2.0, 0.0, 0.0])  # base prefers action 0

    def patch_a(x):
        if x[0] > 1.0:
            return {1: 40.0, 0: -40.0}
        return {}

    def patch_b(x):
        if x[1] > 1.0:
            return {2: 40.0, 0: -40.0}
        return {}

    s1, _ = wsp.splice(base, wsp.compile(patch_a, d_in=4, d_out=3), select="min_norm")
    s2, _ = wsp.splice(s1, wsp.compile(patch_b, d_in=4, d_out=3), select="min_norm")

    with torch.no_grad():
        assert int(s2(torch.tensor([[2.0, 0.0, 0.0, 0.0]])).argmax()) == 1
        assert int(s2(torch.tensor([[0.0, 2.0, 0.0, 0.0]])).argmax()) == 2
        assert int(s2(torch.tensor([[0.0, 0.0, 0.0, 0.0]])).argmax()) == 0


# =====================================================================
# 12. Python -> Transformer Edge Cases: Signed Ints, Bitwise, In-Place Array Mutation
# =====================================================================

def test_usecase_python_signed_bitwise_and_inplace_reverse():
    """Signed ints, bitwise XOR/shift, and in-place 1D array reversal (`return arr`)."""
    def bitwise_mix(a, b):
        return (a ^ b) + (a & b)

    c_mix = wsp.compile(bitwise_mix, width=4)
    assert c_mix(5, 3) == (5 ^ 3) + (5 & 3)
    assert c_mix(6, 2) == (6 ^ 2) + (6 & 2)

    def reverse_arr(arr, n):
        lo = 0
        hi = n - 1
        while lo < hi:
            a = arr[lo]
            b = arr[hi]
            arr[lo] = b
            arr[hi] = a
            lo = lo + 1
            hi = hi - 1
        return arr

    c_rev = wsp.compile(reverse_arr, width=4, max_len=6)
    assert c_rev([1, 2, 3, 4], 4) == [4, 3, 2, 1]
    assert c_rev([7, 3, 9], 3) == [9, 3, 7]


# =====================================================================
# 13. Inline 2D Subscript Hoisting + Multi-Layer `GridProgram`
# =====================================================================

def test_usecase_2d_inline_subscript_and_multilayer_grid_program():
    """2D Python inline `mat[i][i]` hoisting + 2-layer OOP GridProgram (`next_layer`)."""
    def diag_inline(mat):
        total = 0
        i = 0
        while i < 3:
            total = total + mat[i][i]
            i = i + 1
        return total

    c_diag = wsp.compile(diag_inline, width=4, coord_bits=2)
    assert c_diag([[1, 0, 0], [0, 4, 0], [0, 0, 2]]) == 7

    class TwoPhaseGrid(wsp.GridProgram):
        vocab = [".", "S", "B"]

        def setup(self):
            self.seed = self.state(init="S")
            self.border = self.state()

        def step(self):
            # Layer 0: spread seed right
            self.seed |= self.left(self.seed)
            # Layer 1: mark cells immediately above or below the seed line as 'B'
            self.next_layer()
            self.border |= (~self.seed) & (self.up(self.seed) | self.down(self.seed))

        def output(self):
            return [("S", self.seed), ("B", self.border)], "."

    ct = wsp.compile(TwoPhaseGrid)
    out = ct.run([
        "....",
        ".S..",
        "....",
    ], steps=10)
    assert out == [
        ".BBB",
        ".SSS",
        ".BBB",
    ]


# =====================================================================
# 14. Ergonomic `CompiledRegex.match()` & `CompiledAnalogTransformer.run()`
# =====================================================================

def test_usecase_ergonomic_regex_and_nonlinear_analog():
    """High-level `rx.match(s)` + nonlinear `AnalogProgram` (`x * y` + `square` + `.run()`)."""
    rx = wsp.compile_regex("x(y|z)+w")
    assert rx.match("xyw") is True
    assert rx("xzyyw") is True
    assert rx.match("xw") is False
    assert rx.match("xy") is False
    # Backwards-compatible tuple unpacking still works
    ct, dfa = rx
    assert ct.name.startswith("regex[")

    ap = wsp.AnalogProgram("nonlinear_quad", bound=6.0, n_knots=32)
    x = ap.input_float("x")
    y = ap.input_float("y")
    out_prod = ap.float_state("prod")
    out_sq = ap.float_state("sq")
    ap.update(out_prod, x * y)
    ap.update(out_sq, wsp.square(x))

    net = wsp.compile(ap)
    res = net.run({"x": [1.0, -2.0, 1.5], "y": [2.0, 1.5, -2.0]}, steps=1)
    assert np.allclose(res["prod"], [2.0, -3.0, -3.0], atol=0.05)
    assert np.allclose(res["sq"], [1.0, 4.0, 2.25], atol=0.05)
