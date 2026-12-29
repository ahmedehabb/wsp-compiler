"""End-user UX tests for idiomatic Python syntax, MLP idioms, OOP GridProgram, and save/load."""

import torch
import torch.nn as nn
import wsp_compiler as wsp


def _pow2_and_minmax(a, b):
    mid = (a + b) // 2
    hi = max(a, b)
    lo = min(a, b)
    if 2 <= mid <= 6 and (hi % 2) == 1:
        a, b = b, a
        return a
    return lo


def _break_continue_step_mul(n):
    acc = 0
    for i in range(0, 8, 2):
        if i == 2:
            continue
        if i >= n:
            break
        acc += i
    return acc


def _const_mul_fn(x):
    return 3 * x


def _signed_abs_and_mul(x):
    a = abs(x)
    return 2 * a + 1


def _idiomatic_reverse(arr):
    n = len(arr)
    i = 0
    j = n - 1
    while i < j:
        arr[i], arr[j] = arr[j], arr[i]
        i += 1
        j -= 1
    return arr


def _idiomatic_binary_search(arr, target):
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


def _array_break_continue(arr):
    total = 0
    for i in range(len(arr)):
        v = arr[i]
        if v == 0:
            continue
        if v == 7:
            break
        total += v
    return total


def _mlp_idioms(x):
    score = 1.0 if 0.2 < x[0] < 0.8 else -1.0
    score += max(0.0, x[1], 2.0 * x[2])
    bonus = sum([x[0], x[1]])
    if x[0] > 5.0:
        pass
    return {0: score, 1: bonus}


def test_scalar_idioms_floordiv_mod_minmax_chain_swap():
    c = wsp.compile(_pow2_and_minmax, width=4)
    for a in (1, 3, 5, 7):
        for b in (0, 2, 4, 6):
            assert c(a, b) == _pow2_and_minmax(a, b)


def test_scalar_break_continue_range_step_and_const_mul():
    c = wsp.compile(_break_continue_step_mul, width=4)
    for n in (0, 2, 4, 6, 8):
        assert c(n) == _break_continue_step_mul(n)
    c_mul = wsp.compile(_const_mul_fn, width=4)
    for x in (0, 1, 2, 3, 4, 5):
        assert c_mul(x) == 3 * x


def test_scalar_signed_abs_and_mul():
    c = wsp.compile(_signed_abs_and_mul, width=4, signed=True)
    for x in (-3, -2, 0, 1, 3):
        assert c(x) == _signed_abs_and_mul(x)


def test_array_idioms_len_assign_and_tuple_swap():
    c_rev = wsp.compile(_idiomatic_reverse, width=4, max_len=8)
    assert c_rev([1, 4, 7, 2, 9]) == [9, 2, 7, 4, 1]
    assert c_rev([3, 8]) == [8, 3]


def test_array_idiomatic_binary_search_with_len_and_floordiv():
    c_bs = wsp.compile(_idiomatic_binary_search, width=4, max_len=10)
    arr = [1, 3, 5, 7, 9, 11]
    assert c_bs(arr, 7) == 3
    assert c_bs(arr, 1) == 0
    assert c_bs(arr, 8) == 15


def test_array_break_and_continue():
    c_bc = wsp.compile(_array_break_continue, width=4, max_len=8)
    assert c_bc([2, 0, 3, 7, 5]) == 5
    assert c_bc([0, 1, 2, 3]) == 6


def test_mlp_ternary_chained_compare_augassign_multi_max_and_list_sum():
    mlp = wsp.compile(_mlp_idioms)
    for vec in ([0.5, 1.0, 0.2], [0.1, 0.2, 0.9], [0.9, -0.5, 0.1]):
        got = mlp(torch.tensor([vec], dtype=torch.float32))[0].tolist()
        exp = _mlp_idioms(vec)
        assert abs(got[0] - exp[0]) < 1e-2
        assert abs(got[1] - exp[1]) < 1e-2


def test_grid_program_callable_to_pytorch_and_save_load(tmp_path):
    class CallableFlood(wsp.GridProgram):
        vocab = ["#", ".", "S"]

        def setup(self):
            self.is_open = self.flag(".", "S")
            self.reached = self.state(init="S")

        def step(self):
            D, U, L, R = self.neighbors_4([self.reached])
            self.reached |= self.is_open & (D.reached | U.reached | L.reached | R.reached)

        def output(self):
            return [("S", self.reached), (".", self.is_open)], "#"

    ct = wsp.compile(CallableFlood)
    grid = ["####", "#S.#", "#..#", "####"]
    expected = ["####", "#SS#", "#SS#", "####"]
    assert ct(grid) == ct.run(grid) == expected

    # Pure PyTorch nn.Module export
    mod = ct.to_pytorch()
    assert isinstance(mod, nn.Module)

    # Disk save/load round-trip
    save_path = str(tmp_path / "flood.pt")
    ct.save(save_path)
    reloaded = wsp.CompiledTransformer.load(save_path)
    assert reloaded(grid) == expected


def test_grid_program_global_any_and_int_state():
    class GlobalAlert(wsp.GridProgram):
        vocab = [".", "X", "!"]

        def setup(self):
            self.has_x = self.flag("X")
            self.alert = self.state(init="X")
            self.cnt = self.int_state(width=2)

        def step(self):
            g = self.global_any("gx", self.alert)
            self.alert |= g.alert
            self.cnt = wsp.IntMux(self.alert, wsp.IntExpr.const(1, 2), self.cnt)

        def output(self):
            return [("!", self.alert)], "."

    ct = wsp.compile(GlobalAlert)
    assert ct(["...", ".X.", "..."]) == ["!!!", "!!!", "!!!"]
    assert ct(["...", "...", "..."]) == ["...", "...", "..."]


def _add_sub_8bit(a, b):
    s = a + b
    d = s - 17
    return d


def test_wide_8bit_add_and_sub_compiles_fast():
    """O(width) Threshold add/sub eliminates exponential 2^n compile blowup on 8-bit ints."""
    import time
    t0 = time.perf_counter()
    c = wsp.compile(_add_sub_8bit, width=8, input_domain=[(50, 40), (100, 120), (200, 50)])
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0, f"8-bit compile took too long: {elapsed:.2f}s"
    assert c(50, 40) == 73
    assert c(100, 120) == 203
    assert c(200, 50) == 233


def test_analog_program_vec_state_auto_layers_and_pack_tokens():
    """High-level FloatVec + auto_layers=True + pack_tokens needs ZERO manual next_layer()."""
    ap = wsp.AnalogProgram("vec_auto", bound=8.0, n_knots=16, auto_layers=True)
    x = ap.input_vec("x", 2)
    w = ap.vec_state("w", 2)
    z = ap.vec_state("z", 2)
    a = ap.vec_state("a", 2)
    out = ap.float_state("out")

    ap.update(z, w * x)          # Layer 0
    ap.update(a, wsp.relu(z))    # Auto-advances to Layer 1 because `z` was written in Layer 0!
    ap.update(out, a @ w)        # Auto-advances to Layer 2 because `a` was written in Layer 1!

    assert len(ap.layers) == 3
    spec = wsp.compile(ap)
    h0 = ap.pack_tokens([{"x": [2.0, -3.0], "w": [1.5, 2.0]}])
    h = wsp.run_analog_compiled(spec, h0, num_loops=1)
    # z = [3.0, -6.0], a = relu(z) = [3.0, 0.0], out = a @ w = 3.0 * 1.5 = 4.5
    assert abs(h[0, spec["slots"]["out"]] - 4.5) < 0.05


def test_select_helper_binary_and_int():
    class PriorityMux(wsp.GridProgram):
        vocab = ["A", "B", "."]

        def setup(self):
            self.is_a = self.flag("A")
            self.is_b = self.flag("B")
            self.out_a = self.state()

        def step(self):
            self.out_a = wsp.select([(self.is_a, 1), (self.is_b, 0)], default=self.out_a)

        def output(self):
            return [("A", self.out_a)], "."

    ct = wsp.compile(PriorityMux)
    assert ct(["AB.", ".BA"]) == ["A..", "..A"]


def test_compile_imperative_program_dispatch():
    imp = wsp.ImperativeProgram("inc", width=4, registers=["x"], output_reg="x")
    imp.assign("x", lambda r: r["x"] + wsp.IntExpr.const(1, 4))
    imp.halt()
    vocab = [str(i) for i in range(16)]
    ct = wsp.compile(imp, vocab=vocab, init_fns={"x": int})
    assert ct.name == "inc"
