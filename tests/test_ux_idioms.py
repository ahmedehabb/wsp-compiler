"""End-user UX tests for idiomatic Python syntax and OOP GridProgram helpers."""

import wsp_compiler as wsp


def _pow2_and_minmax(a, b):
    mid = (a + b) // 2
    hi = max(a, b)
    lo = min(a, b)
    if 2 <= mid <= 6 and (hi % 2) == 1:
        a, b = b, a
        return a
    return lo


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


def test_scalar_idioms_floordiv_mod_minmax_chain_swap():
    c = wsp.compile(_pow2_and_minmax, width=4)
    for a in (1, 3, 5, 7):
        for b in (0, 2, 4, 6):
            assert c(a, b) == _pow2_and_minmax(a, b)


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


def test_grid_program_callable_and_new_helpers():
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
    # Directly callable via ct(grid), matching ct.run(grid)
    assert ct(grid) == ct.run(grid) == ["####", "#SS#", "#SS#", "####"]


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


def test_compile_imperative_program_dispatch():
    imp = wsp.ImperativeProgram("inc", width=4, registers=["x"], output_reg="x")
    imp.assign("x", lambda r: r["x"] + wsp.IntExpr.const(1, 4))
    imp.halt()
    vocab = [str(i) for i in range(16)]
    ct = wsp.compile(imp, vocab=vocab, init_fns={"x": int})
    assert ct.name == "inc"
