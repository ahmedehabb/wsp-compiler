import pytest
import torch

import wsp_compiler as wsp


def test_python_scalar_domain_and_recursion_limits_are_validated():
    def add(a, b):
        return a + b

    c_add = wsp.compile(add, width=3)
    assert c_add(3, 4) == 7
    with pytest.raises(ValueError, match="unsigned 3-bit range"):
        c_add(8, 0)

    def add_three(a, b, c):
        return a + b + c

    c_add_three = wsp.compile(
        add_three,
        width=3,
        input_domain=[(0, 0, 0), (1, 2, 3)],
    )
    with pytest.raises(ValueError, match="outside the compiled input_domain"):
        c_add_three(0, 0, 1)

    def recur(n):
        if n == 0:
            return 0
        return recur(n - 1)

    with pytest.raises(ValueError, match="max_depth must be a positive integer"):
        wsp.compile(recur, max_depth=0)
    with pytest.raises(ValueError, match="memo_size"):
        wsp.compile(recur, width=2, memoize=True, memo_size=5)


def test_python_array_capacity_value_range_and_signed_results():
    def first(arr, target):
        return arr[0]

    c_first = wsp.compile(first, width=4, max_len=4)
    assert c_first([7, 9, 10], 3) == 7
    with pytest.raises(ValueError, match="grid positions"):
        c_first([1, 2, 3, 4], 0)
    with pytest.raises(ValueError, match=r"arr\[0\].*unsigned 4-bit range"):
        c_first([16], 0)
    with pytest.raises(ValueError, match="positional-address capacity"):
        wsp.compile(first, width=2, max_len=5)
    with pytest.raises(ValueError, match="sequence length"):
        c_first.runtime(torch.tensor([[0, 0, 0, 0, 0]]), num_loops=1)
    with pytest.raises(ValueError, match="input token IDs must be in range"):
        c_first.runtime(torch.tensor([[len(c_first.compiled.vocab)]]), num_loops=1)
    with pytest.raises(ValueError, match="expect input shape"):
        c_first.runtime(torch.tensor([[[0]]]), num_loops=1)

    def identity(arr):
        return arr

    c_identity = wsp.compile(identity, width=4, max_len=4, signed=True)
    assert c_identity([-1, 3]) == [-1, 3]


def test_python_2d_shape_and_value_ranges_are_validated():
    def identity(grid):
        first = grid[0][0]
        return grid

    c_identity = wsp.compile(identity, width=3, coord_bits=2)
    assert c_identity([[1, 2], [3, 4]]) == [[1, 2], [3, 4]]
    with pytest.raises(ValueError, match="coordinate capacity"):
        c_identity([[0] * 5 for _ in range(2)])
    with pytest.raises(ValueError, match="unsigned 3-bit range"):
        c_identity([[8]])
    with pytest.raises(ValueError, match="coord_bits"):
        wsp.compile(identity, width=2, coord_bits=3)
    with pytest.raises(ValueError, match="grid shape"):
        c_identity.runtime(torch.zeros((1, 5, 1), dtype=torch.long), num_loops=1)
    with pytest.raises(ValueError, match="expect input shape"):
        c_identity.runtime(torch.zeros((1, 4), dtype=torch.long), num_loops=1)


def test_regex_max_len_is_validated():
    short_rx = wsp.compile_regex("a", max_len=2)
    assert short_rx.match("a") is True
    with pytest.raises(ValueError, match="compiled max_len=2"):
        short_rx.match("aaa")
    with pytest.raises(ValueError, match="max_len must be a positive integer"):
        wsp.compile_regex("a", max_len=0)
