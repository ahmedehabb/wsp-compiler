"""
PyTorch-style OOP interface (`ProgramModule`, `GridProgram`) for writing Looped Transformers.

Instead of manually managing string names, neighbor heads, and logit weights, subclass
`wsp.GridProgram` (or `wsp.ProgramModule` for 1D sequences) with three clean methods:
  - `setup(self)`  : declare `self.flag(...)` and `self.state(init=...)`
  - `step(self)`   : update states in-place (`self.reached |= self.is_open & self.any_neighbor(self.reached)`)
  - `output(self)` : return priority cases `([("S", self.reached), (".", self.is_open)], "#")`

Compiles directly to the exact same formally verified `CompiledTransformer` via `wsp.compile(MyProgram)`.
"""

from __future__ import annotations
from typing import List, Optional, Sequence, Tuple, Union
from .ir import Program, BitRef, Expr


class _PendingFlag:
    def __init__(self, chars: Sequence[str]):
        self.chars = list(chars)


class _PendingState:
    def __init__(self, init_chars: Sequence[str]):
        self.init_chars = list(init_chars)


class ProgramModule:
    """Base OOP class for declarative Looped Transformer programs (1D or 2D)."""

    vocab: List[str] = []
    geometry: str = "1d"
    max_grid_size: int = 16

    def __init__(self, max_grid_size: Optional[int] = None):
        object.__setattr__(self, "_building_step", False)
        object.__setattr__(self, "_state_refs", {})
        gsize = max_grid_size if max_grid_size is not None else self.max_grid_size
        prog = Program(
            name=self.__class__.__name__.lower(),
            vocab=list(self.vocab),
            geometry=self.geometry,
            max_grid_size=gsize,
        )
        object.__setattr__(self, "_prog", prog)

    # --- Declarative helpers used inside setup() ---
    def flag(self, *chars: str) -> _PendingFlag:
        """Declare a read-only binary input flag that is 1 on any of `chars`."""
        return _PendingFlag(chars)

    def state(self, init: Union[str, Sequence[str]] = ()) -> _PendingState:
        """Declare a mutable binary state channel initialized to 1 on `init` char(s)."""
        chars = [init] if isinstance(init, str) else list(init)
        return _PendingState(chars)

    # --- Spatial / attention / multi-layer helpers used inside step() ---
    def next_layer(self) -> None:
        """Advance to the next Transformer layer inside the repeated loop block."""
        self._prog.next_layer()

    def any_neighbor(self, field: Union[str, BitRef]) -> Expr:
        """True iff any 4-connected neighbor (2D) or adjacent neighbor (1D) has `field == 1`."""
        if self.geometry == "2d":
            return self._prog.any_neighbor_2d(field)
        return self.left(field) | self.right(field)

    def neighbor(self, dr: int, dc: int, field: Union[str, BitRef]) -> Expr:
        """Read `field` from 2D offset `(r + dr, c + dc)`."""
        fname = field.name if isinstance(field, BitRef) else field
        h = self._prog.read_offset_2d(f"off_{dr}_{dc}_{fname}", dr, dc, [fname])
        return h[fname]

    def offset(self, delta: int, field: Union[str, BitRef]) -> Expr:
        """Read `field` from 1D sequence offset `pos + delta`."""
        fname = field.name if isinstance(field, BitRef) else field
        h = self._prog.read_offset_1d(f"off1d_{delta}_{fname}", delta, [fname])
        return h[fname]

    def left(self, field: Union[str, BitRef]) -> Expr:
        """Read `field` from left neighbor (`pos - 1` in 1D, `(r, c - 1)` in 2D)."""
        if self._prog.geometry == "2d":
            return self.neighbor(0, -1, field)
        return self.offset(-1, field)

    def right(self, field: Union[str, BitRef]) -> Expr:
        """Read `field` from right neighbor (`pos + 1` in 1D, `(r, c + 1)` in 2D)."""
        if self._prog.geometry == "2d":
            return self.neighbor(0, +1, field)
        return self.offset(+1, field)

    def up(self, field: Union[str, BitRef]) -> Expr:
        """Read `field` from 2D upper neighbor `(r - 1, c)`."""
        return self.neighbor(-1, 0, field)

    def down(self, field: Union[str, BitRef]) -> Expr:
        """Read `field` from 2D lower neighbor `(r + 1, c)`."""
        return self.neighbor(+1, 0, field)

    def any_in_row(self, field: Union[str, BitRef]) -> Expr:
        """True iff any cell in the same 2D row has `field == 1`."""
        fname = field.name if isinstance(field, BitRef) else field
        return self._prog.read_group_2d(f"row_{fname}", "row", [fname])[fname]

    def any_in_col(self, field: Union[str, BitRef]) -> Expr:
        """True iff any cell in the same 2D column has `field == 1`."""
        fname = field.name if isinstance(field, BitRef) else field
        return self._prog.read_group_2d(f"col_{fname}", "col", [fname])[fname]

    def any_in_box3(self, field: Union[str, BitRef]) -> Expr:
        """True iff any cell in the same 3x3 box (e.g., Sudoku) has `field == 1`."""
        fname = field.name if isinstance(field, BitRef) else field
        return self._prog.read_group_2d(f"box3_{fname}", "box3", [fname])[fname]

    def read_match(self, head_name: str, query_bits, key_bits, fields):
        """Content-addressed attention head matching `query_bits == key_bits` (graphs, RAM, CPU)."""
        return self._prog.read_match(head_name, query_bits, key_bits, fields)

    # --- Intercept attribute assignment so setup() registers names and step() emits updates ---
    def __setattr__(self, name: str, value):
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return
        prog: Program = object.__getattribute__(self, "_prog")
        state_refs = object.__getattribute__(self, "_state_refs")
        in_step = object.__getattribute__(self, "_building_step")

        if isinstance(value, _PendingFlag):
            ref = prog.input_flag(name, value.chars)
            object.__setattr__(self, name, ref)
            return
        if isinstance(value, _PendingState):
            ref = prog.state(name, init_chars=value.init_chars)
            state_refs[name] = ref
            object.__setattr__(self, name, ref)
            return
        if in_step and name in state_refs and isinstance(value, Expr):
            prog.update(state_refs[name], value)
            return
        object.__setattr__(self, name, value)

    # --- User override hooks ---
    def setup(self) -> None:
        raise NotImplementedError("Subclasses must implement `setup(self)`.")

    def step(self) -> None:
        raise NotImplementedError("Subclasses must implement `step(self)`.")

    def output(self) -> Tuple[Sequence[Tuple[str, Union[str, BitRef]]], Optional[str]]:
        raise NotImplementedError("Subclasses must implement `output(self)`.")

    def to_program(self) -> Program:
        """Lower this OOP module into a `Program` IR ready for `wsp.compile()`."""
        self.setup()
        object.__setattr__(self, "_building_step", True)
        try:
            self.step()
        finally:
            object.__setattr__(self, "_building_step", False)
        out = self.output()
        if out is not None:
            cases, default = out
            self._prog.readout_cases(cases, default=default)
        return self._prog


class GridProgram(ProgramModule):
    """PyTorch-style OOP base class for 2D grid Looped Transformers."""

    geometry: str = "2d"
