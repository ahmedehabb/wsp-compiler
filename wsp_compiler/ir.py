"""
Declarative Intermediate Representation (IR) for Looped Weight-Space Programming.

Users (or small LLMs) write clean, high-level parallel per-token algorithms:
  - Named binary/one-hot registers (input flags + mutable state)
  - Declarative attention reads (2D grid offsets, general key-value match, etc.)
  - Boolean / threshold update expressions (&, |, ~, ^, Mux, Threshold)
  - Declarative output readout rules

No manual hidden-dimension indices, no manual Q/K/V math, no manual ReLU biases.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union
from ._validation import validate_positive_int


# ---------------------------------------------------------------------------
# Expression AST (binary-valued expressions in {0, 1})
# ---------------------------------------------------------------------------

class Expr:
    """Base class for boolean / threshold expressions over token registers."""

    def __and__(self, other: ExprLike) -> Expr:
        return AndExpr(self, _as_expr(other))

    def __rand__(self, other: ExprLike) -> Expr:
        return AndExpr(_as_expr(other), self)

    def __or__(self, other: ExprLike) -> Expr:
        return OrExpr(self, _as_expr(other))

    def __ror__(self, other: ExprLike) -> Expr:
        return OrExpr(_as_expr(other), self)

    def __xor__(self, other: ExprLike) -> Expr:
        o = _as_expr(other)
        return (self & ~o) | (~self & o)

    def __invert__(self) -> Expr:
        return NotExpr(self)


ExprLike = Union[Expr, int, bool]


def _as_expr(x: ExprLike) -> Expr:
    if isinstance(x, Expr):
        return x
    if isinstance(x, (bool, int)):
        return Const(1 if x else 0)
    raise TypeError(f"Expected Expr, bool, or int, got {type(x)}")


@dataclass(frozen=True)
class Const(Expr):
    value: int  # 0 or 1

    def __post_init__(self):
        if self.value not in (0, 1):
            raise ValueError(f"Const must be 0 or 1, got {self.value}")


@dataclass(frozen=True)
class BitRef(Expr):
    """Reference to a single binary slot (input flag, state register, or read buffer)."""
    name: str


@dataclass(frozen=True)
class NotExpr(Expr):
    child: Expr


@dataclass(frozen=True)
class AndExpr(Expr):
    left: Expr
    right: Expr


@dataclass(frozen=True)
class OrExpr(Expr):
    left: Expr
    right: Expr


@dataclass(frozen=True)
class DisjointOrExpr(Expr):
    """Logical OR over provably mutually-exclusive expressions (compiles in O(K) as direct sum!)."""
    children: Tuple[Expr, ...]


def DisjointOr(*exprs: ExprLike) -> Expr:
    items = tuple(_as_expr(e) for e in exprs)
    if not items:
        return Const(0)
    if len(items) == 1:
        return items[0]
    return DisjointOrExpr(items)


@dataclass(frozen=True)
class Threshold(Expr):
    """
    Integer linear threshold gate: sum_i (weight_i * expr_i) >= threshold.
    Every expr_i must be a BitRef (or negated BitRef).
    Supports general k-of-n counting (e.g. Conway's Game of Life, majority, etc.).
    """
    terms: Tuple[Tuple[Expr, int], ...]
    min_sum: int

    @staticmethod
    def at_least(exprs: Sequence[Expr], k: int) -> "Threshold":
        return Threshold(tuple((_as_expr(e), 1) for e in exprs), k)

    @staticmethod
    def at_most(exprs: Sequence[Expr], k: int) -> "Threshold":
        # sum(e_i) <= k  <=>  sum(-e_i) >= -k
        return Threshold(tuple((_as_expr(e), -1) for e in exprs), -k)

    @staticmethod
    def exact(exprs: Sequence[Expr], k: int) -> Expr:
        return Threshold.at_least(exprs, k) & Threshold.at_most(exprs, k)


def AnyOf(*exprs: ExprLike) -> Expr:
    """Logical OR over a sequence of expressions."""
    items = [_as_expr(e) for e in exprs]
    if not items:
        return Const(0)
    acc = items[0]
    for e in items[1:]:
        acc = acc | e
    return acc


def AllOf(*exprs: ExprLike) -> Expr:
    """Logical AND over a sequence of expressions."""
    items = [_as_expr(e) for e in exprs]
    if not items:
        return Const(1)
    acc = items[0]
    for e in items[1:]:
        acc = acc & e
    return acc


def Mux(cond: ExprLike, if_true: ExprLike, if_false: ExprLike) -> Expr:
    """Ternary conditional: cond ? if_true : if_false."""
    c = _as_expr(cond)
    return (c & _as_expr(if_true)) | (~c & _as_expr(if_false))


# ---------------------------------------------------------------------------
# Attention Read Specifications
# ---------------------------------------------------------------------------

@dataclass
class Offset2DRead:
    """Attention head that reads `fields` from the 2D grid neighbor at (r + dr, c + dc)."""
    head_name: str
    dr: int
    dc: int
    fields: List[str]  # names of binary slots to copy from the neighbor


@dataclass
class Offset1DRead:
    """Attention head that reads `fields` from the 1D sequence neighbor at (pos + delta)."""
    head_name: str
    delta: int
    fields: List[str]


@dataclass
class GroupAnyRead:
    """
    Attention head that checks if ANY token in the same group (`row`, `col`, `box3`,
    or a custom group channel) has `flag == 1`, and copies `fields` (defaults to `[flag]`).
    Returns exact 1.0 if any token in the group has flag==1, else exact 0.0 (via NULL).
    """
    head_name: str
    group_name: str
    flag: str
    fields: List[str]


@dataclass
class GlobalAnyRead:
    """
    Attention head that checks if ANY token globally has `flag == 1`, and copies `fields`
    (defaults to `[flag]`). Returns exact 1.0 (and copies fields if unique) or 0.0 (via NULL).
    """
    head_name: str
    flag: str
    fields: List[str]


@dataclass
class ContentMatchRead:
    """
    Content-addressed key-value lookup: finds the token whose `key_bits` exactly equal
    the querying token's `query_bits` (Hamming distance 0), and copies `fields` (or 0 via NULL).
    """
    head_name: str
    query_bits: List[str]
    key_bits: List[str]
    fields: List[str]


@dataclass
class FirstMatchRead:
    """
    Exact argmin-position attention head: finds the FIRST token (smallest position index)
    whose `flag == 1`, and copies `fields` (defaults to `[flag]`). Returns 0 (via NULL)
    if no token has `flag == 1`.
    Unlocks Tower of Hanoi (smallest movable disk), Sudoku/SAT branching (first open cell/var).
    """
    head_name: str
    flag: str
    fields: List[str]


@dataclass
class ArgMinRead:
    """
    Dynamic argmin attention head: among all tokens with `flag == 1`, attends to the token
    with the MINIMUM unsigned integer value in `score_bits` (LSB-first), breaking ties by
    smallest position, and copies `fields` (0 via NULL if no token has `flag == 1`).
    """
    head_name: str
    flag: str
    score_bits: List[str]
    fields: List[str]


@dataclass
class GroupBitsAnyRead:
    """
    Fully general group reduction over arbitrary binary `group_bits` (zero hardcoded geometry!):
    checks if ANY token with matching `group_bits` has `flag == 1`, and copies `fields`.
    Works for arbitrary graph partitions, 3-SAT clauses/variables, Sudoku boxes, etc.
    """
    head_name: str
    group_bits: List[str]
    flag: str
    fields: List[str]


@dataclass
class LayerSpec:
    """One standard (Multi-Head Attention + 1-Layer ReLU MLP) layer inside the looped block."""
    reads_2d: List[Offset2DRead] = field(default_factory=list)
    reads_1d: List[Offset1DRead] = field(default_factory=list)
    reads_group: List[GroupAnyRead] = field(default_factory=list)
    reads_group_bits: List[GroupBitsAnyRead] = field(default_factory=list)
    reads_global: List[GlobalAnyRead] = field(default_factory=list)
    reads_match: List[ContentMatchRead] = field(default_factory=list)
    reads_first: List[FirstMatchRead] = field(default_factory=list)
    reads_argmin: List[ArgMinRead] = field(default_factory=list)
    buffer_names: List[str] = field(default_factory=list)
    updates: Dict[str, Expr] = field(default_factory=dict)


class ReadHandle:
    """Ergonomic accessor returned by prog.read_offset_2d(...) or prog.read_offset_1d(...)."""

    def __init__(self, head_name: str, field_map: Dict[str, BitRef]):
        self._head_name = head_name
        self._field_map = field_map

    def __getitem__(self, field_name: str) -> BitRef:
        if field_name not in self._field_map:
            raise KeyError(
                f"Field '{field_name}' was not requested in head '{self._head_name}'. "
                f"Available: {list(self._field_map.keys())}"
            )
        return self._field_map[field_name]

    def __getattr__(self, field_name: str) -> BitRef:
        if field_name.startswith("_"):
            raise AttributeError(field_name)
        return self[field_name]


# ---------------------------------------------------------------------------
# Program Container
# ---------------------------------------------------------------------------

class Program:
    """
    Declarative specification of a Looped Transformer algorithm.

    Example:
        prog = Program(name="maze_bfs", geometry="2d", vocab=["#", " ", "S", "G", "o"])
        is_wall = prog.input_flag("wall", chars=["#"])
        ...
    """

    def __init__(
        self,
        name: str,
        vocab: Sequence[str],
        geometry: str = "2d",  # "2d" or "1d"
        max_grid_size: int = 128,
        attn_margin: float = 100.0,
    ):
        if geometry not in ("1d", "2d"):
            raise ValueError(f"Unsupported geometry: {geometry}")
        max_grid_size = validate_positive_int(max_grid_size, "max_grid_size")
        self.name = name
        self.vocab = list(vocab)
        self.char_to_id = {ch: i for i, ch in enumerate(self.vocab)}
        self.geometry = geometry
        self.max_grid_size = max_grid_size
        self.attn_margin = attn_margin

        # Named binary registers
        self.input_flags: Dict[str, List[int]] = {}        # name -> list of vocab ids where flag=1
        self.state_inits: Dict[str, List[int]] = {}        # name -> list of vocab ids where init=1
        self.state_order: List[str] = []                   # deterministic order of mutable state regs
        self.layers: List[LayerSpec] = [LayerSpec()]       # 1 or more stacked layers inside the loop
        self.used_groups: List[str] = []                   # e.g. ["row", "col", "box3"]
        self.pos_bit_width: int = 0                        # optional binary pos bits in 1D emb_pos
        self.pos_bit_width_2d: int = 0                     # optional binary (r, c) bits in 2D emb_row/col
        self.buffer_names: List[str] = []                  # all buffer names across layers
        self.readout_rules: Dict[int, Tuple[float, List[Tuple[str, float]]]] = {}
        self.readout_default_scores: Dict[int, float] = {}

    @property
    def _cur(self) -> LayerSpec:
        return self.layers[-1]

    @property
    def updates(self) -> Dict[str, Expr]:
        """Backwards-compatible accessor for layer 0 updates."""
        return self.layers[0].updates

    def next_layer(self) -> int:
        """Start a new sequential (Attention + MLP) layer inside the repeated loop block."""
        self.layers.append(LayerSpec())
        return len(self.layers) - 1

    def enable_pos_bits(self, width: int = 4) -> List[BitRef]:
        """Expose binary positional address bits (__pos_b0 .. __pos_b{w-1}) from 1D emb_pos."""
        if self.geometry != "1d":
            raise ValueError("enable_pos_bits requires geometry='1d'")
        width = validate_positive_int(width, "width")
        self.pos_bit_width = max(self.pos_bit_width, width)
        return [BitRef(f"__pos_b{b}") for b in range(width)]

    def enable_pos_bits_2d(self, width: int = 3) -> Tuple[List[BitRef], List[BitRef]]:
        """Expose binary 2D coordinate bits (__r_b0.., __c_b0..) from 2D emb_row / emb_col."""
        if self.geometry != "2d":
            raise ValueError("enable_pos_bits_2d requires geometry='2d'")
        width = validate_positive_int(width, "width")
        self.pos_bit_width_2d = max(self.pos_bit_width_2d, width)
        return (
            [BitRef(f"__r_b{b}") for b in range(width)],
            [BitRef(f"__c_b{b}") for b in range(width)],
        )

    def input_flag(self, name: str, chars: Sequence[str]) -> BitRef:
        """Declare a fixed read-only input flag initialized to 1 for tokens in `chars`."""
        if name in self.input_flags or name in self.state_inits:
            raise ValueError(f"Duplicate register name: {name}")
        ids = [self.char_to_id[c] for c in chars]
        self.input_flags[name] = ids
        return BitRef(name)

    def state(self, name: str, init_chars: Sequence[str] = ()) -> BitRef:
        """Declare a mutable binary state register (updated every loop)."""
        if name in self.input_flags or name in self.state_inits:
            raise ValueError(f"Duplicate register name: {name}")
        ids = [self.char_to_id[c] for c in init_chars]
        self.state_inits[name] = ids
        self.state_order.append(name)
        return BitRef(name)

    def read_offset_2d(
        self, head_name: str, dr: int, dc: int, fields: Sequence[Union[str, BitRef]]
    ) -> ReadHandle:
        """Declare an attention head reading `fields` from neighbor (r + dr, c + dc)."""
        if self.geometry != "2d":
            raise ValueError("read_offset_2d requires geometry='2d'")
        field_names, handle = self._register_read_fields(head_name, fields)
        self._cur.reads_2d.append(Offset2DRead(head_name, dr, dc, field_names))
        return handle

    def readout_cases(
        self,
        cases: Sequence[Tuple[str, Union[str, BitRef]]],
        default: Optional[str] = None,
    ) -> None:
        """
        Priority if/elif/else readout without manual logit weights!
        Example: `prog.readout_cases([("S", reached), (".", is_open)], default="#")`
        outputs "S" if `reached == 1`, else "." if `is_open == 1`, else "#".
        """
        m = len(cases)
        if default is not None:
            self.readout(default, bias=0.5, weights={})
        for rank, (char, bit) in enumerate(cases):
            score = 2.0 * float(m - rank)
            self.readout(char, bias=0.0, weights={bit: score})

    def any_neighbor_2d(self, field: Union[str, BitRef], prefix: str = "nbr") -> Expr:
        """Convenience helper: True iff any 4-connected neighbor (Down, Up, Left, Right) has `field == 1`."""
        fname = field.name if isinstance(field, BitRef) else field
        D = self.read_offset_2d(f"{prefix}_D_{fname}", +1,  0, [fname])
        U = self.read_offset_2d(f"{prefix}_U_{fname}", -1,  0, [fname])
        L = self.read_offset_2d(f"{prefix}_L_{fname}",  0, -1, [fname])
        R = self.read_offset_2d(f"{prefix}_R_{fname}",  0, +1, [fname])
        return D[fname] | U[fname] | L[fname] | R[fname]

    def read_offset_1d(
        self, head_name: str, delta: int, fields: Sequence[Union[str, BitRef]]
    ) -> ReadHandle:
        """Declare an attention head reading `fields` from sequence neighbor (pos + delta)."""
        if self.geometry != "1d":
            raise ValueError("read_offset_1d requires geometry='1d'")
        field_names, handle = self._register_read_fields(head_name, fields)
        self._cur.reads_1d.append(Offset1DRead(head_name, delta, field_names))
        return handle

    def _register_read_fields(self, head_name: str, fields: Sequence[Union[str, BitRef]]) -> Tuple[List[str], ReadHandle]:
        field_names = [f.name if isinstance(f, BitRef) else f for f in fields]
        builtin_pos = {"__pos_r", "__pos_c", "__pos"}
        for fn in field_names:
            if fn not in self.input_flags and fn not in self.state_inits and fn not in builtin_pos:
                raise ValueError(f"Unknown field '{fn}' in read head '{head_name}'")
        fmap = {}
        for fn in field_names:
            bname = f"{head_name}.{fn}"
            if bname not in self.buffer_names:
                self.buffer_names.append(bname)
            self._cur.buffer_names.append(bname)
            fmap[fn] = BitRef(bname)
        return field_names, ReadHandle(head_name, fmap)

    def read_any_in_group(
        self,
        head_name: str,
        group: str,
        flag: Union[str, BitRef],
        fields: Optional[Sequence[Union[str, BitRef]]] = None,
    ) -> ReadHandle:
        """
        Check if ANY token in the same group (`row`, `col`, `box3` for 2d grids) has `flag == 1`.
        Defaults to reading `[flag]`, returning exact 1.0 if any token matches else 0.0.
        """
        if self.geometry != "2d" or group not in ("row", "col", "box3"):
            raise ValueError(f"Supported built-in 2d groups: 'row', 'col', 'box3' (got {group!r})")
        flag_name = flag.name if isinstance(flag, BitRef) else flag
        if flag_name not in self.input_flags and flag_name not in self.state_inits:
            raise ValueError(f"Unknown flag '{flag_name}' in read_any_in_group('{head_name}')")
        if group not in self.used_groups:
            self.used_groups.append(group)
        req_fields = [flag_name] if fields is None else list(fields)
        field_names, handle = self._register_read_fields(head_name, req_fields)
        self._cur.reads_group.append(GroupAnyRead(head_name, group, flag_name, field_names))
        return handle

    def read_global_any(
        self,
        head_name: str,
        flag: Union[str, BitRef],
        fields: Optional[Sequence[Union[str, BitRef]]] = None,
    ) -> ReadHandle:
        """
        Global reduction / broadcast: checks if ANY token anywhere has `flag == 1`,
        and copies `fields` (defaults to `[flag]`).
        """
        flag_name = flag.name if isinstance(flag, BitRef) else flag
        if flag_name not in self.input_flags and flag_name not in self.state_inits:
            raise ValueError(f"Unknown flag '{flag_name}' in read_global_any('{head_name}')")
        req_fields = [flag_name] if fields is None else list(fields)
        field_names, handle = self._register_read_fields(head_name, req_fields)
        self._cur.reads_global.append(GlobalAnyRead(head_name, flag_name, field_names))
        return handle

    def read_first_matching(
        self,
        head_name: str,
        flag: Union[str, BitRef],
        fields: Optional[Sequence[Union[str, BitRef]]] = None,
    ) -> ReadHandle:
        """
        Exact argmin-position attention: attends to the FIRST token (smallest position index)
        with `flag == 1`, and copies `fields` (or 0 via NULL if none match).
        """
        flag_name = flag.name if isinstance(flag, BitRef) else flag
        if flag_name not in self.input_flags and flag_name not in self.state_inits:
            raise ValueError(f"Unknown flag '{flag_name}' in read_first_matching('{head_name}')")
        req_fields = [flag_name] if fields is None else list(fields)
        field_names, handle = self._register_read_fields(head_name, req_fields)
        self._cur.reads_first.append(FirstMatchRead(head_name, flag_name, field_names))
        return handle

    def read_match(
        self,
        head_name: str,
        query_bits: Sequence[Union[str, BitRef]],
        key_bits: Sequence[Union[str, BitRef]],
        fields: Sequence[Union[str, BitRef]],
    ) -> ReadHandle:
        """
        Content-addressed key-value lookup: attends to the token whose `key_bits`
        exactly equal this token's `query_bits`, and copies `fields` (0 if no match).
        """
        q_names = [b.name if isinstance(b, BitRef) else b for b in query_bits]
        k_names = [b.name if isinstance(b, BitRef) else b for b in key_bits]
        if len(q_names) != len(k_names) or len(q_names) == 0:
            raise ValueError("query_bits and key_bits must have the same non-zero length")
        for bn in q_names + k_names:
            if bn not in self.input_flags and bn not in self.state_inits and not bn.startswith(("__pos_b", "__r_b", "__c_b")):
                raise ValueError(f"Unknown bit '{bn}' in read_match('{head_name}')")
        field_names, handle = self._register_read_fields(head_name, fields)
        self._cur.reads_match.append(ContentMatchRead(head_name, q_names, k_names, field_names))
        return handle

    def read_argmin(
        self,
        head_name: str,
        flag: Union[str, BitRef],
        score_bits: Sequence[Union[str, BitRef]],
        fields: Optional[Sequence[Union[str, BitRef]]] = None,
    ) -> ReadHandle:
        """
        Dynamic argmin attention: among tokens with `flag == 1`, attends to the token
        minimizing the unsigned integer in `score_bits` (LSB-first), and copies `fields`.
        """
        flag_name = flag.name if isinstance(flag, BitRef) else flag
        s_names = [b.name if isinstance(b, BitRef) else b for b in score_bits]
        req_fields = [flag_name] if fields is None else list(fields)
        field_names, handle = self._register_read_fields(head_name, req_fields)
        self._cur.reads_argmin.append(ArgMinRead(head_name, flag_name, s_names, field_names))
        return handle

    def read_any_in_group_bits(
        self,
        head_name: str,
        group_bits: Sequence[Union[str, BitRef]],
        flag: Union[str, BitRef],
        fields: Optional[Sequence[Union[str, BitRef]]] = None,
    ) -> ReadHandle:
        """
        Fully general group reduction over arbitrary binary `group_bits` (works for SAT
        clauses, arbitrary graph partitions, custom regions — zero hardcoded geometry).
        """
        flag_name = flag.name if isinstance(flag, BitRef) else flag
        g_names = [b.name if isinstance(b, BitRef) else b for b in group_bits]
        req_fields = [flag_name] if fields is None else list(fields)
        field_names, handle = self._register_read_fields(head_name, req_fields)
        self._cur.reads_group_bits.append(GroupBitsAnyRead(head_name, g_names, flag_name, field_names))
        return handle

    def int_state(self, name: str, width: int, init_fn=None):
        """
        Declare an unsigned `width`-bit mutable integer register (`IntExpr`).
        `init_fn(tok_str) -> int` maps each vocab string to its initial integer value (default 0).
        """
        from .int_reg import IntExpr
        bits = []
        for b in range(width):
            chars = []
            if init_fn is not None:
                chars = [tok for tok in self.vocab if (int(init_fn(tok)) >> b) & 1]
            bits.append(self.state(f"{name}_b{b}", init_chars=chars))
        return IntExpr(bits)

    def update_int(self, reg, expr) -> None:
        """Update all bits of a mutable `IntExpr` register from another `IntExpr`."""
        if reg.width != expr.width:
            raise ValueError(f"IntExpr width mismatch: {reg.width} vs {expr.width}")
        for r_bit, e_bit in zip(reg.bits, expr.bits):
            self.update(r_bit, e_bit)

    def update(self, reg: Union[str, BitRef], expr: ExprLike) -> None:
        """Define the next-loop value of mutable state register `reg` in the current layer."""
        name = reg.name if isinstance(reg, BitRef) else reg
        if name not in self.state_inits:
            raise ValueError(f"Cannot update '{name}': not a mutable state register")
        self._cur.updates[name] = _as_expr(expr)

    def readout(
        self,
        char: str,
        bias: float = 0.0,
        weights: Optional[Dict[Union[str, BitRef], float]] = None,
    ) -> None:
        """
        Define the linear readout score for output token `char`:
            logit[char] = bias + sum(w * reg for reg, w in weights)
        """
        cid = self.char_to_id[char]
        w_list: List[Tuple[str, float]] = []
        if weights:
            for k, v in weights.items():
                rname = k.name if isinstance(k, BitRef) else k
                w_list.append((rname, float(v)))
        self.readout_rules[cid] = (float(bias), w_list)

    def neighbors_4(self, fields: Sequence[Union[str, BitRef]]):
        """Shorthand for 4 cardinal 2D neighbor reads: returns `(D, U, L, R)`."""
        return (
            self.read_offset_2d("D", +1, 0, fields),
            self.read_offset_2d("U", -1, 0, fields),
            self.read_offset_2d("L", 0, -1, fields),
            self.read_offset_2d("R", 0, +1, fields),
        )

    def neighbors_8(self, fields: Sequence[Union[str, BitRef]]):
        """Shorthand for all 8 Moore 2D neighbor reads `(D, U, L, R, DL, DR, UL, UR)`."""
        offsets = [("D",1,0),("U",-1,0),("L",0,-1),("R",0,1),("DL",1,-1),("DR",1,1),("UL",-1,-1),("UR",-1,1)]
        return tuple(self.read_offset_2d(nm, dr, dc, fields) for nm, dr, dc in offsets)

    def output_cases(
        self,
        cases: Sequence[Tuple[str, BitRef]],
        default: Optional[str] = None,
    ) -> None:
        """
        Zero-math priority-ordered output readout!
        First matching `BitRef` in `cases` wins `argmax`; if none match, `default` wins.
        Example:
            prog.output_cases([("#", wall), ("S", start), ("G", goal), ("o", on_path)], default=" ")
        """
        n = len(cases)
        # Higher priority cases get strictly larger positive weights (+2*(n-k+1))
        for k, (ch, flag) in enumerate(cases):
            score = 2.0 * (n - k + 1)
            self.readout(ch, bias=0.0, weights={flag: score})
        if default is not None:
            self.readout(default, bias=1.0, weights={})

    def output_int(self, reg, vocab_fn=str) -> None:
        """
        Zero-math binary integer readout for an `IntExpr` register!
        Automatically maps all `2^width` bit patterns to `vocab_fn(v)` (default `"0".."2^w-1"`).
        """
        w = reg.width
        for v in range(1 << w):
            ch = vocab_fn(v)
            if ch not in self.char_to_id:
                continue
            weights = {}
            bias = 0.0
            for b in range(w):
                if (v >> b) & 1:
                    weights[reg.bits[b]] = 2.0
                    bias -= 1.0
                else:
                    weights[reg.bits[b]] = -2.0
                    bias += 1.0
            self.readout(ch, bias=bias, weights=weights)
