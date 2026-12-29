"""
General Continuous / Analog Looped-Transformer Compiler (`AnalogProgram`)
=========================================================================
Deterministically compiles high-level continuous-float iterative algorithms
(In-Context Gradient Descent, Soft-Margin SVM, K-Means EM, PageRank, etc.)
into 100% standard PyTorch/NumPy Looped Transformers:
    h_{t+1} = h_t + softmax(Q K^T / sqrt(dk)) V W_O
            + ReLU(h_mid W1 + b1) W2 + b2

Supported continuous IR primitives:
  - Registers : `input_float(name)`, `float_state(name)`, `const_one()`
  - Attention : `read_mean(name, query_mask, key_mask, fields)`
                `read_group_mean(name, query_ids, key_ids, fields, fallback_self=True)`
                `read_nearest(name, query_mask, query_xy, key_mask, key_xy, key_norm2, fields)`
  - Algebra   : `+`, `-`, `*` (scalar OR runtime FloatExpr * FloatExpr via polarization spline!),
                `square(x)`, `relu(x)`, `clamp01(x)`, `gate(flag_01, expr)`
  - Automatic : channel layout, multi-layer pipeline, residual delta `expr - reg`,
                and exact attention-buffer clearing on every loop!
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union
import numpy as np


# ---------------------------------------------------------------------------
# Continuous Expression AST (`FloatExpr`)
# ---------------------------------------------------------------------------

class FloatExpr:
    """Base class for continuous algebraic expressions over hidden channels."""

    def __add__(self, other) -> "FloatExpr":
        return AddExpr(self, _as_float_expr(other))

    def __radd__(self, other) -> "FloatExpr":
        return AddExpr(_as_float_expr(other), self)

    def __sub__(self, other) -> "FloatExpr":
        return AddExpr(self, ScaleExpr(_as_float_expr(other), -1.0))

    def __rsub__(self, other) -> "FloatExpr":
        return AddExpr(_as_float_expr(other), ScaleExpr(self, -1.0))

    def __neg__(self) -> "FloatExpr":
        return ScaleExpr(self, -1.0)

    def __mul__(self, other) -> "FloatExpr":
        if isinstance(other, (int, float)):
            return ScaleExpr(self, float(other))
        return MulExpr(self, _as_float_expr(other))

    def __rmul__(self, other) -> "FloatExpr":
        if isinstance(other, (int, float)):
            return ScaleExpr(self, float(other))
        return MulExpr(_as_float_expr(other), self)


@dataclass(frozen=True)
class FloatRef(FloatExpr):
    name: str


@dataclass(frozen=True)
class FloatConst(FloatExpr):
    value: float


@dataclass(frozen=True)
class ScaleExpr(FloatExpr):
    expr: FloatExpr
    scale: float


@dataclass(frozen=True)
class AddExpr(FloatExpr):
    left: FloatExpr
    right: FloatExpr


@dataclass(frozen=True)
class MulExpr(FloatExpr):
    left: FloatExpr
    right: FloatExpr


@dataclass(frozen=True)
class SquareExpr(FloatExpr):
    expr: FloatExpr


@dataclass(frozen=True)
class ReluExpr(FloatExpr):
    expr: FloatExpr


@dataclass(frozen=True)
class Clamp01Expr(FloatExpr):
    expr: FloatExpr


@dataclass(frozen=True)
class GateExpr(FloatExpr):
    """Returns `expr` when `flag == 1`, and `0` when `flag == 0` (exact 2-ReLU gate!)."""
    flag: FloatRef
    expr: FloatExpr
    M: float = 20.0


def _as_float_expr(x: Union[FloatExpr, int, float]) -> FloatExpr:
    if isinstance(x, FloatExpr):
        return x
    if isinstance(x, (int, float)):
        return FloatConst(float(x))
    raise TypeError(f"Expected FloatExpr or number, got {type(x)}")


def _collect_float_refs(e: FloatExpr) -> set:
    if isinstance(e, FloatRef):
        return {e.name}
    if isinstance(e, FloatConst):
        return set()
    if isinstance(e, (ScaleExpr, SquareExpr, ReluExpr, Clamp01Expr)):
        return _collect_float_refs(e.expr)
    if isinstance(e, (AddExpr, MulExpr)):
        return _collect_float_refs(e.left) | _collect_float_refs(e.right)
    if isinstance(e, GateExpr):
        return {e.flag.name} | _collect_float_refs(e.expr)
    return set()


class FloatVec:
    """High-level vector of continuous `FloatExpr` elements supporting `+`, `-`, `*`, `@` (dot)."""

    def __init__(self, elems: Sequence[Union[FloatExpr, int, float]]):
        self.elems: List[FloatExpr] = [_as_float_expr(x) for x in elems]

    def __len__(self) -> int:
        return len(self.elems)

    def __iter__(self):
        return iter(self.elems)

    def __getitem__(self, idx):
        res = self.elems[idx]
        return FloatVec(res) if isinstance(idx, slice) else res

    def _binop(self, other, op) -> "FloatVec":
        if isinstance(other, FloatVec):
            if len(other) != len(self):
                raise ValueError(f"FloatVec length mismatch: {len(self)} vs {len(other)}")
            return FloatVec([op(a, b) for a, b in zip(self.elems, other.elems)])
        return FloatVec([op(a, other) for a in self.elems])

    def __add__(self, other) -> "FloatVec":
        return self._binop(other, lambda a, b: a + b)

    def __radd__(self, other) -> "FloatVec":
        return self._binop(other, lambda a, b: b + a)

    def __sub__(self, other) -> "FloatVec":
        return self._binop(other, lambda a, b: a - b)

    def __rsub__(self, other) -> "FloatVec":
        return self._binop(other, lambda a, b: b - a)

    def __neg__(self) -> "FloatVec":
        return FloatVec([-a for a in self.elems])

    def __mul__(self, other) -> "FloatVec":
        return self._binop(other, lambda a, b: a * b)

    def __rmul__(self, other) -> "FloatVec":
        return self._binop(other, lambda a, b: b * a)

    def __matmul__(self, other: "FloatVec") -> FloatExpr:
        if not isinstance(other, FloatVec) or len(other) != len(self):
            raise ValueError("Dot product `@` requires two equal-length FloatVecs")
        acc: FloatExpr = self.elems[0] * other.elems[0]
        for a, b in zip(self.elems[1:], other.elems[1:]):
            acc = acc + a * b
        return acc

    def sum(self) -> FloatExpr:
        acc: FloatExpr = self.elems[0]
        for a in self.elems[1:]:
            acc = acc + a
        return acc


def square(x: Union[FloatExpr, FloatVec]) -> Union[FloatExpr, FloatVec]:
    if isinstance(x, FloatVec):
        return FloatVec([SquareExpr(e) for e in x.elems])
    return SquareExpr(_as_float_expr(x))


def relu(x: Union[FloatExpr, FloatVec]) -> Union[FloatExpr, FloatVec]:
    if isinstance(x, FloatVec):
        return FloatVec([ReluExpr(e) for e in x.elems])
    return ReluExpr(_as_float_expr(x))


def clamp01(x: Union[FloatExpr, FloatVec]) -> Union[FloatExpr, FloatVec]:
    if isinstance(x, FloatVec):
        return FloatVec([Clamp01Expr(e) for e in x.elems])
    return Clamp01Expr(_as_float_expr(x))


def gate(flag: Union[FloatRef, FloatVec], expr: Union[FloatExpr, FloatVec], M: float = 20.0):
    if isinstance(flag, FloatVec) and isinstance(expr, FloatVec):
        return FloatVec([GateExpr(f, e, M=M) for f, e in zip(flag.elems, expr.elems)])
    if isinstance(expr, FloatVec):
        return FloatVec([GateExpr(flag, e, M=M) for e in expr.elems])
    return GateExpr(flag, _as_float_expr(expr), M=M)


def _flatten_linear(e: FloatExpr) -> Optional[Tuple[Dict[str, float], float]]:
    """If `e` is purely affine (`sum w_i * ch_i + c`), return `(weights_dict, const)`, else None."""
    if isinstance(e, FloatConst):
        return {}, e.value
    if isinstance(e, FloatRef):
        return {e.name: 1.0}, 0.0
    if isinstance(e, ScaleExpr):
        sub = _flatten_linear(e.expr)
        if sub is None:
            return None
        w, c = sub
        return {k: v * e.scale for k, v in w.items()}, c * e.scale
    if isinstance(e, AddExpr):
        l = _flatten_linear(e.left)
        r = _flatten_linear(e.right)
        if l is None or r is None:
            return None
        w = dict(l[0])
        for k, v in r[0].items():
            w[k] = w.get(k, 0.0) + v
        return {k: v for k, v in w.items() if abs(v) > 1e-12}, l[1] + r[1]
    return None


# ---------------------------------------------------------------------------
# Analog Program IR
# ---------------------------------------------------------------------------

@dataclass
class _MeanRead:
    head_name: str
    query_mask: str
    key_mask: str
    fields: List[str]
    other_query_mask: Optional[str] = None  # optional: non-query tokens attend to other_key_mask
    other_key_mask: Optional[str] = None
    scale: float = 100.0


@dataclass
class _GroupMeanRead:
    head_name: str
    query_ids: List[str]
    key_ids: List[str]
    fields: List[str]
    fallback_self: bool = True
    match_score: float = 100.0
    self_score: float = 30.0


@dataclass
class _NearestRead:
    head_name: str
    query_mask: str
    query_xy: Tuple[str, str]
    key_mask: str
    key_xy: Tuple[str, str]
    key_norm2: str
    fields: List[str]
    sharpness: float = 500.0
    mask_bonus: float = 50.0


@dataclass
class _AnalogLayerSpec:
    reads_mean: List[_MeanRead] = field(default_factory=list)
    reads_group_mean: List[_GroupMeanRead] = field(default_factory=list)
    reads_nearest: List[_NearestRead] = field(default_factory=list)
    buffer_names: List[str] = field(default_factory=list)
    updates: Dict[str, FloatExpr] = field(default_factory=dict)


class AnalogProgram:
    """Declarative specification of a Continuous / Analog Looped Transformer."""

    def __init__(self, name: str, bound: float = 8.0, n_knots: int = 32, auto_layers: bool = False):
        self.name = name
        self.bound = float(bound)
        self.n_knots = int(n_knots)
        self.auto_layers = bool(auto_layers)
        self.channels: List[str] = ["const_1"]
        self.state_names: List[str] = []
        self.layers: List[_AnalogLayerSpec] = [_AnalogLayerSpec()]

    @property
    def _cur(self) -> _AnalogLayerSpec:
        return self.layers[-1]

    def const_one(self) -> FloatRef:
        return FloatRef("const_1")

    def input_float(self, name: str) -> FloatRef:
        if name not in self.channels:
            self.channels.append(name)
        return FloatRef(name)

    def float_state(self, name: str) -> FloatRef:
        if name not in self.channels:
            self.channels.append(name)
        if name not in self.state_names:
            self.state_names.append(name)
        return FloatRef(name)

    def input_vec(self, prefix: str, size: int) -> FloatVec:
        """Declare a length-`size` vector of read-only float input channels `prefix_0..prefix_{size-1}`."""
        return FloatVec([self.input_float(f"{prefix}_{k}") for k in range(size)])

    def vec_state(self, prefix: str, size: int) -> FloatVec:
        """Declare a length-`size` vector of mutable float state channels `prefix_0..prefix_{size-1}`."""
        return FloatVec([self.float_state(f"{prefix}_{k}") for k in range(size)])

    def pack_tokens(self, tokens: Sequence[Dict[str, Union[float, Sequence[float]]]]) -> np.ndarray:
        """Pack named per-token dicts into initial hidden matrix `H^(0)` of shape `(T, D)`.

        Scalar keys map to channel `key`; sequence keys (lists/arrays) map to `key_0, key_1, ...`.
        """
        slots = {name: i for i, name in enumerate(self.channels)}
        h0 = np.zeros((len(tokens), len(self.channels)), dtype=np.float64)
        h0[:, slots["const_1"]] = 1.0
        for ti, tok in enumerate(tokens):
            for k, v in tok.items():
                if isinstance(v, (list, tuple, np.ndarray)):
                    for j, vj in enumerate(v):
                        h0[ti, slots[f"{k}_{j}"]] = float(vj)
                else:
                    h0[ti, slots[k]] = float(v)
        return h0

    def next_layer(self) -> None:
        self.layers.append(_AnalogLayerSpec())

    def _alloc_buffers(self, head_name: str, fields: Sequence[FloatRef]) -> List[FloatRef]:
        refs = []
        for f in fields:
            bname = f"{head_name}.{f.name}"
            if bname not in self.channels:
                self.channels.append(bname)
            if bname not in self._cur.buffer_names:
                self._cur.buffer_names.append(bname)
            refs.append(FloatRef(bname))
        return refs

    def read_mean(
        self,
        head_name: str,
        query_mask: FloatRef,
        key_mask: FloatRef,
        fields: Sequence[FloatRef],
        other_query_mask: Optional[FloatRef] = None,
        other_key_mask: Optional[FloatRef] = None,
        scale: float = 100.0,
    ) -> List[FloatRef]:
        """Uniform `1/N` softmax mean of `fields` over all tokens where `key_mask == 1`."""
        self._cur.reads_mean.append(_MeanRead(
            head_name=head_name,
            query_mask=query_mask.name,
            key_mask=key_mask.name,
            fields=[f.name for f in fields],
            other_query_mask=other_query_mask.name if other_query_mask else None,
            other_key_mask=other_key_mask.name if other_key_mask else None,
            scale=scale,
        ))
        return self._alloc_buffers(head_name, fields)

    def read_group_mean(
        self,
        head_name: str,
        query_ids: Sequence[FloatRef],
        key_ids: Sequence[FloatRef],
        fields: Sequence[FloatRef],
        fallback_self: bool = True,
    ) -> List[FloatRef]:
        """Uniform `1/|C_k|` softmax mean over all tokens whose one-hot `key_ids` matches `query_ids`."""
        self._cur.reads_group_mean.append(_GroupMeanRead(
            head_name=head_name,
            query_ids=[q.name for q in query_ids],
            key_ids=[k.name for k in key_ids],
            fields=[f.name for f in fields],
            fallback_self=fallback_self,
        ))
        return self._alloc_buffers(head_name, fields)

    def read_nearest(
        self,
        head_name: str,
        query_mask: FloatRef,
        query_xy: Tuple[FloatRef, FloatRef],
        key_mask: FloatRef,
        key_xy: Tuple[FloatRef, FloatRef],
        key_norm2: FloatRef,
        fields: Sequence[FloatRef],
        sharpness: float = 500.0,
    ) -> List[FloatRef]:
        """Nearest-neighbor `argmin ||x - μ||^2` softmax attention reading `fields`."""
        self._cur.reads_nearest.append(_NearestRead(
            head_name=head_name,
            query_mask=query_mask.name,
            query_xy=(query_xy[0].name, query_xy[1].name),
            key_mask=key_mask.name,
            key_xy=(key_xy[0].name, key_xy[1].name),
            key_norm2=key_norm2.name,
            fields=[f.name for f in fields],
            sharpness=sharpness,
        ))
        return self._alloc_buffers(head_name, fields)

    def update(self, reg: Union[FloatRef, FloatVec], expr: Union[FloatExpr, FloatVec, int, float]) -> None:
        """Set next value `reg <- expr` (supports both scalar `FloatRef` and `FloatVec`).

        When `auto_layers=True`, automatically advances to a new Transformer layer if `expr`
        reads a channel already written in the current layer (eliminating manual `next_layer()`).
        """
        if isinstance(reg, FloatVec):
            rhs_list = expr.elems if isinstance(expr, FloatVec) else [_as_float_expr(expr)] * len(reg)
            if len(rhs_list) != len(reg):
                raise ValueError(f"FloatVec update length mismatch: {len(reg)} vs {len(rhs_list)}")
            if self.auto_layers:
                deps = set().union(*(_collect_float_refs(e) for e in rhs_list))
                if any(d in self._cur.updates for d in deps):
                    self.next_layer()
            for r, e in zip(reg.elems, rhs_list):
                if not isinstance(r, FloatRef) or r.name not in self.state_names:
                    raise ValueError(f"'{r}' is not a mutable float_state")
                self._cur.updates[r.name] = _as_float_expr(e)
            return
        if reg.name not in self.state_names:
            raise ValueError(f"'{reg.name}' is not a mutable float_state")
        rhs = _as_float_expr(expr)
        if self.auto_layers:
            deps = _collect_float_refs(rhs)
            if any(d in self._cur.updates for d in deps):
                self.next_layer()
        self._cur.updates[reg.name] = rhs


# ---------------------------------------------------------------------------
# Deterministic Compiler: AnalogProgram -> Standard Continuous Transformer
# ---------------------------------------------------------------------------

def compile_analog_program(prog: AnalogProgram) -> dict:
    """Compile an `AnalogProgram` into exact Float64 `(W_Q, W_K, W_V, W_O, W1, b1, W2, b2)` layers."""
    slots = {name: i for i, name in enumerate(prog.channels)}
    D = len(slots)
    compiled_layers = []

    for lspec in prog.layers:
        # 1. Synthesize Attention Heads
        heads_spec = []
        for mr in lspec.reads_mean:
            dk = 2 if (mr.other_query_mask and mr.other_key_mask) else 1
            dv = len(mr.fields)
            WQ = np.zeros((D, dk)); WK = np.zeros((D, dk))
            WV = np.zeros((D, dv)); WO = np.zeros((dv, D))
            sc = mr.scale * np.sqrt(dk)
            WQ[slots[mr.query_mask], 0] = sc
            WK[slots[mr.key_mask], 0] = 1.0
            if dk == 2:
                WQ[slots[mr.other_query_mask], 1] = sc
                WK[slots[mr.other_key_mask], 1] = 1.0
            for j, fnm in enumerate(mr.fields):
                WV[slots[fnm], j] = 1.0
                WO[j, slots[f"{mr.head_name}.{fnm}"]] = 1.0
            heads_spec.append((dk, dv, WQ, WK, WV, WO))

        for gr in lspec.reads_group_mean:
            K = len(gr.query_ids)
            dk = 2 * K if gr.fallback_self else K
            dv = len(gr.fields)
            WQ = np.zeros((D, dk)); WK = np.zeros((D, dk))
            WV = np.zeros((D, dv)); WO = np.zeros((dv, D))
            sc = np.sqrt(dk)
            for k in range(K):
                WQ[slots[gr.query_ids[k]], k] = gr.match_score * sc
                WK[slots[gr.key_ids[k]], k] = 1.0
                if gr.fallback_self:
                    WQ[slots[gr.query_ids[k]], K + k] = gr.self_score * sc
                    WK[slots[gr.query_ids[k]], K + k] = 1.0
            for j, fnm in enumerate(gr.fields):
                WV[slots[fnm], j] = 1.0
                WO[j, slots[f"{gr.head_name}.{fnm}"]] = 1.0
            heads_spec.append((dk, dv, WQ, WK, WV, WO))

        for nr in lspec.reads_nearest:
            dk = 4
            dv = len(nr.fields)
            WQ = np.zeros((D, dk)); WK = np.zeros((D, dk))
            WV = np.zeros((D, dv)); WO = np.zeros((dv, D))
            sc = nr.sharpness * np.sqrt(dk)
            WQ[slots[nr.query_xy[0]], 0] = 2.0 * sc
            WQ[slots[nr.query_xy[1]], 1] = 2.0 * sc
            WQ[slots["const_1"], 2] = -1.0 * sc
            WQ[slots[nr.query_mask], 3] = nr.mask_bonus * sc
            WK[slots[nr.key_xy[0]], 0] = 1.0
            WK[slots[nr.key_xy[1]], 1] = 1.0
            WK[slots[nr.key_norm2], 2] = 1.0
            WK[slots[nr.key_mask], 3] = 1.0
            for j, fnm in enumerate(nr.fields):
                WV[slots[fnm], j] = 1.0
                WO[j, slots[f"{nr.head_name}.{fnm}"]] = 1.0
            heads_spec.append((dk, dv, WQ, WK, WV, WO))

        if heads_spec:
            H = len(heads_spec)
            dk_max = max(h[0] for h in heads_spec)
            dv_max = max(h[1] for h in heads_spec)
            WQ_all = np.zeros((H, D, dk_max))
            WK_all = np.zeros((H, D, dk_max))
            WV_all = np.zeros((H, D, dv_max))
            WO_all = np.zeros((H, dv_max, D))
            for hi, (dk, dv, wq, wk, wv, wo) in enumerate(heads_spec):
                # Rescale WQ if padded dk_max > dk so dot/sqrt(dk_max) matches dot/sqrt(dk)!
                scale_fix = np.sqrt(dk_max / dk)
                WQ_all[hi, :, :dk] = wq * scale_fix
                WK_all[hi, :, :dk] = wk
                WV_all[hi, :, :dv] = wv
                WO_all[hi, :dv, :] = wo
        else:
            H, dk_max, dv_max = 1, 1, 1
            WQ_all = np.zeros((1, D, 1)); WK_all = np.zeros((1, D, 1))
            WV_all = np.zeros((1, D, 1)); WO_all = np.zeros((1, 1, D))

        # 2. Lower all MLP updates (residual delta = expr - old_reg) + buffer clears!
        neurons: List[Tuple[Dict[int, float], float, int, float]] = []  # (in_w, b1, out_ch, w2)
        b2 = np.zeros((D,), dtype=np.float64)

        def emit_linear(w_dict: Dict[str, float], const_b: float, out_ch: int, scale: float):
            if abs(const_b * scale) > 1e-12:
                b2[out_ch] += const_b * scale
            if not w_dict:
                return
            for sgn in (+1.0, -1.0):
                iw = {slots[k]: sgn * v for k, v in w_dict.items()}
                neurons.append((iw, 0.0, out_ch, sgn * scale))

        def emit_square(w_dict: Dict[str, float], const_b: float, out_ch: int, scale: float):
            delta = prog.bound / prog.n_knots
            for sgn in (+1.0, -1.0):
                for k in range(prog.n_knots):
                    iw = {slots[nm]: sgn * v for nm, v in w_dict.items()}
                    b1_val = sgn * const_b - k * delta
                    slope = delta if k == 0 else 2.0 * delta
                    neurons.append((iw, b1_val, out_ch, scale * slope))

        def lower_term(e: FloatExpr, out_ch: int, scale: float):
            # Fast affine check
            aff = _flatten_linear(e)
            if aff is not None:
                emit_linear(aff[0], aff[1], out_ch, scale)
                return
            if isinstance(e, ScaleExpr):
                lower_term(e.expr, out_ch, scale * e.scale)
            elif isinstance(e, AddExpr):
                lower_term(e.left, out_ch, scale)
                lower_term(e.right, out_ch, scale)
            elif isinstance(e, SquareExpr):
                aff = _flatten_linear(e.expr)
                assert aff is not None, "square() argument must be affine in current layer"
                emit_square(aff[0], aff[1], out_ch, scale)
            elif isinstance(e, MulExpr):
                # Polarization identity: u*v = ((u+v)^2 - (u-v)^2) / 4
                al = _flatten_linear(e.left)
                ar = _flatten_linear(e.right)
                assert al is not None and ar is not None, "MulExpr operands must be affine in current layer"
                w_plus = dict(al[0])
                w_minus = dict(al[0])
                for k, v in ar[0].items():
                    w_plus[k] = w_plus.get(k, 0.0) + v
                    w_minus[k] = w_minus.get(k, 0.0) - v
                emit_square(w_plus, al[1] + ar[1], out_ch, +0.25 * scale)
                emit_square(w_minus, al[1] - ar[1], out_ch, -0.25 * scale)
            elif isinstance(e, ReluExpr):
                aff = _flatten_linear(e.expr)
                assert aff is not None, "relu() argument must be affine"
                iw = {slots[k]: v for k, v in aff[0].items()}
                neurons.append((iw, aff[1], out_ch, scale))
            elif isinstance(e, Clamp01Expr):
                aff = _flatten_linear(e.expr)
                assert aff is not None, "clamp01() argument must be affine"
                iw = {slots[k]: v for k, v in aff[0].items()}
                neurons.append((iw, aff[1], out_ch, +scale))
                neurons.append((iw, aff[1] - 1.0, out_ch, -scale))
            elif isinstance(e, GateExpr):
                aff = _flatten_linear(e.expr)
                assert aff is not None, "gate() argument must be affine"
                # ReLU(z + M*flag - M) - ReLU(-z + M*flag - M) = z when flag=1, 0 when flag=0
                f_idx = slots[e.flag.name]
                for sgn in (+1.0, -1.0):
                    iw = {slots[k]: sgn * v for k, v in aff[0].items()}
                    iw[f_idx] = iw.get(f_idx, 0.0) + e.M
                    neurons.append((iw, sgn * aff[1] - e.M, out_ch, sgn * scale))
            else:
                raise NotImplementedError(f"Unsupported FloatExpr: {type(e)}")

        # Emit all register updates: delta = expr - reg
        for reg_name, expr in lspec.updates.items():
            out_ch = slots[reg_name]
            lower_term(expr - FloatRef(reg_name), out_ch, 1.0)

        # Auto-clear all attention buffers in this layer back to 0!
        for bname in lspec.buffer_names:
            emit_linear({bname: 1.0}, 0.0, slots[bname], -1.0)

        dm = max(1, len(neurons))
        W1 = np.zeros((D, dm), dtype=np.float64)
        b1 = np.zeros((dm,), dtype=np.float64)
        W2 = np.zeros((dm, D), dtype=np.float64)
        for m, (iw, b1v, och, w2v) in enumerate(neurons):
            for ich, w1v in iw.items():
                W1[ich, m] = w1v
            b1[m] = b1v
            W2[m, och] = w2v

        compiled_layers.append({
            "H": H, "dk": dk_max, "dv": dv_max, "dm": dm,
            "WQ": WQ_all, "WK": WK_all, "WV": WV_all, "WO": WO_all,
            "W1": W1, "b1": b1, "W2": W2, "b2": b2,
        })

    tot_p = sum(ly[k].size for ly in compiled_layers for k in ("WQ","WK","WV","WO","W1","b1","W2","b2"))
    nz_p = sum(int(np.count_nonzero(ly[k])) for ly in compiled_layers for k in ("WQ","WK","WV","WO","W1","b1","W2","b2"))
    return CompiledAnalogTransformer({
        "name": prog.name, "D": D, "slots": slots, "layers": compiled_layers,
        "params": tot_p, "nonzero": nz_p,
    })


class CompiledAnalogTransformer(dict):
    """
    Dict-compatible compiled continuous Looped Transformer returned by `compile_analog_program`.
    Supports low-level dict access (`spec["D"]`, `spec["slots"]`, `spec["layers"]`) AND
    high-level `.run({"input_ch": values}, steps=50)` execution!
    """

    def summary(self) -> str:
        nz, tot = self["nonzero"], self["params"]
        sp = 100.0 * (1.0 - nz / max(tot, 1))
        return f"{self['name']}: {len(self['layers'])}L, D={self['D']}, {nz:,}/{tot:,} nonzeros ({sp:.1f}% sparse)"

    def run(self, inputs: Union[Dict[str, Sequence[float]], np.ndarray], steps: int = 50, num_loops: Optional[int] = None) -> Union[Dict[str, np.ndarray], np.ndarray]:
        """
        Execute the compiled AnalogProgram.
        - Pass a dict `{"channel_name": values}` -> returns dict `{channel_name: final_1d_array}`!
        - Pass a raw 2D state matrix `h0` of shape `(N, D)` -> returns final `(N, D)` array.
        """
        loops = num_loops if num_loops is not None else steps
        if isinstance(inputs, dict):
            first_v = next(iter(inputs.values()))
            n_tokens = len(first_v) if np.ndim(first_v) > 0 else 1
            h0 = np.zeros((n_tokens, self["D"]), dtype=np.float64)
            slots = self["slots"]
            if "__one" in slots:
                h0[:, slots["__one"]] = 1.0
            for k, v in inputs.items():
                if k not in slots:
                    raise KeyError(f"Unknown channel '{k}'. Available channels: {sorted(slots.keys())}")
                h0[:, slots[k]] = np.asarray(v, dtype=np.float64)
            h_fin = run_analog_compiled(self, h0, num_loops=loops)
            return {k: h_fin[:, idx] for k, idx in slots.items() if not k.startswith("__")}
        return run_analog_compiled(self, np.asarray(inputs, dtype=np.float64), num_loops=loops)


def run_analog_compiled(spec: dict, h0: np.ndarray, num_loops: int = 50) -> np.ndarray:
    """Execute ANY compiled AnalogProgram in exact Float64 standard Transformer math."""
    h = np.array(h0, dtype=np.float64, copy=True)
    for _ in range(num_loops):
        for ly in spec["layers"]:
            H, dk = ly["H"], ly["dk"]
            h_mid = h.copy()
            inv_s = 1.0 / np.sqrt(dk)
            for hi in range(H):
                WO = ly["WO"][hi]
                if not np.any(WO):
                    continue
                Q = h @ ly["WQ"][hi]
                K = h @ ly["WK"][hi]
                V = h @ ly["WV"][hi]
                sc = (Q @ K.T) * inv_s
                sc -= sc.max(axis=-1, keepdims=True)
                aw = np.exp(sc)
                aw /= aw.sum(axis=-1, keepdims=True)
                h_mid += (aw @ V) @ WO
            act = np.maximum(0.0, h_mid @ ly["W1"] + ly["b1"])
            h = h_mid + act @ ly["W2"] + ly["b2"]
    return h
