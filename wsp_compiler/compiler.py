"""
Deterministic Weight-Space Compiler (IR -> Exact Standard Looped Transformer Weights).

Passes:
  1. Register Allocation: packs geometry, input flags, mutable state, and attention buffers
     into minimal d_model (plus a frozen NULL sentinel token for clean OOB/missing-key reads).
  2. Attention Synthesis: compiles exact 2D/1D relative offset lookups into W_Q, W_K, W_V, W_O
     with guaranteed softmax margin >= attn_margin (default 100).
  3. Boolean / Threshold Lowering + CSE: lowers every update Expr into canonical LinearGates
     (sum w_i x_i >= theta), fuses Literal & Threshold into single gates, detects mutual
     exclusion (Mux / XOR / one-hot), deduplicates identical gates via CSE, and emits exact
     2-ReLU snapping pairs tau(z) = ReLU(z) - ReLU(z - 1) with +/-0.5 margin + exact
     (new - old) residual updates and automatic buffer clearing.
  4. Readout Synthesis: compiles declarative readout rules into W_out, b_out.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import numpy as np

from .ir import (
    Program,
    Expr,
    Const,
    BitRef,
    NotExpr,
    AndExpr,
    OrExpr,
    DisjointOrExpr,
    Threshold,
)


# ---------------------------------------------------------------------------
# Internal Gate Representation for MLP Lowering
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LinearGate:
    """
    Canonical integer linear threshold gate:
        sum_{(var, w) in terms} w * var >= min_sum
    where every var is in {0, 1}.
    """
    terms: Tuple[Tuple[str, int], ...]  # sorted by var name, non-zero weights
    min_sum: int

    @staticmethod
    def make(weights: Dict[str, int], min_sum: int) -> "LinearGate":
        clean = tuple(sorted((k, int(v)) for k, v in weights.items() if v != 0))
        return LinearGate(clean, int(min_sum))

    def bounds(self) -> Tuple[int, int]:
        """Return (min_possible_sum, max_possible_sum) for vars in {0, 1}."""
        lo = sum(w for _, w in self.terms if w < 0)
        hi = sum(w for _, w in self.terms if w > 0)
        return lo, hi

    def is_tautology(self) -> bool:
        lo, _ = self.bounds()
        return lo >= self.min_sum

    def is_contradiction(self) -> bool:
        _, hi = self.bounds()
        return hi < self.min_sum

    def negated(self) -> "LinearGate":
        # not(sum w_i x_i >= theta)  <=>  sum (-w_i) x_i >= 1 - theta
        return LinearGate(tuple((k, -w) for k, w in self.terms), 1 - self.min_sum)


@dataclass
class GateSum:
    """
    Exact integer-valued linear combination of LinearGates:
        const + sum_{gate, coeff} coeff * I[gate]
    Guaranteed to evaluate to {0, 1} for every lowered boolean Expr.
    """
    const: int
    terms: Dict[LinearGate, int]

    @staticmethod
    def from_const(c: int) -> "GateSum":
        return GateSum(int(c), {})

    @staticmethod
    def from_gate(g: LinearGate) -> "GateSum":
        if g.is_tautology():
            return GateSum(1, {})
        if g.is_contradiction():
            return GateSum(0, {})
        return GateSum(0, {g: 1})

    def add(self, other: "GateSum", scale: int = 1) -> "GateSum":
        out_c = self.const + scale * other.const
        out_t = dict(self.terms)
        for g, c in other.terms.items():
            nv = out_t.get(g, 0) + scale * c
            if nv == 0:
                out_t.pop(g, None)
            else:
                out_t[g] = nv
        return GateSum(out_c, out_t)

    def negate_bool(self) -> "GateSum":
        # 1 - self; if single positive gate, flip it cleanly into 1 gate!
        if self.const == 0 and len(self.terms) == 1:
            g, c = next(iter(self.terms.items()))
            if c == 1:
                return GateSum.from_gate(g.negated())
        return GateSum(1 - self.const, {g: -c for g, c in self.terms.items()})


def _fuse_gate_with_literal(g: LinearGate, var: str, positive: bool) -> LinearGate:
    """
    Exact single-gate fusion of (LinearGate & var) or (LinearGate & ~var)!
    Uses exact upper-bound big-M so the fused inequality is 100% equivalent to (g AND lit).
    """
    w = dict(g.terms)
    _, hi = g.bounds()
    # We need: when lit==0, LHS < new_min_sum; when lit==1, LHS >= new_min_sum <=> g holds.
    if positive:
        # Add M * var to both sides, where M > hi - min_sum (if var=0, max LHS is hi - max(0, w.get(var,0)))
        w_var = w.get(var, 0)
        hi_when_0 = hi - max(0, w_var)
        M = max(hi_when_0 - g.min_sum + 1, 1)
        w[var] = w_var + M
        return LinearGate.make(w, g.min_sum + M)
    else:
        # var == 0 required: subtract M * var from LHS (when var=1, max LHS is hi + min(0, w_var) - M < min_sum)
        w_var = w.get(var, 0)
        hi_when_1 = hi + min(0, w_var)
        M = max(hi_when_1 - g.min_sum + 1, 1)
        w[var] = w_var - M
        return LinearGate.make(w, g.min_sum)


def _as_literal(e: Expr) -> Optional[Tuple[str, bool]]:
    if isinstance(e, BitRef):
        return (e.name, True)
    if isinstance(e, NotExpr) and isinstance(e.child, BitRef):
        return (e.child.name, False)
    return None


def _collect_and_literals(e: Expr) -> Optional[List[Tuple[str, bool]]]:
    """If `e` is a pure conjunction of literals (a & ~b & c), return the list of literals."""
    lit = _as_literal(e)
    if lit is not None:
        return [lit]
    if isinstance(e, AndExpr):
        l = _collect_and_literals(e.left)
        r = _collect_and_literals(e.right)
        if l is not None and r is not None:
            return l + r
    return None


def _collect_or_literals(e: Expr) -> Optional[List[Tuple[str, bool]]]:
    """If `e` is a pure disjunction of literals (a | ~b | c), return the list of literals."""
    lit = _as_literal(e)
    if lit is not None:
        return [lit]
    if isinstance(e, DisjointOrExpr):
        acc = GateSum.from_const(0)
        for ch in e.children:
            acc = acc.add(lower_expr(ch))
        return acc

    if isinstance(e, OrExpr):
        l = _collect_or_literals(e.left)
        r = _collect_or_literals(e.right)
        if l is not None and r is not None:
            return l + r
    return None


def _literals_to_and_gate(lits: List[Tuple[str, bool]]) -> GateSum:
    """a & b & ~c  <=>  a + b - c >= 2"""
    seen: Dict[str, bool] = {}
    for var, pos in lits:
        if var in seen and seen[var] != pos:
            return GateSum.from_const(0)  # contradiction: x & ~x
        seen[var] = pos
    w: Dict[str, int] = {}
    min_sum = 0
    for var, pos in seen.items():
        if pos:
            w[var] = 1
            min_sum += 1
        else:
            w[var] = -1
    return GateSum.from_gate(LinearGate.make(w, min_sum))


def _literals_to_or_gate(lits: List[Tuple[str, bool]]) -> GateSum:
    """a | b | ~c  <=>  a + b + (1 - c) >= 1  <=>  a + b - c >= 0"""
    seen: Dict[str, bool] = {}
    for var, pos in lits:
        if var in seen and seen[var] != pos:
            return GateSum.from_const(1)  # tautology: x | ~x
        seen[var] = pos
    w: Dict[str, int] = {}
    min_sum = 1
    for var, pos in seen.items():
        if pos:
            w[var] = 1
        else:
            w[var] = -1
            min_sum -= 1
    return GateSum.from_gate(LinearGate.make(w, min_sum))


def _and_gatesum_with_literals(gs: GateSum, lits: List[Tuple[str, bool]]) -> GateSum:
    """Multiply a GateSum by a conjunction of literals, fusing into each LinearGate."""
    out = GateSum.from_const(0)
    if gs.const != 0:
        lit_gs = _literals_to_and_gate(lits)
        out = out.add(lit_gs, scale=gs.const)
    for g, coeff in gs.terms.items():
        fused = g
        for var, pos in lits:
            fused = _fuse_gate_with_literal(fused, var, pos)
        out = out.add(GateSum.from_gate(fused), scale=coeff)
    return out


def _fuse_two_gates_and(g1: LinearGate, g2: LinearGate) -> Optional[GateSum]:
    """
    Exact AND of two LinearGates in a single MLP layer when possible:
    - If both have identical terms (e.g. Threshold.at_least(S, k) & Threshold.at_most(S, k)):
      sum >= a AND sum <= b  <=>  I[sum >= a] - I[sum >= b+1]!
    - If g1 or g2 is a pure conjunction of literals (all weights +/-1 with tight threshold):
      fuse literal-by-literal into the other gate!
    """
    # Case 1: opposite-sign identical terms (range check: a <= S <= b)
    if len(g1.terms) == len(g2.terms):
        t1 = dict(g1.terms)
        t2 = dict(g2.terms)
        if set(t1.keys()) == set(t2.keys()):
            if all(t1[k] == -t2[k] for k in t1):
                # g1: S >= a, g2: -S >= -b  <=>  S <= b
                a = g1.min_sum
                b = -g2.min_sum
                if a > b:
                    return GateSum.from_const(0)
                upper = LinearGate(g1.terms, b + 1)
                return GateSum.from_gate(g1).add(GateSum.from_gate(upper), scale=-1)
            if all(t1[k] == t2[k] for k in t1):
                # Same direction: S >= max(a, b)
                return GateSum.from_gate(LinearGate(g1.terms, max(g1.min_sum, g2.min_sum)))

    # Case 2: check if g2 is a pure conjunction of literals
    lits2 = _gate_as_conjunction_of_literals(g2)
    if lits2 is not None:
        return _and_gatesum_with_literals(GateSum.from_gate(g1), lits2)
    lits1 = _gate_as_conjunction_of_literals(g1)
    if lits1 is not None:
        return _and_gatesum_with_literals(GateSum.from_gate(g2), lits1)

    # Case 3: Exact disjoint-cube synthesis for general AND of two LinearGates!
    # Every pair of gates over <= 12 variables can be lowered exactly into minimal
    # mutually-exclusive conjunction cubes (100% exact in a single 1-layer MLP!).
    vars_union = sorted(set(v for v, _ in g1.terms) | set(v for v, _ in g2.terms))
    if len(vars_union) <= 12:
        return _exact_disjoint_cubes_and(g1, g2, vars_union)

    return None


def _exact_disjoint_cubes_and(
    g1: LinearGate, g2: LinearGate, vars_union: List[str]
) -> GateSum:
    """
    Lower (g1 AND g2) over `vars_union` into a minimal sum of mutually-exclusive
    literal conjunctions via exact truth-table + greedy disjoint cube merging.
    Guaranteed to evaluate to {0, 1} identically to (g1 & g2) on every input!
    """
    n = len(vars_union)
    v2i = {v: i for i, v in enumerate(vars_union)}
    w1 = [0] * n
    for v, w in g1.terms:
        w1[v2i[v]] = w
    w2 = [0] * n
    for v, w in g2.terms:
        w2[v2i[v]] = w

    # Collect all satisfying assignments as cubes: tuple of (-1=don't-care, 0=false, 1=true)
    cubes: List[Tuple[int, ...]] = []
    for mask in range(1 << n):
        s1 = 0
        s2 = 0
        for i in range(n):
            if (mask >> i) & 1:
                s1 += w1[i]
                s2 += w2[i]
        if s1 >= g1.min_sum and s2 >= g2.min_sum:
            cubes.append(tuple((mask >> i) & 1 for i in range(n)))

    if not cubes:
        return GateSum.from_const(0)
    if len(cubes) == (1 << n):
        return GateSum.from_const(1)

    # Disjoint cube merging: if two cubes differ in exactly 1 position (0 vs 1) and
    # match everywhere else, merge them into a single cube with -1 (don't-care) there.
    # Because we replace BOTH cubes with their union, mutual exclusivity is 100% preserved!
    changed = True
    while changed:
        changed = False
        used = [False] * len(cubes)
        next_cubes: List[Tuple[int, ...]] = []
        cube_to_idx = {c: idx for idx, c in enumerate(cubes)}
        for idx, c in enumerate(cubes):
            if used[idx]:
                continue
            merged = False
            for pos in range(n):
                if c[pos] in (0, 1):
                    partner = c[:pos] + (1 - c[pos],) + c[pos + 1 :]
                    p_idx = cube_to_idx.get(partner)
                    if p_idx is not None and not used[p_idx]:
                        used[idx] = True
                        used[p_idx] = True
                        next_cubes.append(c[:pos] + (-1,) + c[pos + 1 :])
                        changed = True
                        merged = True
                        break
            if not merged:
                used[idx] = True
                next_cubes.append(c)
        cubes = next_cubes

    out = GateSum.from_const(0)
    for c in cubes:
        lits = [(vars_union[i], c[i] == 1) for i in range(n) if c[i] != -1]
        if not lits:
            return GateSum.from_const(1)
        out = out.add(_literals_to_and_gate(lits))
    return out


def _gate_as_conjunction_of_literals(g: LinearGate) -> Optional[List[Tuple[str, bool]]]:
    """Check if a LinearGate is equivalent to a conjunction of literals (x1 & ~x2 & ...)."""
    if not g.terms:
        return None
    if all(abs(w) == 1 for _, w in g.terms):
        n_pos = sum(1 for _, w in g.terms if w == 1)
        if g.min_sum == n_pos:
            return [(v, w == 1) for v, w in g.terms]
    return None


def _and_gatesums(a: GateSum, b: GateSum) -> GateSum:
    """Exact product a * b for two {0, 1}-valued GateSums."""
    out = GateSum.from_const(0)
    if a.const != 0 and b.const != 0:
        out = out.add(GateSum.from_const(a.const * b.const))
    if a.const != 0:
        for gb, cb in b.terms.items():
            out = out.add(GateSum.from_gate(gb), scale=a.const * cb)
    if b.const != 0:
        for ga, ca in a.terms.items():
            out = out.add(GateSum.from_gate(ga), scale=b.const * ca)
    for ga, ca in a.terms.items():
        for gb, cb in b.terms.items():
            prod = _fuse_two_gates_and(ga, gb)
            if prod is None:
                raise NotImplementedError(
                    f"Cannot fuse general non-literal AND of two Threshold gates in 1 MLP layer: "
                    f"{ga} AND {gb}. Consider rewriting using literals or a 2-layer block."
                )
            out = out.add(prod, scale=ca * cb)
    return out


def lower_expr(e: Expr) -> GateSum:
    """Lower any IR Expr into a compact, exact {0, 1}-valued GateSum."""
    if isinstance(e, Const):
        return GateSum.from_const(e.value)

    if isinstance(e, BitRef):
        return GateSum.from_gate(LinearGate.make({e.name: 1}, 1))

    if isinstance(e, NotExpr):
        return lower_expr(e.child).negate_bool()

    if isinstance(e, Threshold):
        w: Dict[str, int] = {}
        min_sum = e.min_sum
        for child, weight in e.terms:
            lit = _as_literal(child)
            if lit is None:
                raise ValueError(f"Threshold terms must be BitRef or ~BitRef, got {child}")
            var, pos = lit
            if pos:
                w[var] = w.get(var, 0) + weight
            else:
                # weight * (1 - var) = weight - weight * var
                w[var] = w.get(var, 0) - weight
                min_sum -= weight
        return GateSum.from_gate(LinearGate.make(w, min_sum))

    if isinstance(e, AndExpr):
        lits = _collect_and_literals(e)
        if lits is not None:
            return _literals_to_and_gate(lits)
        # Fast path: one side is pure literals -> fuse cleanly
        ll = _collect_and_literals(e.left)
        if ll is not None:
            return _and_gatesum_with_literals(lower_expr(e.right), ll)
        rl = _collect_and_literals(e.right)
        if rl is not None:
            return _and_gatesum_with_literals(lower_expr(e.left), rl)
        return _and_gatesums(lower_expr(e.left), lower_expr(e.right))

    if isinstance(e, DisjointOrExpr):
        acc = GateSum.from_const(0)
        for ch in e.children:
            acc = acc.add(lower_expr(ch))
        return acc

    if isinstance(e, OrExpr):
        lits = _collect_or_literals(e)
        if lits is not None:
            return _literals_to_or_gate(lits)
        # Exact inclusion-exclusion: A | B = A + B - (A & B)
        # Automatically simplifies to A + B when A & B is a contradiction (e.g. Mux, XOR, one-hot)!
        ga = lower_expr(e.left)
        gb = lower_expr(e.right)
        inter = _and_gatesums(ga, gb)
        return ga.add(gb).add(inter, scale=-1)

    raise TypeError(f"Unsupported Expr type: {type(e)}")


# ---------------------------------------------------------------------------
# Compiled Transformer Artifact
# ---------------------------------------------------------------------------

@dataclass
class CompiledLayer:
    """One compiled standard Transformer layer (Multi-Head Attention + 1-Layer ReLU MLP)."""
    n_heads: int
    d_k: int
    d_v: int
    d_mlp: int
    W_Q: np.ndarray                   # (n_heads, d_model, d_k)
    W_K: np.ndarray                   # (n_heads, d_model, d_k)
    W_V: np.ndarray                   # (n_heads, d_model, d_v)
    W_O: np.ndarray                   # (n_heads, d_v, d_model)
    W1: np.ndarray                    # (d_model, d_mlp)
    b1: np.ndarray                    # (d_mlp,)
    W2: np.ndarray                    # (d_mlp, d_model)
    b2: np.ndarray                    # (d_model,)
    raw_gates: int
    unique_gates_after_cse: int
    clear_neurons: int

    def param_count(self) -> int:
        return int(
            self.W_Q.size + self.W_K.size + self.W_V.size + self.W_O.size
            + self.W1.size + self.b1.size + self.W2.size + self.b2.size
        )

    def nonzero_count(self) -> int:
        return int(sum(
            np.count_nonzero(a)
            for a in (self.W_Q, self.W_K, self.W_V, self.W_O, self.W1, self.b1, self.W2, self.b2)
        ))


@dataclass
class CompiledTransformer:
    """
    100% standard Looped Transformer weights (no custom ops).
    Supports 1 or more stacked layers inside the repeated loop block.
    All arrays are float64 (and can be cast to float32 for PyTorch/NumPy execution).
    """
    name: str
    geometry: str
    vocab: List[str]
    d_model: int
    n_heads: int
    d_k: int
    d_v: int
    d_mlp: int
    max_grid_size: int
    attn_margin: float

    # Register map for full interpretability!
    slot_to_idx: Dict[str, int]
    idx_to_slot: List[str]

    # Embeddings
    emb_char: np.ndarray              # (V, d_model)
    emb_row: Optional[np.ndarray]     # (max_grid_size, d_model) for 2d
    emb_col: Optional[np.ndarray]     # (max_grid_size, d_model) for 2d
    emb_pos: Optional[np.ndarray]     # (max_grid_size, d_model) for 1d
    null_token: np.ndarray            # (d_model,) frozen sentinel token

    # Stacked layers inside the loop block
    layers: List[CompiledLayer]

    # Readout
    W_out: np.ndarray                 # (d_model, V)
    b_out: np.ndarray                 # (V,)

    # Compilation stats
    stats: Dict[str, int]

    # Backwards-compatible properties for layer 0
    @property
    def W_Q(self) -> np.ndarray: return self.layers[0].W_Q
    @property
    def W_K(self) -> np.ndarray: return self.layers[0].W_K
    @property
    def W_V(self) -> np.ndarray: return self.layers[0].W_V
    @property
    def W_O(self) -> np.ndarray: return self.layers[0].W_O
    @property
    def W1(self) -> np.ndarray: return self.layers[0].W1
    @property
    def b1(self) -> np.ndarray: return self.layers[0].b1
    @property
    def W2(self) -> np.ndarray: return self.layers[0].W2
    @property
    def b2(self) -> np.ndarray: return self.layers[0].b2

    def total_params(self) -> int:
        """Total parameter count (all loop layers + embeddings + readout)."""
        total = (
            self.emb_char.size
            + (self.emb_row.size if self.emb_row is not None else 0)
            + (self.emb_col.size if self.emb_col is not None else 0)
            + (self.emb_pos.size if self.emb_pos is not None else 0)
            + self.block_params()
            + self.W_out.size + self.b_out.size
        )
        return int(total)

    def block_params(self) -> int:
        """Parameter count of the looped transformer block alone (all Attn + MLP layers)."""
        return int(sum(l.param_count() for l in self.layers))

    def nonzero_params(self) -> int:
        """Number of non-zero weights across the entire compiled network."""
        total = (
            np.count_nonzero(self.emb_char)
            + (np.count_nonzero(self.emb_row) if self.emb_row is not None else 0)
            + (np.count_nonzero(self.emb_col) if self.emb_col is not None else 0)
            + (np.count_nonzero(self.emb_pos) if self.emb_pos is not None else 0)
            + sum(l.nonzero_count() for l in self.layers)
            + np.count_nonzero(self.W_out) + np.count_nonzero(self.b_out)
        )
        return int(total)

    def summary(self) -> str:
        """One-line human-readable summary of architecture and sparsity."""
        tot = self.total_params()
        nz = self.nonzero_params()
        sp = 100.0 * (1.0 - nz / max(1, tot))
        return (
            f"{self.name}: {len(self.layers)}L, {self.n_heads}H, D={self.d_model}, "
            f"{nz:,}/{tot:,} nonzeros ({sp:.1f}% sparse)"
        )

    def to_pytorch(self, dtype=None):
        """Return a standard PyTorch `nn.Module` (`LoopedTransformerRuntime`) holding these exact weights."""
        import torch
        from .runtime import LoopedTransformerRuntime
        return LoopedTransformerRuntime(self, dtype=dtype or torch.float64)

    def save(self, path: str) -> None:
        """Save this compiled Looped Transformer to disk (`.pt`) for later reload via `CompiledTransformer.load`."""
        from dataclasses import asdict
        import torch
        torch.save(asdict(self), path)

    @classmethod
    def load(cls, path: str) -> "CompiledTransformer":
        """Load a compiled Looped Transformer previously saved with `.save(path)`."""
        import torch
        try:
            d = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            d = torch.load(path, map_location="cpu")
        d = dict(d)
        d["layers"] = [CompiledLayer(**ld) for ld in d["layers"]]
        return cls(**d)

    def __call__(self, inputs, num_loops: int = 64, tol: float = 1e-9, return_logits: bool = False, steps: Optional[int] = None):
        """Alias for `.run(...)` so compiled Transformers are directly callable like PyTorch models."""
        return self.run(inputs, num_loops=num_loops, tol=tol, return_logits=return_logits, steps=steps)

    def run(self, inputs, num_loops: int = 64, tol: float = 1e-9, return_logits: bool = False, steps: Optional[int] = None):
        """
        One-line execution wrapper over `LoopedTransformerRuntime`.

        Accepts:
          - 2D list of strings (e.g. `["#####", "#S..#", "#..G#", "#####"]`) -> returns list of strings
          - 1D string (e.g. `"abbc"`) -> returns decoded string
          - 1D/2D/3D `torch.Tensor`, `np.ndarray`, or nested int lists -> returns decoded `torch.Tensor`
        """
        if steps is not None:
            num_loops = steps
        import torch
        from .runtime import LoopedTransformerRuntime

        rt = LoopedTransformerRuntime(self)
        c2i = {ch: i for i, ch in enumerate(self.vocab)}
        is_str_2d = (
            isinstance(inputs, (list, tuple))
            and len(inputs) > 0
            and isinstance(inputs[0], str)
        )
        is_str_1d = isinstance(inputs, str)

        if is_str_2d:
            grid = torch.tensor([[c2i[c] for c in row] for row in inputs], dtype=torch.long).unsqueeze(0)
            logits = rt.forward(grid, num_loops=num_loops, early_stop_tol=tol)
            if return_logits:
                return logits[0].reshape(len(inputs), len(inputs[0]), -1)
            pred = logits[0].argmax(dim=-1).reshape(len(inputs), len(inputs[0])).tolist()
            return ["".join(self.vocab[idx] for idx in row) for row in pred]

        if is_str_1d:
            seq = torch.tensor([[c2i[c] for c in inputs]], dtype=torch.long)
            logits = rt.forward(seq, num_loops=num_loops, early_stop_tol=tol)
            if return_logits:
                return logits[0]
            pred = logits[0].argmax(dim=-1).tolist()
            return "".join(self.vocab[idx] for idx in pred)

        x = inputs if isinstance(inputs, torch.Tensor) else torch.as_tensor(inputs, dtype=torch.long)
        squeezed = False
        if self.geometry == "2d" and x.ndim == 2:
            x = x.unsqueeze(0)
            squeezed = True
        elif self.geometry == "1d" and x.ndim == 1:
            x = x.unsqueeze(0)
            squeezed = True

        logits = rt.forward(x, num_loops=num_loops, early_stop_tol=tol)
        if return_logits:
            return logits[0] if squeezed else logits
        pred = logits.argmax(dim=-1)
        if self.geometry == "2d":
            pred = pred.reshape(x.shape)
        return pred[0] if squeezed else pred

def compile_program(prog: Program) -> CompiledTransformer:
    """
    Deterministically compile a declarative `Program` into exact standard
    Looped Transformer weights with CSE optimization and guaranteed +/-0.5 snapping margins.
    """
    # -----------------------------------------------------------------------
    # Pass 1: Register Allocation
    # -----------------------------------------------------------------------
    idx_to_slot: List[str] = []
    if prog.geometry == "2d":
        idx_to_slot.extend(["__const_1", "__pos_r", "__pos_c", "__pos_r2c2", "__is_null"])
        if "row" in prog.used_groups:
            idx_to_slot.append("__pos_r2")
        if "col" in prog.used_groups:
            idx_to_slot.append("__pos_c2")
        if "box3" in prog.used_groups:
            idx_to_slot.extend(["__box_r", "__box_c", "__box_r2c2"])
        for b in range(prog.pos_bit_width_2d):
            idx_to_slot.append(f"__r_b{b}")
        for b in range(prog.pos_bit_width_2d):
            idx_to_slot.append(f"__c_b{b}")
    else:
        idx_to_slot.extend(["__const_1", "__pos", "__pos2", "__is_null"])
        for b in range(prog.pos_bit_width):
            idx_to_slot.append(f"__pos_b{b}")

    for name in prog.input_flags:
        idx_to_slot.append(name)
    for name in prog.state_order:
        idx_to_slot.append(name)
    for bname in prog.buffer_names:
        idx_to_slot.append(bname)

    slot_to_idx = {name: i for i, name in enumerate(idx_to_slot)}
    d_model = len(idx_to_slot)
    V = len(prog.vocab)
    G = prog.max_grid_size

    # Embeddings
    emb_char = np.zeros((V, d_model), dtype=np.float64)
    emb_char[:, slot_to_idx["__const_1"]] = 1.0
    for name, cids in prog.input_flags.items():
        for cid in cids:
            emb_char[cid, slot_to_idx[name]] = 1.0
    for name, cids in prog.state_inits.items():
        for cid in cids:
            emb_char[cid, slot_to_idx[name]] = 1.0

    null_token = np.zeros((d_model,), dtype=np.float64)
    null_token[slot_to_idx["__is_null"]] = 1.0

    emb_row = emb_col = emb_pos = None
    if prog.geometry == "2d":
        emb_row = np.zeros((G, d_model), dtype=np.float64)
        emb_col = np.zeros((G, d_model), dtype=np.float64)
        coords = np.arange(G, dtype=np.float64)
        emb_row[:, slot_to_idx["__pos_r"]] = coords
        emb_row[:, slot_to_idx["__pos_r2c2"]] = coords ** 2
        emb_col[:, slot_to_idx["__pos_c"]] = coords
        emb_col[:, slot_to_idx["__pos_r2c2"]] = coords ** 2
        if "row" in prog.used_groups:
            emb_row[:, slot_to_idx["__pos_r2"]] = coords ** 2
        if "col" in prog.used_groups:
            emb_col[:, slot_to_idx["__pos_c2"]] = coords ** 2
        if "box3" in prog.used_groups:
            bcoords = np.floor(coords / 3.0)
            emb_row[:, slot_to_idx["__box_r"]] = bcoords
            emb_row[:, slot_to_idx["__box_r2c2"]] = bcoords ** 2
            emb_col[:, slot_to_idx["__box_c"]] = bcoords
            emb_col[:, slot_to_idx["__box_r2c2"]] = bcoords ** 2
        for b in range(prog.pos_bit_width_2d):
            bits_g = ((np.arange(G) >> b) & 1).astype(np.float64)
            emb_row[:, slot_to_idx[f"__r_b{b}"]] = bits_g
            emb_col[:, slot_to_idx[f"__c_b{b}"]] = bits_g
    else:
        emb_pos = np.zeros((G, d_model), dtype=np.float64)
        coords = np.arange(G, dtype=np.float64)
        emb_pos[:, slot_to_idx["__pos"]] = coords
        emb_pos[:, slot_to_idx["__pos2"]] = coords ** 2
        for b in range(prog.pos_bit_width):
            emb_pos[:, slot_to_idx[f"__pos_b{b}"]] = ((np.arange(G) >> b) & 1).astype(np.float64)

    # -----------------------------------------------------------------------
    # Pass 2 & 3: Compile each stacked layer inside the loop block
    # -----------------------------------------------------------------------
    M = float(prog.attn_margin)
    compiled_layers: List[CompiledLayer] = []
    for layer_spec in prog.layers:
        compiled_layers.append(_compile_single_layer(prog, layer_spec, slot_to_idx, d_model, M))

    # -----------------------------------------------------------------------
    # Pass 4: Readout Synthesis
    # -----------------------------------------------------------------------
    W_out = np.zeros((d_model, V), dtype=np.float64)
    b_out = np.zeros((V,), dtype=np.float64)
    for cid, (bias, w_list) in prog.readout_rules.items():
        b_out[cid] = bias
        for rname, w in w_list:
            W_out[slot_to_idx[rname], cid] += w

    total_raw = sum(l.raw_gates for l in compiled_layers)
    total_uniq = sum(l.unique_gates_after_cse for l in compiled_layers)
    total_clear = sum(l.clear_neurons for l in compiled_layers)

    stats = {
        "n_layers": len(compiled_layers),
        "d_model": d_model,
        "n_heads": compiled_layers[0].n_heads,
        "d_k": compiled_layers[0].d_k,
        "d_v": compiled_layers[0].d_v,
        "d_mlp": sum(l.d_mlp for l in compiled_layers),
        "raw_gates": total_raw,
        "unique_gates_after_cse": total_uniq,
        "cse_gates_saved": total_raw - total_uniq,
        "clear_neurons": total_clear,
    }

    return CompiledTransformer(
        name=prog.name,
        geometry=prog.geometry,
        vocab=list(prog.vocab),
        d_model=d_model,
        n_heads=compiled_layers[0].n_heads,
        d_k=compiled_layers[0].d_k,
        d_v=compiled_layers[0].d_v,
        d_mlp=sum(l.d_mlp for l in compiled_layers),
        max_grid_size=G,
        attn_margin=M,
        slot_to_idx=slot_to_idx,
        idx_to_slot=idx_to_slot,
        emb_char=emb_char,
        emb_row=emb_row,
        emb_col=emb_col,
        emb_pos=emb_pos,
        null_token=null_token,
        layers=compiled_layers,
        W_out=W_out,
        b_out=b_out,
        stats=stats,
    )


def _compile_single_layer(
    prog: Program, layer_spec, slot_to_idx: Dict[str, int], d_model: int, M: float
) -> CompiledLayer:
    """Compile one (Attention + MLP) LayerSpec into exact weights."""
    all_reads = (
        [("2d", r) for r in layer_spec.reads_2d]
        + [("1d", r) for r in layer_spec.reads_1d]
        + [("group", r) for r in layer_spec.reads_group]
        + [("group_bits", r) for r in layer_spec.reads_group_bits]
        + [("global", r) for r in layer_spec.reads_global]
        + [("match", r) for r in layer_spec.reads_match]
        + [("first", r) for r in layer_spec.reads_first]
        + [("argmin", r) for r in layer_spec.reads_argmin]
    )
    n_heads = max(len(all_reads), 1)

    def _head_dk(kind: str, rd) -> int:
        if kind == "2d":
            return 5
        if kind == "1d":
            return 4
        if kind == "group":
            return 6 if rd.group_name == "box3" else 5
        if kind == "group_bits":
            return len(rd.group_bits) + 3
        if kind == "global":
            return 3
        if kind == "match":
            return len(rd.query_bits) + 2
        if kind == "first":
            return 5 if prog.geometry == "2d" else 4
        if kind == "argmin":
            return len(rd.score_bits) + (5 if prog.geometry == "2d" else 4)
        return 1

    d_k = max((_head_dk(k, r) for k, r in all_reads), default=1)
    d_v = max((len(r.fields) for _, r in all_reads), default=1)
    scale_q = math.sqrt(d_k)

    W_Q = np.zeros((n_heads, d_model, d_k), dtype=np.float64)
    W_K = np.zeros((n_heads, d_model, d_k), dtype=np.float64)
    W_V = np.zeros((n_heads, d_model, d_v), dtype=np.float64)
    W_O = np.zeros((n_heads, d_v, d_model), dtype=np.float64)

    i_c1 = slot_to_idx["__const_1"]
    i_null = slot_to_idx["__is_null"]

    for h, (kind, rd) in enumerate(all_reads):
        if kind == "2d":
            i_r = slot_to_idx["__pos_r"]
            i_c = slot_to_idx["__pos_c"]
            i_r2c2 = slot_to_idx["__pos_r2c2"]
            dr, dc = float(rd.dr), float(rd.dc)
            W_Q[h, i_r2c2, 0] = -M * scale_q
            W_Q[h, i_r, 0] = -2.0 * M * dr * scale_q
            W_Q[h, i_c, 0] = -2.0 * M * dc * scale_q
            W_Q[h, i_c1, 0] = -M * (dr * dr + dc * dc) * scale_q
            W_Q[h, i_r, 1] = 2.0 * M * scale_q
            W_Q[h, i_c1, 1] = 2.0 * M * dr * scale_q
            W_Q[h, i_c, 2] = 2.0 * M * scale_q
            W_Q[h, i_c1, 2] = 2.0 * M * dc * scale_q
            W_Q[h, i_c1, 3] = -M * scale_q
            W_Q[h, i_c1, 4] = -0.5 * M * scale_q
            W_Q[h, i_null, 4] = M * scale_q

            W_K[h, i_c1, 0] = 1.0
            W_K[h, i_r, 1] = 1.0
            W_K[h, i_c, 2] = 1.0
            W_K[h, i_r2c2, 3] = 1.0
            W_K[h, i_null, 4] = 1.0

        elif kind == "1d":
            i_p = slot_to_idx["__pos"]
            i_p2 = slot_to_idx["__pos2"]
            dp = float(rd.delta)
            W_Q[h, i_p2, 0] = -M * scale_q
            W_Q[h, i_p, 0] = -2.0 * M * dp * scale_q
            W_Q[h, i_c1, 0] = -M * (dp * dp) * scale_q
            W_Q[h, i_p, 1] = 2.0 * M * scale_q
            W_Q[h, i_c1, 1] = 2.0 * M * dp * scale_q
            W_Q[h, i_c1, 2] = -M * scale_q
            W_Q[h, i_c1, 3] = -0.5 * M * scale_q
            W_Q[h, i_null, 3] = M * scale_q

            W_K[h, i_c1, 0] = 1.0
            W_K[h, i_p, 1] = 1.0
            W_K[h, i_p2, 2] = 1.0
            W_K[h, i_null, 3] = 1.0

        elif kind == "group":
            i_flag = slot_to_idx[rd.flag]
            if rd.group_name in ("row", "col"):
                ig = slot_to_idx["__pos_r" if rd.group_name == "row" else "__pos_c"]
                ig2 = slot_to_idx["__pos_r2" if rd.group_name == "row" else "__pos_c2"]
                W_Q[h, ig2, 0] = -2.0 * M * scale_q
                W_Q[h, i_c1, 0] = -M * scale_q
                W_Q[h, ig, 1] = 4.0 * M * scale_q
                W_Q[h, i_c1, 2] = -2.0 * M * scale_q
                W_Q[h, i_c1, 3] = M * scale_q
                W_Q[h, i_c1, 4] = -0.5 * M * scale_q
                W_Q[h, i_null, 4] = M * scale_q

                W_K[h, i_c1, 0] = 1.0
                W_K[h, ig, 1] = 1.0
                W_K[h, ig2, 2] = 1.0
                W_K[h, i_flag, 3] = 1.0
                W_K[h, i_null, 4] = 1.0
            else:  # "box3"
                ibr = slot_to_idx["__box_r"]
                ibc = slot_to_idx["__box_c"]
                ib2 = slot_to_idx["__box_r2c2"]
                W_Q[h, ib2, 0] = -2.0 * M * scale_q
                W_Q[h, i_c1, 0] = -M * scale_q
                W_Q[h, ibr, 1] = 4.0 * M * scale_q
                W_Q[h, ibc, 2] = 4.0 * M * scale_q
                W_Q[h, i_c1, 3] = -2.0 * M * scale_q
                W_Q[h, i_c1, 4] = M * scale_q
                W_Q[h, i_c1, 5] = -0.5 * M * scale_q
                W_Q[h, i_null, 5] = M * scale_q

                W_K[h, i_c1, 0] = 1.0
                W_K[h, ibr, 1] = 1.0
                W_K[h, ibc, 2] = 1.0
                W_K[h, ib2, 3] = 1.0
                W_K[h, i_flag, 4] = 1.0
                W_K[h, i_null, 5] = 1.0

        elif kind == "group_bits":
            # Score = -2M * sum_b (g_q,b - g_k,b)^2 - M * (1 - flag')
            # Same group & flag'=1 -> 0; flag'=0 -> -M; diff group <= -2M; NULL -> -0.5M
            K = len(rd.group_bits)
            i_flag = slot_to_idx[rd.flag]
            for b, gb in enumerate(rd.group_bits):
                ig = slot_to_idx[gb]
                W_Q[h, ig, b] = 4.0 * M * scale_q
                W_Q[h, i_c1, b] = -2.0 * M * scale_q
                W_K[h, ig, b] = 1.0
                W_Q[h, ig, K] += -2.0 * M * scale_q
            W_Q[h, i_c1, K] += -M * scale_q
            W_K[h, i_c1, K] = 1.0
            W_Q[h, i_c1, K + 1] = M * scale_q
            W_K[h, i_flag, K + 1] = 1.0
            W_Q[h, i_c1, K + 2] = -0.5 * M * scale_q
            W_Q[h, i_null, K + 2] = M * scale_q
            W_K[h, i_null, K + 2] = 1.0

        elif kind == "argmin":
            # Dynamic argmin over unsigned K-bit integer score_bits (LSB-first), tie-broken by pos!
            # Score = -M_big*(1 - flag') - score_step * sum_b 2^b * s_b' - pos_step * pos'
            K = len(rd.score_bits)
            i_flag = slot_to_idx[rd.flag]
            pos_step = 20.0
            G = prog.max_grid_size
            max_pos = G if prog.geometry == "1d" else G * G
            score_step = pos_step * max_pos + 25.0
            max_score_val = (1 << K) - 1
            M_big = max(M, 2.0 * (score_step * max_score_val + pos_step * max_pos) + 100.0)

            W_Q[h, i_c1, 0] = -M_big * scale_q
            W_K[h, i_c1, 0] = 1.0
            W_Q[h, i_c1, 1] = M_big * scale_q
            W_K[h, i_flag, 1] = 1.0
            for b, sb in enumerate(rd.score_bits):
                W_Q[h, i_c1, 2 + b] = -score_step * float(1 << b) * scale_q
                W_K[h, slot_to_idx[sb], 2 + b] = 1.0
            if prog.geometry == "1d":
                W_Q[h, i_c1, 2 + K] = -pos_step * scale_q
                W_K[h, slot_to_idx["__pos"], 2 + K] = 1.0
                null_ch = 3 + K
            else:
                W_Q[h, i_c1, 2 + K] = -pos_step * G * scale_q
                W_K[h, slot_to_idx["__pos_r"], 2 + K] = 1.0
                W_Q[h, i_c1, 3 + K] = -pos_step * scale_q
                W_K[h, slot_to_idx["__pos_c"], 3 + K] = 1.0
                null_ch = 4 + K
            W_Q[h, i_c1, null_ch] = -0.5 * M_big * scale_q
            W_Q[h, i_null, null_ch] = M_big * scale_q
            W_K[h, i_null, null_ch] = 1.0

        elif kind == "global":
            i_flag = slot_to_idx[rd.flag]
            W_Q[h, i_c1, 0] = -M * scale_q
            W_Q[h, i_c1, 1] = M * scale_q
            W_Q[h, i_c1, 2] = -0.5 * M * scale_q
            W_Q[h, i_null, 2] = M * scale_q

            W_K[h, i_c1, 0] = 1.0
            W_K[h, i_flag, 1] = 1.0
            W_K[h, i_null, 2] = 1.0

        elif kind == "match":
            K = len(rd.query_bits)
            for b, (qb, kb) in enumerate(zip(rd.query_bits, rd.key_bits)):
                iq = slot_to_idx[qb]
                ik = slot_to_idx[kb]
                W_Q[h, iq, b] = 2.0 * M * scale_q
                W_Q[h, i_c1, b] = -M * scale_q
                W_K[h, ik, b] = 1.0
                W_Q[h, iq, K] += -M * scale_q
            W_K[h, i_c1, K] = 1.0
            W_Q[h, i_c1, K + 1] = -0.5 * M * scale_q
            W_Q[h, i_null, K + 1] = M * scale_q
            W_K[h, i_null, K + 1] = 1.0

        elif kind == "first":
            # Exact argmin position among tokens with flag == 1!
            # Real token j score = -M_big*(1 - flag_j) - step * lin_pos_j
            # NULL score = -0.5 * M_big  (so any matching token beats NULL, NULL beats all non-matching!)
            i_flag = slot_to_idx[rd.flag]
            step = 25.0
            if prog.geometry == "1d":
                i_p = slot_to_idx["__pos"]
                M_big = max(M, 2.0 * step * prog.max_grid_size + 100.0)
                W_Q[h, i_c1, 0] = -M_big * scale_q
                W_Q[h, i_c1, 1] = M_big * scale_q
                W_Q[h, i_c1, 2] = -step * scale_q
                W_Q[h, i_c1, 3] = -0.5 * M_big * scale_q
                W_Q[h, i_null, 3] = M_big * scale_q

                W_K[h, i_c1, 0] = 1.0
                W_K[h, i_flag, 1] = 1.0
                W_K[h, i_p, 2] = 1.0
                W_K[h, i_null, 3] = 1.0
            else:
                i_r = slot_to_idx["__pos_r"]
                i_c = slot_to_idx["__pos_c"]
                G = prog.max_grid_size
                M_big = max(M, 2.0 * step * (G * G) + 100.0)
                W_Q[h, i_c1, 0] = -M_big * scale_q
                W_Q[h, i_c1, 1] = M_big * scale_q
                W_Q[h, i_c1, 2] = -step * G * scale_q
                W_Q[h, i_c1, 3] = -step * scale_q
                W_Q[h, i_c1, 4] = -0.5 * M_big * scale_q
                W_Q[h, i_null, 4] = M_big * scale_q

                W_K[h, i_c1, 0] = 1.0
                W_K[h, i_flag, 1] = 1.0
                W_K[h, i_r, 2] = 1.0
                W_K[h, i_c, 3] = 1.0
                W_K[h, i_null, 4] = 1.0

        for j, fn in enumerate(rd.fields):
            W_V[h, slot_to_idx[fn], j] = 1.0
            W_O[h, j, slot_to_idx[f"{rd.head_name}.{fn}"]] = 1.0

    # Pass 3: MLP Gate Lowering + CSE + Automatic Residual Delta & Buffer Clear
    raw_gate_count = 0
    unique_gates: Dict[LinearGate, int] = {}
    gate_list: List[LinearGate] = []
    delta_specs: Dict[str, Tuple[int, Dict[LinearGate, int], bool]] = {}

    for rname in prog.state_order:
        if rname not in layer_spec.updates:
            continue
        expr = layer_spec.updates[rname]
        if isinstance(expr, OrExpr):
            if isinstance(expr.left, BitRef) and expr.left.name == rname:
                gs = lower_expr(expr.right & ~BitRef(rname))
                need_clear = False
            elif isinstance(expr.right, BitRef) and expr.right.name == rname:
                gs = lower_expr(expr.left & ~BitRef(rname))
                need_clear = False
            else:
                gs = lower_expr(expr)
                need_clear = True
        else:
            gs = lower_expr(expr)
            need_clear = True

        self_gate = LinearGate.make({rname: 1}, 1)
        if need_clear and gs.terms.get(self_gate, 0) == 1:
            new_terms = dict(gs.terms)
            del new_terms[self_gate]
            gs = GateSum(gs.const, new_terms)
            need_clear = False

        raw_gate_count += len(gs.terms)
        for g in gs.terms:
            if g not in unique_gates:
                unique_gates[g] = len(gate_list)
                gate_list.append(g)
        delta_specs[rname] = (gs.const, gs.terms, need_clear)

    clear_slots: List[str] = list(layer_spec.buffer_names)
    for rname, (_, _, need_clear) in delta_specs.items():
        if need_clear:
            clear_slots.append(rname)

    need_const_neuron = any(c != 0 for c, _, _ in delta_specs.values())

    n_snap_neurons = 2 * len(gate_list)
    n_clear_neurons = len(clear_slots)
    n_const_neurons = 1 if need_const_neuron else 0
    d_mlp = max(n_snap_neurons + n_clear_neurons + n_const_neurons, 1)

    W1 = np.zeros((d_model, d_mlp), dtype=np.float64)
    b1 = np.zeros((d_mlp,), dtype=np.float64)
    W2 = np.zeros((d_mlp, d_model), dtype=np.float64)
    b2 = np.zeros((d_model,), dtype=np.float64)

    NULL_SUPPRESS = -100.0

    for p_idx, g in enumerate(gate_list):
        n_pos = 2 * p_idx
        n_neg = 2 * p_idx + 1
        bias_base = -2.0 * g.min_sum + 1.5
        for var, w in g.terms:
            vi = slot_to_idx[var]
            W1[vi, n_pos] = 2.0 * w
            W1[vi, n_neg] = 2.0 * w
        b1[n_pos] = bias_base
        b1[n_neg] = bias_base - 1.0
        W1[i_null, n_pos] = NULL_SUPPRESS - abs(bias_base)
        W1[i_null, n_neg] = NULL_SUPPRESS - abs(bias_base - 1.0)

    for rname, (c_delta, terms, _) in delta_specs.items():
        ri = slot_to_idx[rname]
        for g, coeff in terms.items():
            p_idx = unique_gates[g]
            W2[2 * p_idx, ri] += float(coeff)
            W2[2 * p_idx + 1, ri] -= float(coeff)

    offset = n_snap_neurons
    for k, sname in enumerate(clear_slots):
        ni = offset + k
        si = slot_to_idx[sname]
        W1[si, ni] = 1.0
        W1[i_null, ni] = NULL_SUPPRESS
        W2[ni, si] = -1.0

    if need_const_neuron:
        ni = n_snap_neurons + n_clear_neurons
        W1[i_c1, ni] = 1.0
        W1[i_null, ni] = NULL_SUPPRESS
        for rname, (c_delta, _, _) in delta_specs.items():
            if c_delta != 0:
                W2[ni, slot_to_idx[rname]] += float(c_delta)

    return CompiledLayer(
        n_heads=n_heads,
        d_k=d_k,
        d_v=d_v,
        d_mlp=d_mlp,
        W_Q=W_Q,
        W_K=W_K,
        W_V=W_V,
        W_O=W_O,
        W1=W1,
        b1=b1,
        W2=W2,
        b2=b2,
        raw_gates=raw_gate_count,
        unique_gates_after_cse=len(gate_list),
        clear_neurons=n_clear_neurons,
    )
