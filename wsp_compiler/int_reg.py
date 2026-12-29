"""
Multi-bit Unsigned Integer Register (`IntReg`) built cleanly on top of binary IR `Expr`s.

Provides high-level integer comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`),
increment / addition, and conditional `IntMux(cond, a, b)` — all lowering
deterministically to exact binary `Expr` lists for our Looped Transformer compiler!
"""

from __future__ import annotations
from typing import Dict, List, Sequence, Tuple, Union
from .ir import Expr, BitRef, Const, Mux, AllOf, AnyOf, DisjointOr, Threshold, _as_expr


def _make_threshold(weights: Dict[BitRef, int], min_sum: int) -> Expr:
    """Build a canonical Threshold gate from a {BitRef: int} weight dict."""
    terms = tuple((b, w) for b, w in weights.items() if w != 0)
    if not terms:
        return Const(1 if 0 >= min_sum else 0)
    lo = sum(w for _, w in terms if w < 0)
    hi = sum(w for _, w in terms if w > 0)
    if lo >= min_sum:
        return Const(1)
    if hi < min_sum:
        return Const(0)
    return Threshold(terms, min_sum)


class IntExpr:
    """An unsigned k-bit integer represented as LSB-first binary `Expr`s: bits[0] = 2^0, ..."""

    def __init__(self, bits: Sequence[Expr]):
        if len(bits) == 0:
            raise ValueError("IntExpr must have at least 1 bit")
        self.bits: Tuple[Expr, ...] = tuple(_as_expr(b) for b in bits)

    @property
    def width(self) -> int:
        return len(self.bits)

    @staticmethod
    def const(value: int, width: int) -> "IntExpr":
        # Supports both unsigned [0, 2^w - 1] and two's-complement signed [-2^(w-1), 2^(w-1) - 1]!
        lo, hi = -(1 << (width - 1)), (1 << width) - 1
        if value < lo or value > hi:
            raise ValueError(f"Constant {value} does not fit in {width} bits (signed or unsigned)")
        masked = value & ((1 << width) - 1)
        return IntExpr([Const((masked >> b) & 1) for b in range(width)])

    def signed_lt(self, other: Union["IntExpr", int]) -> Expr:
        """
        Exact two's-complement SIGNED `<` comparison in ONE SINGLE Threshold gate!
        Sign bit (MSB, k = width - 1) has weight -2^(w-1) instead of +2^(w-1).
        """
        o = self._coerce(other)
        if all(isinstance(x, (BitRef, Const)) for x in self.bits) and all(isinstance(x, (BitRef, Const)) for x in o.bits):
            terms = []
            min_sum = 1
            for k, (a, b) in enumerate(zip(self.bits, o.bits)):
                w = -(1 << k) if k == self.width - 1 else (1 << k)
                if isinstance(b, BitRef):
                    terms.append((b, w))
                else:
                    min_sum -= w * b.value
                if isinstance(a, BitRef):
                    terms.append((a, -w))
                else:
                    min_sum += w * a.value
            if not terms:
                return Const(1 if 0 >= min_sum else 0)
            return Threshold(tuple(terms), min_sum)
        # Fallback: flip MSBs and compare unsigned!
        a_flip = IntExpr(list(self.bits[:-1]) + [~self.bits[-1]])
        b_flip = IntExpr(list(o.bits[:-1]) + [~o.bits[-1]])
        return a_flip.lt(b_flip)

    def signed_gt(self, other: Union["IntExpr", int]) -> Expr:
        return self._coerce(other).signed_lt(self)

    def signed_le(self, other: Union["IntExpr", int]) -> Expr:
        return ~self.signed_gt(other)

    def signed_ge(self, other: Union["IntExpr", int]) -> Expr:
        return ~self.signed_lt(other)

    def neg(self) -> "IntExpr":
        """Two's-complement unary negation: -x = 0 - x."""
        return IntExpr.const(0, self.width).sub_mod(self)

    def _coerce(self, other: Union["IntExpr", int]) -> "IntExpr":
        if isinstance(other, IntExpr):
            if other.width != self.width:
                raise ValueError(f"Bit-width mismatch: {self.width} vs {other.width}")
            return other
        if isinstance(other, int):
            return IntExpr.const(other, self.width)
        raise TypeError(f"Expected IntExpr or int, got {type(other)}")

    def eq(self, other: Union["IntExpr", int]) -> Expr:
        o = self._coerce(other)
        bit_eqs = [((a & b) | (~a & ~b)) for a, b in zip(self.bits, o.bits)]
        return AllOf(*bit_eqs)

    def ne(self, other: Union["IntExpr", int]) -> Expr:
        return ~self.eq(other)

    def lt(self, other: Union["IntExpr", int]) -> Expr:
        """
        Exact unsigned `<` comparison!
        Fast path: if all bits are BitRef or Const, compiles into ONE SINGLE Threshold gate:
            sum_k (2^k * b_k - 2^k * a_k) >= 1  (just 2 ReLU neurons for ANY bit-width!)
        """
        o = self._coerce(other)
        if all(isinstance(x, (BitRef, Const)) for x in self.bits) and all(isinstance(x, (BitRef, Const)) for x in o.bits):
            terms = []
            min_sum = 1
            for k, (a, b) in enumerate(zip(self.bits, o.bits)):
                w = 1 << k
                if isinstance(b, BitRef):
                    terms.append((b, w))
                else:
                    min_sum -= w * b.value
                if isinstance(a, BitRef):
                    terms.append((a, -w))
                else:
                    min_sum += w * a.value
            if not terms:
                return Const(1 if 0 >= min_sum else 0)
            return Threshold(tuple(terms), min_sum)

        # Fallback for compound bit expressions: MSB-first lexicographic scan
        res: Expr = Const(0)
        for a, b in zip(self.bits, o.bits):
            less_here = ~a & b
            eq_here = (a & b) | (~a & ~b)
            res = less_here | (eq_here & res)
        return res

    def gt(self, other: Union["IntExpr", int]) -> Expr:
        return self._coerce(other).lt(self)

    def le(self, other: Union["IntExpr", int]) -> Expr:
        return ~self.gt(other)

    def ge(self, other: Union["IntExpr", int]) -> Expr:
        return ~self.lt(other)

    def add_mod(self, other: Union["IntExpr", int]) -> "IntExpr":
        """Unsigned addition modulo 2^width.

        Fast path when all bits are BitRef/Const: each output bit k is expressed
        directly via 3 linear Threshold gates over S_k = (a mod 2^(k+1)) + (b mod 2^(k+1)),
        avoiding exponential 2^n truth-table blowup and compiling 8-12 bit adders in <1 ms!
        """
        o = self._coerce(other)
        if all(isinstance(x, (BitRef, Const)) for x in self.bits) and all(isinstance(x, (BitRef, Const)) for x in o.bits):
            out: List[Expr] = []
            for k in range(self.width):
                weights: Dict[BitRef, int] = {}
                const_sum = 0
                for j in range(k + 1):
                    wj = 1 << j
                    for bit in (self.bits[j], o.bits[j]):
                        if isinstance(bit, BitRef):
                            weights[bit] = weights.get(bit, 0) + wj
                        else:
                            const_sum += wj * bit.value
                p = 1 << k
                # Bit k of S_k is 1 iff S_k in [p, 2p - 1] union [3p, 4p - 1]
                g1 = _make_threshold(weights, p - const_sum)
                g2 = _make_threshold(weights, 2 * p - const_sum)
                g3 = _make_threshold(weights, 3 * p - const_sum)
                out.append(DisjointOr(g1 & ~g2, g3))
            return IntExpr(out)

        out = []
        carry: Expr = Const(0)
        for a, b in zip(self.bits, o.bits):
            s = (a ^ b) ^ carry
            c_next = (a & b) | (carry & (a ^ b))
            out.append(s)
            carry = c_next
        return IntExpr(out)

    def sat_add(self, other: Union["IntExpr", int]) -> "IntExpr":
        """Saturating unsigned addition: clamps at 2^width - 1 (infinity) on overflow."""
        o = self._coerce(other)
        out: List[Expr] = []
        carry: Expr = Const(0)
        for a, b in zip(self.bits, o.bits):
            s = (a ^ b) ^ carry
            c_next = (a & b) | (carry & (a ^ b))
            out.append(s)
            carry = c_next
        # On overflow (final carry == 1), clamp all bits to 1 (2^width - 1)
        return IntExpr([b_bit | carry for b_bit in out])

    def sub_mod(self, other: Union["IntExpr", int]) -> "IntExpr":
        """Unsigned subtraction modulo 2^width (O(width) Threshold fast path for BitRef/Const)."""
        o = self._coerce(other)
        if all(isinstance(x, (BitRef, Const)) for x in self.bits) and all(isinstance(x, (BitRef, Const)) for x in o.bits):
            out: List[Expr] = []
            for k in range(self.width):
                weights: Dict[BitRef, int] = {}
                const_sum = 0
                for j in range(k + 1):
                    wj = 1 << j
                    a, b = self.bits[j], o.bits[j]
                    if isinstance(a, BitRef):
                        weights[a] = weights.get(a, 0) + wj
                    else:
                        const_sum += wj * a.value
                    if isinstance(b, BitRef):
                        weights[b] = weights.get(b, 0) - wj
                    else:
                        const_sum -= wj * b.value
                p = 1 << k
                # Bit k of (D_k mod 2p) is 1 iff D_k in [-p, -1] union [p, 2p - 1]
                g1 = _make_threshold(weights, -p - const_sum)
                g2 = _make_threshold(weights, 0 - const_sum)
                g3 = _make_threshold(weights, p - const_sum)
                out.append(DisjointOr(g1 & ~g2, g3))
            return IntExpr(out)

        out = []
        borrow: Expr = Const(0)
        for a, b in zip(self.bits, o.bits):
            d = (a ^ b) ^ borrow
            b_next = (~a & b) | (borrow & (~a | b))
            out.append(d)
            borrow = b_next
        return IntExpr(out)

    def __lt__(self, other: Union["IntExpr", int]) -> Expr:
        return self.lt(other)

    def __le__(self, other: Union["IntExpr", int]) -> Expr:
        return self.le(other)

    def __gt__(self, other: Union["IntExpr", int]) -> Expr:
        return self.gt(other)

    def __ge__(self, other: Union["IntExpr", int]) -> Expr:
        return self.ge(other)

    def __add__(self, other: Union["IntExpr", int]) -> "IntExpr":
        return self.add_mod(other)

    def __sub__(self, other: Union["IntExpr", int]) -> "IntExpr":
        return self.sub_mod(other)

    def bit_and(self, other: Union["IntExpr", int]) -> "IntExpr":
        o = self._coerce(other)
        return IntExpr([a & b for a, b in zip(self.bits, o.bits)])

    def bit_or(self, other: Union["IntExpr", int]) -> "IntExpr":
        o = self._coerce(other)
        return IntExpr([a | b for a, b in zip(self.bits, o.bits)])

    def bit_xor(self, other: Union["IntExpr", int]) -> "IntExpr":
        o = self._coerce(other)
        return IntExpr([a ^ b for a, b in zip(self.bits, o.bits)])

    def rshift(self, k: int) -> "IntExpr":
        """Logical right shift by constant `k >= 0` (zero ReLU gates — pure wire re-indexing!)."""
        if k < 0:
            raise ValueError("Shift amount must be >= 0")
        if k >= self.width:
            return IntExpr.const(0, self.width)
        return IntExpr(list(self.bits[k:]) + [Const(0)] * k)

    def lshift(self, k: int) -> "IntExpr":
        """Logical left shift by constant `k >= 0` (zero ReLU gates — pure wire re-indexing!)."""
        if k < 0:
            raise ValueError("Shift amount must be >= 0")
        if k >= self.width:
            return IntExpr.const(0, self.width)
        return IntExpr([Const(0)] * k + list(self.bits[: self.width - k]))

    def __and__(self, other: Union["IntExpr", int]) -> "IntExpr":
        return self.bit_and(other)

    def __or__(self, other: Union["IntExpr", int]) -> "IntExpr":
        return self.bit_or(other)

    def __xor__(self, other: Union["IntExpr", int]) -> "IntExpr":
        return self.bit_xor(other)

    def __rshift__(self, k: int) -> "IntExpr":
        return self.rshift(k)

    def __lshift__(self, k: int) -> "IntExpr":
        return self.lshift(k)


def IntMux(cond: Expr, if_true: IntExpr, if_false: IntExpr) -> IntExpr:
    """Bitwise conditional selection between two equal-width IntExprs."""
    if if_true.width != if_false.width:
        raise ValueError(f"IntMux width mismatch: {if_true.width} vs {if_false.width}")
    return IntExpr([Mux(cond, a, b) for a, b in zip(if_true.bits, if_false.bits)])


def IntMin(a: IntExpr, b: IntExpr) -> IntExpr:
    """Unsigned minimum of two equal-width IntExprs."""
    return IntMux(a < b, a, b)


def IntMax(a: IntExpr, b: IntExpr) -> IntExpr:
    """Unsigned maximum of two equal-width IntExprs."""
    return IntMux(a > b, a, b)
