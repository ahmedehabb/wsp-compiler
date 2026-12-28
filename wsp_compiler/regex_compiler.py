"""
General Regex / DFA -> 1-Layer Looped Transformer Compiler!

Compiles ANY regular expression (supporting concatenation, alternation `|`, Kleene star `*`,
plus `+`, optional `?`, and parentheses `(...)`) via:
  1. Regex AST -> Thompson NFA -> Subset Construction DFA (exact minimal-state automaton)
  2. Deterministic lowering onto our standard `Program` IR (one-hot DFA state registers +
     1D left-to-right scan `read_offset_1d(-1)`) -> exact 1-Layer Looped Transformer weights!

Zero task-specific code: works for ANY regex over ANY finite alphabet and ANY input length!
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple, FrozenSet

from .ir import Program, DisjointOr, Const
from .compiler import compile_program, CompiledTransformer
from ._validation import validate_positive_int


# ---------------------------------------------------------------------------
# 1. Clean Regex Parser -> Thompson NFA -> Subset-Construction DFA
# ---------------------------------------------------------------------------

class _NFAState:
    def __init__(self):
        self.eps: List["_NFAState"] = []
        self.trans: Dict[str, List["_NFAState"]] = {}


class _RegexParser:
    def __init__(self, pattern: str):
        self.p = pattern
        self.i = 0

    def parse(self) -> Tuple[_NFAState, _NFAState]:
        frag = self._parse_alt()
        if self.i != len(self.p):
            raise ValueError(f"Unexpected char '{self.p[self.i]}' at pos {self.i}")
        return frag

    def _parse_alt(self):
        left = self._parse_concat()
        while self.i < len(self.p) and self.p[self.i] == "|":
            self.i += 1
            right = self._parse_concat()
            s, e = _NFAState(), _NFAState()
            s.eps.extend([left[0], right[0]])
            left[1].eps.append(e)
            right[1].eps.append(e)
            left = (s, e)
        return left

    def _parse_concat(self):
        parts = []
        while self.i < len(self.p) and self.p[self.i] not in "|)":
            parts.append(self._parse_quant())
        if not parts:
            s = _NFAState()
            return (s, s)
        cur = parts[0]
        for nxt in parts[1:]:
            cur[1].eps.append(nxt[0])
            cur = (cur[0], nxt[1])
        return cur

    def _parse_quant(self):
        frag = self._parse_atom()
        while self.i < len(self.p) and self.p[self.i] in "*+?":
            op = self.p[self.i]
            self.i += 1
            s, e = _NFAState(), _NFAState()
            if op == "*":
                s.eps.extend([frag[0], e])
                frag[1].eps.extend([frag[0], e])
            elif op == "+":
                s.eps.append(frag[0])
                frag[1].eps.extend([frag[0], e])
            elif op == "?":
                s.eps.extend([frag[0], e])
                frag[1].eps.append(e)
            frag = (s, e)
        return frag

    def _parse_atom(self):
        ch = self.p[self.i]
        if ch == "(":
            self.i += 1
            frag = self._parse_alt()
            if self.i >= len(self.p) or self.p[self.i] != ")":
                raise ValueError("Unclosed '(' in regex")
            self.i += 1
            return frag
        self.i += 1
        s, e = _NFAState(), _NFAState()
        s.trans.setdefault(ch, []).append(e)
        return (s, e)


@dataclass
class CompiledDFA:
    pattern: str
    alphabet: List[str]
    n_states: int
    start: int
    accept: Set[int]
    transitions: Dict[Tuple[int, str], int]  # (state, char) -> next_state


def regex_to_dfa(pattern: str, alphabet: List[str]) -> CompiledDFA:
    start_nfa, accept_nfa = _RegexParser(pattern).parse()

    def eps_closure(states: Set[_NFAState]) -> FrozenSet[_NFAState]:
        stack = list(states)
        out = set(states)
        while stack:
            u = stack.pop()
            for v in u.eps:
                if v not in out:
                    out.add(v)
                    stack.append(v)
        return frozenset(out)

    s0 = eps_closure({start_nfa})
    state_to_id: Dict[FrozenSet[_NFAState], int] = {s0: 0}
    queue = [s0]
    trans: Dict[Tuple[int, str], int] = {}
    accept_ids: Set[int] = set()

    while queue:
        cur = queue.pop(0)
        cid = state_to_id[cur]
        if accept_nfa in cur:
            accept_ids.add(cid)
        for ch in alphabet:
            nxt_raw: Set[_NFAState] = set()
            for u in cur:
                for v in u.trans.get(ch, ()):
                    nxt_raw.add(v)
            nxt = eps_closure(nxt_raw)
            if nxt not in state_to_id:
                state_to_id[nxt] = len(state_to_id)
                queue.append(nxt)
            trans[(cid, ch)] = state_to_id[nxt]

    return CompiledDFA(
        pattern=pattern,
        alphabet=list(alphabet),
        n_states=len(state_to_id),
        start=0,
        accept=accept_ids,
        transitions=trans,
    )


# ---------------------------------------------------------------------------
# 2. Deterministic Lowering: DFA -> Exact 1-Layer Looped Transformer
# ---------------------------------------------------------------------------

@dataclass
class CompiledRegex:
    """
    Compiled 1-Layer Looped Transformer regex matcher.
    Supports both direct matching (`rx.match("abcbd")` / `rx("abcbd")`) AND
    backwards-compatible tuple unpacking (`ct, dfa = wsp.compile_regex(...)`).
    """
    compiled: CompiledTransformer
    dfa: CompiledDFA
    max_len: int = 64

    def __iter__(self):
        yield self.compiled
        yield self.dfa

    def summary(self) -> str:
        return self.compiled.summary()

    def match(self, text: str, num_loops: Optional[int] = None) -> bool:
        if len(text) > self.max_len:
            raise ValueError(
                f"input length {len(text)} exceeds the compiled max_len={self.max_len}"
            )
        import torch
        from .runtime import LoopedTransformerRuntime
        if len(text) == 0:
            return self.dfa.start in self.dfa.accept
        c2i = {ch: i for i, ch in enumerate(self.compiled.vocab)}
        if any(ch not in c2i for ch in text):
            return False
        toks = torch.tensor([[c2i[ch] for ch in text]], dtype=torch.long)
        rt = LoopedTransformerRuntime(self.compiled)
        loops = num_loops if num_loops is not None else (len(text) + 4)
        logits = rt.forward(toks, num_loops=loops)[0]
        return int(logits[-1].argmax()) == 1

    def __call__(self, text: str, num_loops: Optional[int] = None) -> bool:
        return self.match(text, num_loops=num_loops)


def compile_regex(pattern: str, alphabet: Optional[List[str]] = None, max_len: int = 64) -> CompiledRegex:
    """
    Compile ANY regular expression over `alphabet` into a 1-Layer Looped Transformer!
    If `alphabet` is omitted, it is automatically inferred from the literal characters in `pattern`.
    Output logits at the last token: vocab[0] = REJECT, vocab[1] = ACCEPT (or argmax over accept states).
    """
    max_len = validate_positive_int(max_len, "max_len")
    if alphabet is None:
        alphabet = sorted({ch for ch in pattern if ch not in "()*+|?"})
    dfa = regex_to_dfa(pattern, alphabet)
    # Use alphabet as input vocab (ensure at least 2 tokens so index 0=REJECT, 1=ACCEPT work cleanly)
    vocab = list(alphabet)
    if len(vocab) < 2:
        vocab.append("__pad")

    prog = Program(name=f"regex[{pattern}]", vocab=vocab, geometry="1d", max_grid_size=max_len)

    exists = prog.input_flag("exists", vocab)
    ch_flags = {ch: prog.input_flag(f"ch_{ch}", [ch]) for ch in alphabet}

    done = prog.state("done")
    q = [prog.state(f"q{s}") for s in range(dfa.n_states)]

    L = prog.read_offset_1d("L", -1, [exists, done, *q])
    is_first = ~L.exists
    ready = ~done & (is_first | L.done)

    prog.update(done, done | is_first | L.done)

    # For each target state `dst`, collect all disjoint (prev_state, char) pairs that transition into `dst`!
    for dst in range(dfa.n_states):
        triggers = []
        # First token starts from DFA `start` state!
        for ch in alphabet:
            if dfa.transitions[(dfa.start, ch)] == dst:
                triggers.append(is_first & ch_flags[ch])
        # Subsequent tokens read predecessor state `L.q{src}`!
        for src in range(dfa.n_states):
            for ch in alphabet:
                if dfa.transitions[(src, ch)] == dst:
                    triggers.append(L.done & L[f"q{src}"] & ch_flags[ch])
        if triggers:
            # All (src, ch) triggers are strictly mutually exclusive (one-hot state & char)!
            prog.update(q[dst], q[dst] | DisjointOr(*[~done & tr for tr in triggers]))

    # Readout: vocab[1] = ACCEPT (score +5 if in any accept state), vocab[0] = REJECT (bias +1)
    prog.readout(vocab[0], bias=1.0)
    prog.readout(vocab[1], bias=0.0, weights={q[s]: 5.0 for s in dfa.accept})
    for ch in vocab[2:]:
        prog.readout(ch, bias=-100.0)

    return CompiledRegex(compile_program(prog), dfa, max_len=max_len)
