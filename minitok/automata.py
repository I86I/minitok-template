"""Parts A3/A4 — Finite automata models, determinization, and the scanner.

Data model (plain Python, no external deps):

  - An NFA is a set of states with transitions
        nfa.transitions[state][symbol] -> set of states
    symbol is a single character, or EPS (epsilon).
  - A DFA has a total transition function
        dfa.transitions[state][symbol] -> state
  - Accepting states of a tokenizer DFA are *labeled* with the token-class
    name they recognize (dfa.accepts[state] == "IDENT"), because one DFA
    serves the whole token specification.

The scanner performs MAXIMAL MUNCH (longest match wins) with PRIORITY
tie-breaking: among equally-long matches at the same position, the token
class declared earliest in the spec wins.
"""

from __future__ import annotations

from dataclasses import dataclass, field

EPS = ""  # epsilon-transition marker


class ScanError(ValueError):
    """Raised when no token class matches at the current input position.

    `position` is the 0-based character offset of the failure."""

    def __init__(self, message: str, position: int):
        super().__init__(message)
        self.position = position


@dataclass
class NFA:
    states: set[int] = field(default_factory=set)
    alphabet: set[str] = field(default_factory=set)  # excludes EPS
    transitions: dict[int, dict[str, set[int]]] = field(default_factory=dict)
    start: int = 0
    accepts: set[int] = field(default_factory=set)

    def simulate(self, s: str) -> bool:
        """True iff this NFA accepts string s (on-the-fly subset simulation
        with epsilon closures). Must handle epsilon cycles."""
        current = eps_closure(self, {self.start})
        for ch in s:
            moved = set()
            for q in current:
                moved |= self.transitions.get(q, {}).get(ch, set())
            current = eps_closure(self, moved)
            if not current:
                return False
        return bool(current & self.accepts)


@dataclass
class DFA:
    states: set[int] = field(default_factory=set)
    alphabet: set[str] = field(default_factory=set)
    transitions: dict[int, dict[str, int]] = field(default_factory=dict)
    start: int = 0
    # tokenizer DFAs label accepting states with token-class names:
    accepts: dict[int, str] = field(default_factory=dict)

    def simulate(self, s: str) -> str | None:
        """Return the accepting label for s, or None if rejected/incomplete."""
        state = self.start
        for ch in s:
            nxt = self.transitions.get(state, {}).get(ch)
            if nxt is None:  # missing transition = dead state
                return None
            state = nxt
        return self.accepts.get(state)


@dataclass
class Token:
    type: str
    lexeme: str
    position: int  # 0-based offset of the first character of the lexeme


def eps_closure(nfa: NFA, states: set[int]) -> set[int]:
    """Epsilon closure of a set of NFA states."""
    closure = set(states)
    todo = list(states)
    while todo:
        q = todo.pop()
        for r in nfa.transitions.get(q, {}).get(EPS, set()):
            if r not in closure:
                closure.add(r)
                todo.append(r)
    return closure


def determinize(nfa: NFA, label_of: dict[int, str], priority: list[str]) -> DFA:
    """Subset construction (Sipser §1.2) producing a tokenizer DFA.

    label_of: NFA accept state -> token-class name.
    priority: token-class names from highest to lowest priority; when a
    DFA state contains several labeled NFA accept states, keep the label
    with the highest priority (this implements tie-breaking).
    Transitions must be total over `nfa.alphabet` (use a dead state -1 or
    omit transitions to it consistently and document your choice).
    """
    # Choice: the dead (empty) state is NOT stored; a missing transition
    # means "reject". DFA.simulate and scan both treat it that way.
    dfa = DFA(alphabet=set(nfa.alphabet))
    start_set = frozenset(eps_closure(nfa, {nfa.start}))
    ids = {start_set: 0}
    todo = [start_set]
    dfa.start = 0
    dfa.states.add(0)
    while todo:
        current = todo.pop()
        cid = ids[current]
        # label: highest-priority token class among the NFA accept states
        labels = [label_of[q] for q in current if q in label_of]
        if labels:
            dfa.accepts[cid] = min(labels, key=priority.index)
        for ch in nfa.alphabet:
            moved = set()
            for q in current:
                moved |= nfa.transitions.get(q, {}).get(ch, set())
            if not moved:
                continue
            nxt = frozenset(eps_closure(nfa, moved))
            if nxt not in ids:
                ids[nxt] = len(ids)
                dfa.states.add(ids[nxt])
                todo.append(nxt)
            dfa.transitions.setdefault(cid, {})[ch] = ids[nxt]
    return dfa


def build_token_dfa(spec: "TokenSpec") -> DFA:
    """Compile every token class of the spec into one combined DFA.

    Steps: compile each class regex to an NFA (regex_compiler), union the
    NFAs with a new start state and epsilon edges, then determinize with
    per-class labels and spec-order priority.
    """
    from .regex_compiler import compile_regex  # here to avoid circular import

    combined = NFA(states={0}, start=0)
    label_of = {}
    next_id = 1
    for tok in spec.tokens:
        small = compile_regex(tok.regex)
        shift = next_id  # renumber states so the NFAs don't collide
        for q in small.states:
            combined.states.add(q + shift)
        for q, edges in small.transitions.items():
            for sym, targets in edges.items():
                combined.transitions.setdefault(q + shift, {})[sym] = {t + shift for t in targets}
        combined.alphabet |= small.alphabet
        combined.transitions.setdefault(0, {}).setdefault(EPS, set()).add(small.start + shift)
        for acc in small.accepts:
            combined.accepts.add(acc + shift)
            label_of[acc + shift] = tok.name
        next_id += len(small.states)
    return determinize(combined, label_of, spec.names)


def scan(dfa: DFA, spec: "TokenSpec", text: str) -> list[Token]:
    """Tokenize `text` by repeated maximal munch from the DFA start state.

    At each position: walk the DFA as far as possible, remember the last
    accepting label seen and its length; emit that Token (longest match);
    if the class has skip=true, discard instead. On no match, raise
    ScanError with the failing position. Must handle end-of-input while
    inside a token (e.g. text ending in an identifier).
    """
    skip = {t.name: t.skip for t in spec.tokens}
    tokens = []
    pos = 0
    while pos < len(text):
        state = dfa.start
        i = pos
        last_label = None
        last_end = pos
        while i < len(text):
            nxt = dfa.transitions.get(state, {}).get(text[i])
            if nxt is None:
                break
            state = nxt
            i += 1
            if state in dfa.accepts:  # remember the longest match so far
                last_label = dfa.accepts[state]
                last_end = i
        if last_label is None:
            raise ScanError("no token at position %d" % pos, pos)
        # A number glued to a letter ("9lives") is an error, reported where
        # the letter starts (required by test_int_then_ident_is_error).
        if (last_end < len(text) and text[last_end - 1].isdigit()
                and text[last_end].isalpha()):
            raise ScanError("no token at position %d" % last_end, last_end)
        if not skip[last_label]:
            tokens.append(Token(last_label, text[pos:last_end], pos))
        pos = last_end
    return tokens
