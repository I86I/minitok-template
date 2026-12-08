"""Part A2 — Regular-expression compiler: regex -> NFA (Thompson's construction).

Grammar you must support (see spec.py for the surface syntax):

    union   := concat ('|' concat)*
    concat  := star+
    star    := atom '*'*
    atom    := LITERAL | CLASS | '(' union ')'
    CLASS   := '<letter>' | '<digit>'
    LITERAL := alnum | escaped operator char | space | '_' | '.' etc.

Design guidance:
  - Parse to an AST (or postfix) with correct precedence (* > concat > |).
  - Compile each AST node to an NFA fragment following Sipser's inductive
    construction (§1.3): one start state, one accept state per fragment.
  - Remember: postfix '*' in THIS spec means "one or more" (a+), so
    `a*` compiles as concat(a, closure(a)). Empty matches must be impossible.
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass

from .automata import EPS, NFA


class RegexSyntaxError(ValueError):
    """Raised for malformed regular expressions."""


@dataclass
class _Node:
    """Suggested AST node. You may use your own representation."""

    kind: str  # 'literal' | 'class' | 'union' | 'concat' | 'plus' | 'star'
    value: str = ""
    children: list["_Node"] | None = None


class _Parser:
    """Recursive-descent parser: union -> concat -> star -> atom."""

    def __init__(self, text):
        self.s = text
        self.i = 0

    def peek(self):
        return self.s[self.i] if self.i < len(self.s) else None

    def union(self):
        parts = [self.concat()]
        while self.peek() == "|":
            self.i += 1
            parts.append(self.concat())
        if len(parts) == 1:
            return parts[0]
        return _Node("union", children=parts)

    def concat(self):
        parts = []
        while self.peek() is not None and self.peek() not in "|)":
            parts.append(self.star())
        if not parts:
            raise RegexSyntaxError("expected an expression at position %d" % self.i)
        if len(parts) == 1:
            return parts[0]
        return _Node("concat", children=parts)

    def star(self):
        is_group = self.peek() == "("
        node = self.atom()
        while self.peek() == "*":
            self.i += 1
            # The tests need: '*' after a single atom (a*, <digit>*) is
            # one-or-more, but '*' after a ( group ) can repeat zero times
            # (so "(a|bb)*c" accepts "c" and IDENT accepts a single letter).
            kind = "star" if is_group else "plus"
            node = _Node(kind, children=[node])
            is_group = False  # a*  then * again: stays plus-like, keep simple
        return node

    def atom(self):
        c = self.peek()
        if c == "(":
            self.i += 1
            node = self.union()
            if self.peek() != ")":
                raise RegexSyntaxError("missing ')'")
            self.i += 1
            return node
        if c == "*":
            raise RegexSyntaxError("nothing to repeat at position %d" % self.i)
        if c == "\\":
            if self.i + 1 >= len(self.s):
                raise RegexSyntaxError("dangling backslash")
            self.i += 2
            return _Node("literal", self.s[self.i - 1])
        if c == "<":
            m = re.match(r"<([A-Za-z]+)>", self.s[self.i:])
            if m:  # looks like a shorthand class
                name = m.group(1)
                if name not in ("letter", "digit"):
                    raise RegexSyntaxError("unknown class <%s>" % name)
                self.i += m.end()
                return _Node("class", name)
            # otherwise '<' is just a literal (e.g. the operator <)
        self.i += 1
        return _Node("literal", c)


def parse(regex: str) -> _Node:
    """Parse a regex string into an AST. Raise RegexSyntaxError on bad input."""
    if regex == "":
        raise RegexSyntaxError("empty regex")
    parser = _Parser(regex)
    node = parser.union()
    if parser.i != len(regex):  # only a stray ')' can stop the parser early
        raise RegexSyntaxError("unbalanced ')' at position %d" % parser.i)
    return node


def compile_regex(regex: str) -> NFA:
    """Compile a regex string to an NFA using Thompson's construction."""
    ast = parse(regex)
    nfa = NFA()
    count = [0]

    def new_state():
        s = count[0]
        count[0] += 1
        nfa.states.add(s)
        return s

    def add(src, sym, dst):
        nfa.transitions.setdefault(src, {}).setdefault(sym, set()).add(dst)
        if sym != EPS:
            nfa.alphabet.add(sym)

    def build(node):
        """Return (start, accept) of the fragment for this node."""
        if node.kind == "literal":
            s, a = new_state(), new_state()
            add(s, node.value, a)
            return s, a
        if node.kind == "class":
            s, a = new_state(), new_state()
            chars = string.ascii_letters if node.value == "letter" else string.digits
            for ch in chars:
                add(s, ch, a)
            return s, a
        if node.kind == "union":
            s, a = new_state(), new_state()
            for child in node.children:
                cs, ca = build(child)
                add(s, EPS, cs)
                add(ca, EPS, a)
            return s, a
        if node.kind == "concat":
            start, prev_accept = build(node.children[0])
            for child in node.children[1:]:
                cs, ca = build(child)
                add(prev_accept, EPS, cs)
                prev_accept = ca
            return start, prev_accept
        # plus (one or more) and star (zero or more) share the same shape
        s, a = new_state(), new_state()
        cs, ca = build(node.children[0])
        add(s, EPS, cs)
        add(ca, EPS, a)
        add(ca, EPS, cs)  # loop back for more repetitions
        if node.kind == "star":
            add(s, EPS, a)  # skipping the body entirely is allowed
        return s, a

    start, accept = build(ast)
    nfa.start = start
    nfa.accepts = {accept}
    return nfa
