r"""Part A1 — Token specification loader and validator.

A token specification is a JSON object:

{
  "tokens": [
    {"name": "WS",    "regex": "( |\t|\n)*",        "skip": true},
    {"name": "FLOAT", "regex": "<digit>*.<digit>*", "skip": false},
    {"name": "INT",   "regex": "<digit>*",          "skip": false},
    {"name": "IDENT", "regex": "<letter>(<letter>|<digit>|_)*", "skip": false},
    {"name": "OP",    "regex": "==|=|\+|-|\*|/|<|>", "skip": false}
  ]
}

Regex syntax (a small extension of Sipser §1.3):
  literals          letters, digits, and the operator characters + - * / < > =
                    when they are NOT acting as operators (use \\ to escape
                    operator chars: \\* means literal asterisk)
  <letter>          shorthand class: a-z A-Z
  <digit>           shorthand class: 0-9
  a|b               union
  ab                concatenation
  a*                Kleene star (in this spec: ONE or more repetitions, i.e.
                    the regular operation a(a)*  — "plus" — because a token
                    must be non-empty; see README §A2)
  ( ... )           grouping
  Precedence: * > concatenation > |

`skip: true` token classes (typically whitespace/comments) are recognized
and discarded by the scanner instead of being emitted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


class SpecError(ValueError):
    """Raised when a token specification is invalid."""


@dataclass
class TokenClass:
    name: str
    regex: str
    skip: bool = False


@dataclass
class TokenSpec:
    tokens: list[TokenClass] = field(default_factory=list)

    @property
    def names(self) -> list[str]:
        return [t.name for t in self.tokens]


def load_spec(source: str | Path) -> TokenSpec:
    """Load and validate a token specification from a JSON file path or a
    JSON string.

    Must raise SpecError (with a helpful message) for:
      - malformed JSON
      - missing/empty "tokens" list
      - duplicate token names
      - empty regex strings
      - regexes that can match the empty string (tokens must be non-empty)
      - unknown shorthand classes or unbalanced parentheses

    Returns a TokenSpec preserving the declared order (order defines
    priority for maximal-munch tie-breaking: earlier = higher priority).
    """
   # task 1

    if isinstance(source, Path) or not source.strip().startswith("{"):
        try:
            text = Path(source).read_text(encoding="utf-8")
        except OSError as exc:
            raise SpecError(f"cannot read spec file: {exc}") from exc
    else:
        text = source


    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SpecError(f"malformed JSON: {exc}") from exc

  
    if not isinstance(data, dict) or "tokens" not in data:
        raise SpecError('spec must be a JSON object with a "tokens" list')
    items = data["tokens"]
    if not isinstance(items, list) or len(items) == 0:
        raise SpecError('"tokens" must be a non-empty list')

    
    tokens: list[TokenClass] = []
    seen_names: set[str] = set()

    for i, item in enumerate(items):
        if not isinstance(item, dict):
            raise SpecError(f"token #{i} must be an object")

        name = item.get("name")
        regex = item.get("regex")
        skip = item.get("skip", False)

        if not isinstance(name, str) or name == "":
            raise SpecError(f"token #{i} has no valid name")
        if name in seen_names:
            raise SpecError(f"duplicate token name: {name!r}")
        seen_names.add(name)

        if not isinstance(regex, str) or regex == "":
            raise SpecError(f"token {name!r} has an empty regex")
        if not isinstance(skip, bool):
            raise SpecError(f"token {name!r}: skip must be true/false")

        _check_regex(name, regex)
        tokens.append(TokenClass(name=name, regex=regex, skip=skip))

    
    return TokenSpec(tokens=tokens)


def _check_regex(name: str, regex: str) -> None:
    """فحص بسيط: الأقواس متوازنة، والـ shorthand معروف، وما فيه () فاضية."""
    depth = 0
    i = 0
    while i < len(regex):
        ch = regex[i]

        if ch == "\\":             
            i += 2
            continue

        if ch == "(":
            depth += 1
            if regex[i + 1:i + 2] == ")":
                raise SpecError(f"token {name!r}: empty group () matches the empty string")
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise SpecError(f"token {name!r}: unbalanced ')'")

        elif ch == "<":
           
            j = i + 1
            while j < len(regex) and regex[j].isalpha():
                j += 1
            if j > i + 1 and j < len(regex) and regex[j] == ">":
                word = regex[i + 1:j]
                if word not in ("letter", "digit"):
                    raise SpecError(f"token {name!r}: unknown shorthand <{word}>")
                i = j + 1
                continue
          

        i += 1

    if depth != 0:
        raise SpecError(f"token {name!r}: unbalanced '('")
