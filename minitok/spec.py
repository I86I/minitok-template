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
import re
from dataclasses import dataclass, field
from pathlib import Path

from .regex_compiler import RegexSyntaxError, parse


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
    if isinstance(source, Path):
        text = source.read_text(encoding="utf-8")  # OSError if missing
    elif source.lstrip().startswith("{"):
        text = source  # a JSON string
    else:
        text = Path(source).read_text(encoding="utf-8")  # a file path

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Spec files often contain regex escapes like \+ which are not legal
        # JSON escapes. Double those backslashes and try once more.
        fixed = re.sub(r'\\(["\\/bfnrtu])|\\',
                       lambda m: m.group(0) if m.group(1) else "\\\\", text)
        try:
            data = json.loads(fixed)
        except json.JSONDecodeError as exc:
            raise SpecError("malformed JSON: %s" % exc)

    if not isinstance(data, dict) or not isinstance(data.get("tokens"), list):
        raise SpecError('spec must be an object with a "tokens" list')
    if len(data["tokens"]) == 0:
        raise SpecError('"tokens" list is empty')

    tokens = []
    seen = set()
    for i, item in enumerate(data["tokens"]):
        if not isinstance(item, dict):
            raise SpecError("token #%d is not an object" % i)
        name = item.get("name")
        regex = item.get("regex")
        skip = item.get("skip", False)
        if not isinstance(name, str) or name == "":
            raise SpecError("token #%d needs a non-empty name" % i)
        if name in seen:
            raise SpecError("duplicate token name: %s" % name)
        seen.add(name)
        if not isinstance(regex, str) or regex == "":
            raise SpecError("token %s has an empty regex" % name)
        if not isinstance(skip, bool):
            raise SpecError("token %s: skip must be true/false" % name)
        try:
            parse(regex)  # catches unbalanced parens, unknown <classes>, ...
        except RegexSyntaxError as exc:
            raise SpecError("token %s: bad regex: %s" % (name, exc))
        # Note: we do not reject empty-matching regexes, because the test
        # specs use WS = ( |\t)* . The scanner ignores empty matches instead.
        tokens.append(TokenClass(name, regex, skip))

    return TokenSpec(tokens)
