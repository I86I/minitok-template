"""BONUS — Byte-Pair Encoding from scratch (+2% course-total bonus).

Standard library ONLY in this module (tiktoken is for Part B comparisons,
not here). Implement:

  train_bpe(corpus: str, num_merges: int) -> list[tuple[str, str]]
      Learn `num_merges` merge rules from the corpus. Start from the
      character-level vocabulary; repeatedly merge the most frequent
      adjacent pair; record rules in order. Ties: deterministic (e.g.,
      lexicographically smallest pair first).

  encode(text: str, merges: list[tuple[str, str]]) -> list[str]
      Apply merge rules in training order to `text` (start from its
      character sequence) and return the final token list.

  decode(tokens: list[str]) -> str
      Inverse of encode (concatenation).

Autograded by tests/test_bpe_bonus.py. Keep the exact signatures above.
"""

from __future__ import annotations


from collections import Counter


def _merge_pair(tokens: list[str], pair: tuple[str, str]) -> list[str]:
    """Replace every adjacent occurrence of pair (left to right) by one token."""
    out = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:
            out.append(tokens[i] + tokens[i + 1])
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return out


def train_bpe(corpus: str, num_merges: int) -> list[tuple[str, str]]:
    tokens = list(corpus)  # start from characters
    merges = []
    for _ in range(num_merges):
        counts = Counter(zip(tokens, tokens[1:]))
        if not counts:
            break
        # most frequent pair; ties -> lexicographically smallest pair
        best = min(counts, key=lambda p: (-counts[p], p))
        merges.append(best)
        tokens = _merge_pair(tokens, best)
    return merges


def encode(text: str, merges: list[tuple[str, str]]) -> list[str]:
    tokens = list(text)
    for pair in merges:  # apply rules in training order
        tokens = _merge_pair(tokens, pair)
    return tokens


def decode(tokens: list[str]) -> str:
    return "".join(tokens)
