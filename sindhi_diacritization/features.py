"""Feature extraction for the structured perceptron.

Features are deliberately *factorised*: melody evidence (first character)
and stress evidence (penultimate character) enter through separate
conjunctions with position/class, never through a joint
``(first, penultimate)`` conjunction.  A joint conjunction could memorise
the six training templates and would be useless on the three held-out
combinations; factorised features are what make compositional
generalisation to unseen templates possible.
"""

from __future__ import annotations

from .data import char_class


def position_features(chars: tuple[str, ...], i: int) -> list[str]:
    """Feature strings for character ``i`` of ``chars``."""
    n = len(chars)
    if not 0 <= i < n:
        raise IndexError(f"position {i} out of range for length {n}")
    char = chars[i]
    cls = char_class(char)
    prev_char = chars[i - 1] if i > 0 else "<s>"
    next_char = chars[i + 1] if i + 1 < n else "</s>"
    prev_cls = char_class(prev_char) if i > 0 else "boundary"
    next_cls = char_class(next_char) if i + 1 < n else "boundary"
    first = chars[0]
    penult = chars[-2] if n >= 2 else "<none>"
    pos_start = min(i, 5)
    pos_end = min(n - 1 - i, 5)
    return [
        "bias",
        f"char={char}",
        f"class={cls}",
        f"pos_start={pos_start}",
        f"pos_end={pos_end}",
        f"prev_char={prev_char}",
        f"next_char={next_char}",
        f"prev_class={prev_cls}",
        f"next_class={next_cls}",
        f"first={first}",
        f"penult={penult}",
        # Factorised conjunctions (no first x penult joint feature).
        f"class+first={cls}|{first}",
        f"class+penult={cls}|{penult}",
        f"pos_end+first={pos_end}|{first}",
        f"pos_end+penult={pos_end}|{penult}",
        f"class+pos_end={cls}|{pos_end}",
        f"char+pos_end={char}|{pos_end}",
        f"next_class+pos_end={next_cls}|{pos_end}",
        f"prev_class+pos_end={prev_cls}|{pos_end}",
        f"class+next_class={cls}|{next_cls}",
    ]


def word_features(chars: tuple[str, ...]) -> list[list[str]]:
    """Features for every position of a word."""
    return [position_features(chars, i) for i in range(len(chars))]


def local_only_features(chars: tuple[str, ...]) -> list[list[str]]:
    """Ablation feature set: no word-level melody/stress context.

    Drops every feature mentioning the first or penultimate character, so
    the model cannot tell which melody/stress template a word follows.
    """
    return [
        [f for f in feats if "first=" not in f and "penult=" not in f
         and "+first=" not in f and "+penult=" not in f]
        for feats in word_features(chars)
    ]
