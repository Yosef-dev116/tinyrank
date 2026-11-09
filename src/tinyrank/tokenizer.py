"""Turn text into a list of tokens (words)."""

from __future__ import annotations

import re

_WORD = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """Lowercase the text and return every run of word characters as a token.

    ``\\w`` matches letters, digits and the underscore, in any language that
    Python's ``str`` supports. Everything else (spaces, punctuation) splits tokens.

    >>> tokenize("Hello, World! It's 2026.")
    ['hello', 'world', 'it', 's', '2026']

    Things to know:

    * ``snake_case`` stays as one token because ``_`` is a word character.
    * ``don't`` becomes ``don`` and ``t``.
    * There is no stemming and no stopword list. ``run`` and ``running`` are
      different tokens, and ``the`` is a normal token.

    Raises:
        TypeError: if ``text`` is not a ``str``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    return _WORD.findall(text.lower())
