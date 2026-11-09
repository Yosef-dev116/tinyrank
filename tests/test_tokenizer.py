import pytest

from tinyrank import tokenize


def test_lowercases_and_splits_on_punctuation():
    assert tokenize("Hello, World! It's 2026.") == ["hello", "world", "it", "s", "2026"]


def test_underscore_stays_inside_a_token():
    assert tokenize("snake_case here") == ["snake_case", "here"]


def test_empty_and_symbol_only_text_give_no_tokens():
    assert tokenize("") == []
    assert tokenize("   ...!?  ") == []


def test_keeps_duplicates_and_order():
    assert tokenize("a b a") == ["a", "b", "a"]


def test_unicode_letters_are_tokens():
    assert tokenize("Café ÜBER") == ["café", "über"]


def test_non_str_raises_type_error():
    with pytest.raises(TypeError):
        tokenize(None)  # type: ignore[arg-type]
