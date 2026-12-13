from textkit import word_count, top_words, slugify, wrap


def test_word_count():
    assert word_count("Don't stop, 2 go!") == 4


def test_top_words():
    text = "the cat and The dog and THE bird"
    assert top_words(text, 2) == [("the", 3), ("and", 2)]


def test_slugify():
    assert slugify("Hello, World!") == "hello-world"
    assert slugify("  Many   spaces ") == "many-spaces"


def test_wrap():
    assert wrap("one two three four", 9) == ["one two", "three", "four"]
    assert wrap("", 5) == []
