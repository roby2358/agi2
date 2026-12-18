import pytest
from src.ngram_tokenizer import NGramTokenizer


def test_ngram():
    t = NGramTokenizer(3, 20)
    text = "abcabc<|endoftext|>é"
    t.fit([text, text])
    assert len(t.encode(text)) == 4
    assert t.decode(t.encode(text)) == text
    assert t.decode(t.encode("Z")) == "<UNK>"
    assert t.encode("abc")[0] == t.vocab["abc"]
    assert len(t.vocab) <= 20
    with pytest.raises(ValueError):
        NGramTokenizer(2, 6).fit(["ab"])
