from adaptive_inference.parsing import extract, parse, vote


def test_extract_normalizes_the_last_marker():
    assert extract("work\n#### -1,200.50") == "-1200.5"
    assert extract("#### 3\nmore\n#### $4.00") == "4"


def test_extract_uses_decimal_normal_form():
    # Decimal.normalize() writes 1000 as "1E+3". Gold and predicted answers go through the
    # same function, so exact match is unaffected; kept as-is so cache keys stay stable.
    assert extract("#### 1000") == extract("#### 1,000.00") == "1E+3"


def test_extract_rejects_fractions_and_missing_markers():
    assert extract("#### 1/2") is None
    assert extract("The answer is 7") is None


def test_strict_parser_ignores_answer_sentences():
    assert parse("The final answer is 12.", fallback=False) is None


def test_fallback_parser_accepts_explicit_last_lines():
    assert parse("reasoning\nThe final answer is 12.", fallback=True) == "12"
    assert parse("reasoning\nAnswer: $1,000", fallback=True) == extract("#### 1000")
    assert parse("reasoning\n$\\boxed{42}$", fallback=True) == "42"


def test_fallback_parser_only_reads_the_last_line():
    assert parse("The answer is 5.\nbut then I changed my mind", fallback=True) is None
    assert parse("   ", fallback=True) is None


def test_vote_skips_invalid_and_breaks_ties_by_first_seen():
    assert vote([None, "3", "4", "4"]) == "4"
    assert vote(["3", "4"]) == "3"
    assert vote([None, None]) is None
