"""Extract numeric final answers from model responses."""

from __future__ import annotations

import re
from collections import Counter
from decimal import Decimal
from typing import Iterable, Optional

NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
MARKER = re.compile(r"####[ \t]*\$?(" + NUMBER + r")(?![\d,]|\.\d|\s*/)")
FINAL_LINE = re.compile(r"(?i)(?:the +)?(?:final +)?answer *(?:is +|: *)[$]?(" + NUMBER + r") *[.!]?")
BOXED = re.compile(r"[$]?" + re.escape("\\boxed{") + r" *(" + NUMBER + r") *[}][$]? *[.!]?")


def extract(text: str) -> Optional[str]:
    """Return the last ``#### <number>`` answer in normalized form, or None.

    Normalization uses ``Decimal.normalize()``, so ``1000`` becomes ``"1E+3"``. Gold answers
    are normalized the same way, which is all exact match needs.

    >>> extract("work\\n#### -1,200.50")
    '-1200.5'
    """
    matches = MARKER.findall(text)
    return str(Decimal(matches[-1].replace(",", "")).normalize()) if matches else None


def parse(text: str, fallback: bool) -> Optional[str]:
    """Strict parsing reads only the ``####`` marker.

    The fallback parser also accepts a last line that is an explicit answer sentence
    ("The final answer is 12.") or a boxed number.
    """
    answer = extract(text)
    if answer is not None or not fallback or not text.strip():
        return answer
    last = text.strip().splitlines()[-1].strip()
    match = FINAL_LINE.fullmatch(last) or BOXED.fullmatch(last)
    return extract("#### " + match.group(1)) if match else None


def vote(answers: Iterable[Optional[str]]) -> Optional[str]:
    """Majority vote over valid answers; ties go to the earliest answer seen."""
    valid = [a for a in answers if a is not None]
    return Counter(valid).most_common(1)[0][0] if valid else None
