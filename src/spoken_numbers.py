"""Conservative English cardinal-number conversion for speech transcripts."""
from decimal import Decimal
import re


SMALL = {word: value for value, word in enumerate((
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen"
).split())}
TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))
SCALE = {"thousand": 1_000, "lakh": 100_000, "lakhs": 100_000, "million": 1_000_000,
         "crore": 10_000_000, "crores": 10_000_000, "billion": 1_000_000_000,
         "trillion": 1_000_000_000_000}
INDIAN_SCALE = {100_000: "lakh", 10_000_000: "crore"}
_DIGITS = {**{word: value for word, value in SMALL.items() if value < 10}, "oh": 0}
_WORD = "(?:" + "|".join((*SMALL, *TENS, "oh", "hundred", *SCALE)) + r")\b"
_NUMBER = re.compile(
    rf"\b(?:(?:minus|negative)\s+)?(?:point\s+)?{_WORD}(?:(?:\s+(?:and|point)\s+|[\s-]+){_WORD})*", re.I
)
_UNPARSED_SUFFIX = re.compile(r"\s+(?:point\b|and\s+(?:a\s+)?(?:half|quarter)\b)", re.I)
_ONE_AT_A_TIME = re.compile(r"\s+(?:question\s+)?at\s+a\s+time\b", re.I)


def _under_hundred(words):
    if len(words) == 1:
        return SMALL.get(words[0], TENS.get(words[0]))
    if len(words) == 2 and words[0] in TENS and 1 <= SMALL.get(words[1], 0) <= 9:
        return TENS[words[0]] + SMALL[words[1]]
    return None


def _group(words):
    if "point" in words:
        at = words.index("point")
        digits = words[at + 1:]
        if not 1 <= len(digits) <= 9 or any(word not in _DIGITS for word in digits):
            return None
        whole = _group(words[:at]) if at else 0
        if whole is None:
            return None
        return Decimal(f"{whole}." + "".join(str(_DIGITS[word]) for word in digits))
    if "hundred" not in words:
        return _under_hundred(words)
    at = words.index("hundred")
    hundreds = _under_hundred(words[:at])
    if not hundreds:
        return None
    remainder = words[at + 1:]
    if not remainder:
        return hundreds * 100
    tail = _under_hundred(remainder[1:] if remainder[0] == "and" else remainder)
    return None if not tail else hundreds * 100 + tail


def _convert(match):
    original = match.group()
    words = re.split(r"[\s-]+", original.lower())
    if words[0] in ("minus", "negative") or _UNPARSED_SUFFIX.match(match.string, match.end()):
        return original
    if words == ["one"] and _ONE_AT_A_TIME.match(match.string, match.end()):
        return original
    total, start, previous_scale, display_scale = 0, 0, None, None
    for i, word in enumerate(words):
        factor = SCALE.get(word)
        if factor is None:
            continue
        if previous_scale is not None and factor >= previous_scale:
            return original
        group = _group(words[start:i])
        if group is None or group <= 0 or (group % 1 and i != len(words) - 1):
            return original
        if previous_scale is not None and group * factor >= previous_scale:
            return original
        if display_scale is None and factor in INDIAN_SCALE:
            display_scale = factor
        total += group * factor
        previous_scale = factor
        start = i + (2 if words[i + 1:i + 2] == ["and"] else 1)
    if start < len(words):
        remainder = _group(words[start:])
        if remainder is None or (previous_scale is not None and not 0 < remainder < previous_scale):
            return original
        total += remainder
    if display_scale:
        return f"{_format(Decimal(total) / display_scale)} {INDIAN_SCALE[display_scale]}"
    return _format(total)


def _format(number):
    value = format(number, "f") if isinstance(number, Decimal) else str(number)
    return value.rstrip("0").rstrip(".") if "." in value else value


def normalize_english_numbers(text):
    """Convert unambiguous English number phrases and leave other words intact."""
    return _NUMBER.sub(_convert, text)


def number_phrase_at(text, start):
    """Return a converted number and its original end offset at a known field position."""
    match = _NUMBER.match(text, start)
    if match:
        value = _convert(match)
        if value != match.group():
            return value, match.end()
    return None
