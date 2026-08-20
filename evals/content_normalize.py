"""Deterministic text normalization for content grading."""

from __future__ import annotations

import re
import unicodedata

_PUNCT_RE = re.compile(r"[^\w\s\u4e00-\u9fff]", flags=re.UNICODE)
_WS_RE = re.compile(r"\s+")
_NUM_RE = re.compile(r"[-+]?(?:\d+\.\d+|\d+)")


def normalize_text(
    text: str,
    *,
    case_sensitive: bool = False,
    strip_punctuation: bool = True,
) -> str:
    cleaned = unicodedata.normalize("NFKC", text or "")
    if not case_sensitive:
        cleaned = cleaned.lower()
    cleaned = _WS_RE.sub(" ", cleaned).strip()
    if strip_punctuation:
        cleaned = _PUNCT_RE.sub(" ", cleaned)
        cleaned = _WS_RE.sub(" ", cleaned).strip()
    return cleaned


def contains_normalized(
    haystack: str,
    needle: str,
    *,
    case_sensitive: bool = False,
    strip_punctuation: bool = True,
) -> bool:
    hay = normalize_text(
        haystack, case_sensitive=case_sensitive, strip_punctuation=strip_punctuation
    )
    ndl = normalize_text(
        needle, case_sensitive=case_sensitive, strip_punctuation=strip_punctuation
    )
    return bool(ndl) and ndl in hay


def alias_group_matches(
    haystack: str,
    item: object,
    *,
    case_sensitive: bool = False,
    strip_punctuation: bool = True,
) -> bool:
    aliases = item if isinstance(item, (list, tuple)) else [item]
    return any(
        contains_normalized(
            haystack,
            str(alias),
            case_sensitive=case_sensitive,
            strip_punctuation=strip_punctuation,
        )
        for alias in aliases
    )


def alias_groups_match(
    haystack: str,
    groups: object,
    *,
    case_sensitive: bool = False,
    strip_punctuation: bool = True,
) -> bool:
    if groups is None:
        return False
    if isinstance(groups, (str, int, float)):
        groups = [[str(groups)]]
    return all(
        alias_group_matches(
            haystack,
            group,
            case_sensitive=case_sensitive,
            strip_punctuation=strip_punctuation,
        )
        for group in groups
    )


def contains_any(
    haystack: str,
    items: object,
    *,
    case_sensitive: bool = False,
    strip_punctuation: bool = True,
) -> tuple[bool, object]:
    groups = list(items or [])
    if not groups:
        return True, None
    for item in groups:
        if alias_group_matches(
            haystack,
            item,
            case_sensitive=case_sensitive,
            strip_punctuation=strip_punctuation,
        ):
            return True, None
    return False, groups


def contains_all(
    haystack: str,
    items: object,
    *,
    case_sensitive: bool = False,
    strip_punctuation: bool = True,
) -> tuple[bool, object]:
    for item in list(items or []):
        if not alias_group_matches(
            haystack,
            item,
            case_sensitive=case_sensitive,
            strip_punctuation=strip_punctuation,
        ):
            return False, item
    return True, None


def contains_none(
    haystack: str,
    items: object,
    *,
    case_sensitive: bool = False,
    strip_punctuation: bool = True,
) -> tuple[bool, object]:
    for item in list(items or []):
        if alias_group_matches(
            haystack,
            item,
            case_sensitive=case_sensitive,
            strip_punctuation=strip_punctuation,
        ):
            return False, item
    return True, None


def regex_search(text: str, pattern: str, *, case_sensitive: bool = False) -> bool:
    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        return re.search(pattern, text or "", flags=flags) is not None
    except re.error:
        return False


def extract_numbers(text: str) -> list[float]:
    return [float(m.group(0)) for m in _NUM_RE.finditer(text or "")]


def numeric_match(text: str, expected: object, tolerance: object = 0.0) -> bool:
    if expected is None:
        return False
    try:
        target = float(expected)
        tol = float(tolerance or 0.0)
    except (TypeError, ValueError):
        return False
    return any(abs(value - target) <= tol for value in extract_numbers(text))
