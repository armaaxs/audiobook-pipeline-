from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import TypeVar


WHITESPACE_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"\b[\w'-]+\b", re.UNICODE)
IDENTITY_TITLE_PREFIXES = {
    "dr",
    "lady",
    "lord",
    "m",
    "madame",
    "mademoiselle",
    "miss",
    "mlle",
    "mme",
    "monsieur",
    "mr",
    "mrs",
    "ms",
    "prof",
    "professor",
    "sir",
}
DISAMBIGUATING_TITLE_GROUPS = {
    "male": {"m", "monsieur", "mr", "sir", "lord"},
    "female_unmarried": {"mademoiselle", "miss", "mlle"},
    "female_married": {"madame", "mme", "mrs", "lady"},
    "neutral": {"dr", "ms", "prof", "professor"},
}
DISAMBIGUATING_TITLE_PREFIXES = {
    title for titles in DISAMBIGUATING_TITLE_GROUPS.values() for title in titles
}
T = TypeVar("T")
MOJIBAKE_REPAIRS = {
    "\u00ef\u00bb\u00bf": "",
    "\u00e2\u0080\u0094": "\u2014",
    "\u00e2\u0080\u0093": "\u2013",
    "\u00e2\u0080\u009c": "\u201c",
    "\u00e2\u0080\u009d": "\u201d",
    "\u00e2\u0080\u0098": "\u2018",
    "\u00e2\u0080\u0099": "\u2019",
    "\u00e2\u0080\u00a6": "\u2026",
    "\u00e2\u0080\u00a2": "\u2022",
    "\u00c2 ": " ",
    "\u00c2": "",
}
MOJIBAKE_RUN_RE = re.compile(r"[\u00c3][\x80-\xff]")
SUSPICIOUS_MOJIBAKE_RE = re.compile(
    r"[\u00e2\u00ef\u00c3\u00c2\ufffd]|\u0080|\u0098|\u0099|\u009c|\u009d"
)


def normalize_text(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip()


def repair_mojibake(text: str) -> str:
    """Repair common UTF-8-as-Latin-1 artifacts from model/provider output."""
    if not SUSPICIOUS_MOJIBAKE_RE.search(text):
        return text

    repaired = text
    for bad, good in MOJIBAKE_REPAIRS.items():
        repaired = repaired.replace(bad, good)

    def repair_latin1_pair(match: re.Match[str]) -> str:
        value = match.group(0)
        try:
            return value.encode("latin-1").decode("utf-8")
        except UnicodeError:
            return value

    repaired = MOJIBAKE_RUN_RE.sub(repair_latin1_pair, repaired)
    return repaired


def word_count(text: str) -> int:
    return len(WORD_RE.findall(text))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def slugify(value: str, fallback: str = "item") -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return slug or fallback


def identity_key(value: str) -> str:
    return slugify(value)


def loose_identity_key(value: str) -> str:
    parts = [part for part in slugify(value).split("-") if part]
    while parts and parts[0] in IDENTITY_TITLE_PREFIXES:
        parts = parts[1:]
    return "-".join(parts)


def identity_match_keys(value: str) -> tuple[str, ...]:
    strict = identity_key(value)
    loose = loose_identity_key(value)
    if loose and loose != strict:
        return (strict, loose)
    return (strict,) if strict else ()


def unambiguous_identity_map(values: list[tuple[str, T]]) -> dict[str, T]:
    buckets: dict[str, list[T]] = {}
    for value, target in values:
        for key in identity_match_keys(value):
            buckets.setdefault(key, []).append(target)

    result: dict[str, T] = {}
    for key, targets in buckets.items():
        first = targets[0]
        if all(target == first for target in targets):
            result[key] = first
    return result


def title_alias_conflicts(canonical_name: str, alias: str) -> bool:
    canonical_title, canonical_base = _title_and_base(canonical_name)
    alias_title, alias_base = _title_and_base(alias)
    if not canonical_title or not alias_title:
        return False
    if not _title_bases_overlap(canonical_base, alias_base):
        return False
    return _title_group(canonical_title) != _title_group(alias_title)


def title_group_for_name(value: str) -> str | None:
    title, _base = _title_and_base(value)
    return _title_group(title) if title else None


def title_alias_variants(value: str) -> list[str]:
    title, base = _title_and_base(value)
    if not title or not base:
        return []
    parts = [part for part in base.split("-") if part]
    if not parts:
        return []

    variants = [_display_words(parts)]
    if len(parts) > 1:
        variants.append(_display_words([parts[0]]))
    variants.append(_display_words([parts[-1]]))
    variants.append(f"{_display_title(title)} {_display_words([parts[-1]])}")

    clean: list[str] = []
    seen: set[str] = set()
    for variant in variants:
        key = variant.casefold()
        if variant and key not in seen:
            clean.append(variant)
            seen.add(key)
    return clean


def _title_and_base(value: str) -> tuple[str | None, str]:
    parts = [part for part in slugify(value).split("-") if part]
    if parts and parts[0] in DISAMBIGUATING_TITLE_PREFIXES:
        return parts[0], "-".join(parts[1:])
    return None, "-".join(parts)


def _title_group(title: str) -> str:
    for group, titles in DISAMBIGUATING_TITLE_GROUPS.items():
        if title in titles:
            return group
    return title


def _title_bases_overlap(left: str, right: str) -> bool:
    if left == right:
        return True
    left_parts = [part for part in left.split("-") if part]
    right_parts = [part for part in right.split("-") if part]
    return bool(left_parts and right_parts and left_parts[-1] == right_parts[-1])


def _display_title(title: str) -> str:
    return {
        "m": "M.",
        "mlle": "Mlle.",
        "mme": "Mme.",
        "mr": "Mr.",
        "mrs": "Mrs.",
        "ms": "Ms.",
    }.get(title, title.capitalize())


def _display_words(parts: list[str]) -> str:
    return " ".join(part.capitalize() for part in parts)


def split_for_tts(text: str, max_chars: int) -> list[str]:
    normalized = normalize_text(text)
    if len(normalized) <= max_chars:
        return [normalized]

    parts: list[str] = []
    remaining = normalized
    while remaining:
        if len(remaining) <= max_chars:
            parts.append(remaining)
            break
        window = remaining[:max_chars]
        split_at = max(window.rfind(". "), window.rfind("! "), window.rfind("? "), window.rfind("; "))
        if split_at < max_chars // 2:
            split_at = window.rfind(" ")
        if split_at < max_chars // 2:
            split_at = max_chars
        part = remaining[: split_at + 1].strip()
        if part:
            parts.append(part)
        remaining = remaining[split_at + 1 :].strip()
    return parts
