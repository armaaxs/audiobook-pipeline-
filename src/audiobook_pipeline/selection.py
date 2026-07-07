from __future__ import annotations

from dataclasses import dataclass
import re

from .models import SectionManifest


SECTION_NUMBER_RE = re.compile(r"^(\d+)(?:\D|$)")


@dataclass(frozen=True)
class SectionSelector:
    numbers: frozenset[int] = frozenset()
    ids: frozenset[str] = frozenset()

    @classmethod
    def parse(cls, raw: str | None) -> "SectionSelector":
        if not raw:
            return cls()

        numbers: set[int] = set()
        ids: set[str] = set()
        for token in _split_tokens(raw):
            if re.fullmatch(r"\d+", token):
                numbers.add(int(token))
                continue
            range_match = re.fullmatch(r"(\d+)-(\d+)", token)
            if range_match:
                start = int(range_match.group(1))
                end = int(range_match.group(2))
                if start > end:
                    raise ValueError(f"invalid descending section range: {token}")
                numbers.update(range(start, end + 1))
                continue
            ids.add(token)
        return cls(numbers=frozenset(numbers), ids=frozenset(ids))

    def matches(self, section: SectionManifest) -> bool:
        if section.section_id in self.ids:
            return True
        number = section_number(section.section_id)
        return number is not None and number in self.numbers

    def is_empty(self) -> bool:
        return not self.numbers and not self.ids


@dataclass(frozen=True)
class ChapterSelection:
    keep: SectionSelector = SectionSelector()
    exclude: SectionSelector = SectionSelector()

    @classmethod
    def parse(cls, keep: str | None = None, exclude: str | None = None) -> "ChapterSelection":
        return cls(keep=SectionSelector.parse(keep), exclude=SectionSelector.parse(exclude))


def section_number(section_id: str) -> int | None:
    match = SECTION_NUMBER_RE.match(section_id)
    if not match:
        return None
    return int(match.group(1))


def _split_tokens(raw: str) -> list[str]:
    return [token.strip().casefold() for token in raw.split(",") if token.strip()]
