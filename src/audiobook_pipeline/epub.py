from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .config import PipelineConfig
from .models import BookManifest, ChapterText, SectionClassification, SectionManifest
from .selection import ChapterSelection
from .text import file_sha256, normalize_text, slugify, word_count


FRONT_MATTER_KEYWORDS = {
    "cover",
    "title",
    "titlepage",
    "title page",
    "toc",
    "table of contents",
    "contents",
    "copyright",
    "copyright page",
    "uncopyright",
    "imprint",
}

BACK_MATTER_KEYWORDS = {
    "index",
    "colophon",
    "acknowledgement",
    "acknowledgements",
    "acknowledgment",
    "acknowledgments",
    "about the author",
    "about author",
    "bibliography",
    "endnotes",
    "footnotes",
    "notes",
}

STORY_KEYWORDS = {
    "chapter",
    "prologue",
    "epilogue",
    "part",
    "book",
}


@dataclass(frozen=True)
class ExtractedBook:
    manifest: BookManifest
    chapters: list[ChapterText]


@dataclass(frozen=True)
class RawSection:
    section_id: str
    href: str
    title: str | None
    order: int
    text: str
    media_type: str | None = None
    properties: tuple[str, ...] = ()


def extract_story_chapters(
    epub_path: Path, config: PipelineConfig, selection: ChapterSelection | None = None
) -> ExtractedBook:
    selection = selection or ChapterSelection()
    raw_sections, metadata = read_epub_sections(epub_path)
    sections: list[SectionManifest] = []
    chapters: list[ChapterText] = []

    for raw in raw_sections:
        classification, reason = classify_section(raw, config)
        count = word_count(raw.text)
        section = SectionManifest(
            section_id=raw.section_id,
            href=raw.href,
            title=raw.title,
            order=raw.order,
            classification=classification,
            discard_reason=reason,
            word_count=count,
        )
        section = apply_chapter_selection(section, selection)
        sections.append(section)
        if section.classification == SectionClassification.STORY:
            chapters.append(
                ChapterText(
                    chapter_id=raw.section_id,
                    order=raw.order,
                    title=raw.title,
                    text=raw.text,
                    source_href=raw.href,
                    source_word_count=count,
                )
            )

    return ExtractedBook(
        manifest=BookManifest(
            source_path=str(epub_path.expanduser().resolve()),
            source_sha256=file_sha256(epub_path),
            title=metadata.get("title"),
            author=metadata.get("author"),
            language=metadata.get("language"),
            sections=sections,
            chapter_ids=[chapter.chapter_id for chapter in chapters],
        ),
        chapters=chapters,
    )


def apply_chapter_selection(
    section: SectionManifest, selection: ChapterSelection
) -> SectionManifest:
    if selection.exclude.matches(section):
        return section.model_copy(
            update={
                "classification": SectionClassification.DISCARDED,
                "discard_reason": "excluded by CLI section selector",
            }
        )

    if not selection.keep.is_empty():
        if selection.keep.matches(section):
            if section.classification in {
                SectionClassification.FRONT_MATTER,
                SectionClassification.BACK_MATTER,
                SectionClassification.DISCARDED,
            }:
                return section.model_copy(
                    update={
                        "classification": SectionClassification.STORY,
                        "discard_reason": None,
                    }
                )
            return section
        if section.classification == SectionClassification.STORY:
            return section.model_copy(
                update={
                    "classification": SectionClassification.DISCARDED,
                    "discard_reason": "not included by CLI keep selector",
                }
            )

    return section


def read_epub_sections(epub_path: Path) -> tuple[list[RawSection], dict[str, str | None]]:
    try:
        from bs4 import BeautifulSoup
        from ebooklib import ITEM_DOCUMENT
        from ebooklib import epub
    except ImportError as exc:
        raise RuntimeError(
            "EPUB extraction requires dependencies. Install with: pip install -e ."
        ) from exc

    book = epub.read_epub(str(epub_path))
    metadata = {
        "title": _first_metadata(book, "DC", "title"),
        "author": _first_metadata(book, "DC", "creator"),
        "language": _first_metadata(book, "DC", "language"),
    }

    items_by_id = {item.get_id(): item for item in book.get_items()}
    raw_sections: list[RawSection] = []
    fallback_order = 0

    for spine_entry in book.spine:
        item_id = spine_entry[0] if isinstance(spine_entry, tuple) else spine_entry
        item = items_by_id.get(item_id)
        if item is None or item.get_type() != ITEM_DOCUMENT:
            continue
        html = item.get_content().decode("utf-8", errors="ignore")
        soup = BeautifulSoup(html, "html.parser")
        title = _section_title(soup, item.get_name())
        document_sections = _document_raw_sections(
            soup=soup,
            href=item.get_name(),
            title=title,
            start_order=fallback_order,
            media_type=getattr(item, "media_type", None),
            properties=tuple(getattr(item, "properties", []) or []),
        )
        raw_sections.extend(document_sections)
        fallback_order += len(document_sections)

    return raw_sections, metadata


def _document_raw_sections(
    soup: object,
    href: str,
    title: str | None,
    start_order: int,
    media_type: str | None,
    properties: tuple[str, ...],
) -> list[RawSection]:
    split_headings = _split_headings(soup, href, title, properties)
    if not split_headings:
        text = normalize_text(soup.get_text(" "))
        return [
            RawSection(
                section_id=_section_id(start_order, title or href),
                href=href,
                title=title,
                order=start_order,
                text=text,
                media_type=media_type,
                properties=properties,
            )
        ]

    sections: list[RawSection] = []
    for offset, heading in enumerate(split_headings):
        heading_title = normalize_text(heading.get_text(" "))
        text = _text_until_next_split_heading(heading, split_headings)
        section_href = f"{href}#{slugify(heading_title)}"
        order = start_order + offset
        sections.append(
            RawSection(
                section_id=_section_id(order, heading_title),
                href=section_href,
                title=heading_title,
                order=order,
                text=text,
                media_type=media_type,
                properties=properties,
            )
        )
    return sections


def _split_headings(
    soup: object,
    href: str,
    title: str | None,
    properties: tuple[str, ...],
) -> list[object]:
    if "nav" in properties or "toc" in properties:
        return []
    label = _metadata_label(href=href, title=title, properties=properties)
    if _metadata_contains_any(label, FRONT_MATTER_KEYWORDS | BACK_MATTER_KEYWORDS):
        return []

    for selector in ["h1", "h2", "h3"]:
        headings = [
            heading
            for heading in soup.find_all(selector)
            if _is_meaningful_split_heading(normalize_text(heading.get_text(" ")))
        ]
        if len(headings) >= 2:
            return headings
    return []


def _is_meaningful_split_heading(value: str) -> bool:
    clean = value.strip()
    if not clean:
        return False
    normalized = clean.casefold().strip(". ")
    if normalized.isdigit():
        return False
    if normalized in {"chapter", "section"}:
        return False
    return True


def _text_until_next_split_heading(heading: object, split_headings: list[object]) -> str:
    split_set = set(split_headings)
    parts: list[str] = [heading.get_text(" ")]
    for sibling in heading.next_siblings:
        if sibling in split_set:
            break
        get_text = getattr(sibling, "get_text", None)
        if get_text is None:
            continue
        text = get_text(" ")
        if text:
            parts.append(text)
    return normalize_text(" ".join(parts))


def _section_id(order: int, title: str) -> str:
    return slugify(f"{order + 1}-{title}", f"section-{order}")


def classify_section(
    section: RawSection, config: PipelineConfig
) -> tuple[SectionClassification, str | None]:
    metadata_label = _metadata_label(
        href=section.href,
        title=section.title,
        properties=section.properties,
    )
    count = word_count(section.text)

    if "nav" in section.properties or "toc" in section.properties:
        return SectionClassification.NAVIGATION, "EPUB navigation document"

    if not section.text.strip() or count < 20:
        return SectionClassification.DISCARDED, "empty or too short for story audio"

    if _metadata_contains_any(metadata_label, FRONT_MATTER_KEYWORDS):
        return SectionClassification.FRONT_MATTER, "front matter"

    if _metadata_contains_any(metadata_label, {"dedication"}) and not config.keep_dedication:
        return SectionClassification.FRONT_MATTER, "dedication"

    if (
        _metadata_contains_any(metadata_label, {"acknowledgement", "acknowledgment", "about the author"})
        and not config.keep_acknowledgements
    ):
        return SectionClassification.BACK_MATTER, "acknowledgement or author bio"

    if _metadata_contains_any(metadata_label, BACK_MATTER_KEYWORDS):
        return SectionClassification.BACK_MATTER, "back matter"

    if _metadata_contains_any(metadata_label, STORY_KEYWORDS):
        return SectionClassification.STORY, None

    if _looks_like_numbered_chapter(section.title or section.href):
        return SectionClassification.STORY, None

    # In many EPUBs story files have generic filenames. Keep substantial sections by default.
    if count >= 250:
        return SectionClassification.STORY, None

    return SectionClassification.DISCARDED, "not classified as narrative story content"


def _metadata_label(href: str, title: str | None, properties: tuple[str, ...]) -> str:
    raw = " ".join(value for value in [href, title or "", *properties] if value)
    return re.sub(r"[^a-z0-9]+", " ", raw.casefold()).strip()


def _metadata_contains_any(value: str, keywords: Iterable[str]) -> bool:
    padded = f" {value} "
    for keyword in keywords:
        normalized = re.sub(r"[^a-z0-9]+", " ", keyword.casefold()).strip()
        if normalized and f" {normalized} " in padded:
            return True
    return False


def _looks_like_numbered_chapter(value: str) -> bool:
    clean = value.casefold().replace("_", " ").replace("-", " ")
    tokens = clean.split()
    return (
        any(token in tokens for token in ["ch", "chap"])
        or clean.strip().isdigit()
        or _is_roman_numeral(clean.strip())
    )


def _is_roman_numeral(value: str) -> bool:
    return bool(re.fullmatch(r"m{0,4}(cm|cd|d?c{0,3})(xc|xl|l?x{0,3})(ix|iv|v?i{0,3})", value))



def _first_metadata(book: object, namespace: str, field: str) -> str | None:
    values = book.get_metadata(namespace, field)
    if not values:
        return None
    return str(values[0][0])


def _section_title(soup: object, fallback: str) -> str | None:
    for selector in ["h1", "h2", "h3", "title"]:
        found = soup.find(selector)
        if found:
            title = normalize_text(found.get_text(" "))
            if title:
                return title
    stem = Path(fallback).stem.replace("_", " ").replace("-", " ").strip()
    return stem or None
