from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .text import normalize_text


DEFAULT_INTRO_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "intro.txt"
DEFAULT_INTRO_DESCRIPTION = "A multi-character cinematic audiobook by Mimesa Audiobooks."
DEFAULT_INTRO_BRAND = "Mimesa"
DEFAULT_INTRO_STYLE_INSTRUCTION = (
    "Warm, polished cinematic audiobook opening; clear, inviting, and restrained."
)


class _MissingPlaceholderMap(defaultdict[str, str]):
    def __missing__(self, key: str) -> str:
        raise KeyError(key)


def load_intro_template(path: Path | None = None) -> str:
    template_path = path or DEFAULT_INTRO_PROMPT_PATH
    return template_path.read_text(encoding="utf-8")


def build_intro_text(
    *,
    title: str | None,
    author: str | None,
    description: str | None = None,
    brand: str = DEFAULT_INTRO_BRAND,
    template: str | None = None,
    template_path: Path | None = None,
) -> str:
    template_text = template if template is not None else load_intro_template(template_path)
    clean_title = normalize_text(title or "this audiobook")
    clean_author = normalize_text(author or "")
    values = _MissingPlaceholderMap(
        str,
        {
            "title": clean_title,
            "author": clean_author,
            "author_clause": f", by {clean_author}" if clean_author else "",
            "description": normalize_text(description or DEFAULT_INTRO_DESCRIPTION),
            "brand": normalize_text(brand or DEFAULT_INTRO_BRAND),
        },
    )
    try:
        rendered = template_text.format_map(values)
    except KeyError as exc:
        raise ValueError(f"unknown intro prompt placeholder: {exc.args[0]}") from exc
    return "\n".join(
        normalize_text(line)
        for line in rendered.splitlines()
        if normalize_text(line)
    )
