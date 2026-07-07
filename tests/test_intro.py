from pathlib import Path

import pytest

from audiobook_pipeline.intro import build_intro_text


def test_build_intro_text_formats_default_template() -> None:
    text = build_intro_text(
        title="The Great Gatsby",
        author="F. Scott Fitzgerald",
        description="A glittering tragedy of obsession and impossible longing.",
        brand="Mimesa",
    )

    assert text == (
        "You are listening to The Great Gatsby, by F. Scott Fitzgerald.\n"
        "A glittering tragedy of obsession and impossible longing.\n"
        "A Mimesa Exclusive.\n"
        "Let the story begin."
    )


def test_build_intro_text_uses_custom_prompt_file(tmp_path: Path) -> None:
    prompt = tmp_path / "intro.txt"
    prompt.write_text("{brand}: {title}{author_clause}. {description}", encoding="utf-8")

    text = build_intro_text(
        title="Book",
        author="Author",
        description="Description.",
        brand="Mimesa",
        template_path=prompt,
    )

    assert text == "Mimesa: Book, by Author. Description."


def test_build_intro_text_rejects_unknown_placeholders() -> None:
    with pytest.raises(ValueError, match="unknown intro prompt placeholder"):
        build_intro_text(title="Book", author=None, template="{unknown}")
