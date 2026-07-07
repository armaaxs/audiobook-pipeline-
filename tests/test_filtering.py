from audiobook_pipeline.config import PipelineConfig
from audiobook_pipeline.epub import (
    RawSection,
    _document_raw_sections,
    apply_chapter_selection,
    classify_section,
)
from audiobook_pipeline.models import SectionClassification
from audiobook_pipeline.selection import ChapterSelection


def section(title: str, text: str, href: str | None = None) -> RawSection:
    return RawSection(
        section_id=title.casefold().replace(" ", "-"),
        href=href or f"{title}.xhtml",
        title=title,
        order=0,
        text=text,
    )


def test_discards_index_and_imprint() -> None:
    config = PipelineConfig()
    body = " ".join(["metadata"] * 100)

    index_classification, _ = classify_section(section("Index", body), config)
    imprint_classification, _ = classify_section(section("Imprint", body), config)

    assert index_classification == SectionClassification.BACK_MATTER
    assert imprint_classification == SectionClassification.FRONT_MATTER


def test_keeps_prologue_and_epilogue() -> None:
    config = PipelineConfig()
    body = " ".join(["story"] * 100)

    prologue_classification, _ = classify_section(section("Prologue", body), config)
    epilogue_classification, _ = classify_section(section("Epilogue", body), config)

    assert prologue_classification == SectionClassification.STORY
    assert epilogue_classification == SectionClassification.STORY


def test_discards_navigation_documents() -> None:
    config = PipelineConfig()
    raw = RawSection(
        section_id="toc",
        href="toc.xhtml",
        title="Table of Contents",
        order=0,
        text=" ".join(["chapter"] * 100),
        properties=("nav",),
    )

    classification, reason = classify_section(raw, config)

    assert classification == SectionClassification.NAVIGATION
    assert reason == "EPUB navigation document"


def test_discards_colophon_by_default() -> None:
    config = PipelineConfig()
    body = " ".join(["metadata"] * 100)

    classification, reason = classify_section(section("Colophon", body), config)

    assert classification == SectionClassification.BACK_MATTER
    assert reason == "back matter"


def test_keeps_story_chapter_that_mentions_notes() -> None:
    config = PipelineConfig()
    body = (
        "XIII Almost a month has passed since I last touched these notes. "
        + " ".join(["story"] * 300)
    )

    classification, reason = classify_section(
        section("XIII", body, href="text/chapter-13.xhtml"),
        config,
    )

    assert classification == SectionClassification.STORY
    assert reason is None


def test_keeps_story_chapter_that_mentions_banknotes() -> None:
    config = PipelineConfig()
    body = (
        "XV I have won two hundred thousand francs, and the banknotes covered the table. "
        + " ".join(["story"] * 300)
    )

    classification, reason = classify_section(
        section("XV", body, href="text/chapter-15.xhtml"),
        config,
    )

    assert classification == SectionClassification.STORY
    assert reason is None


def test_discards_actual_endnotes_document() -> None:
    config = PipelineConfig()
    body = " ".join(["reference"] * 100)

    classification, reason = classify_section(
        section("Endnotes", body, href="text/endnotes.xhtml"),
        config,
    )

    assert classification == SectionClassification.BACK_MATTER
    assert reason == "back matter"


def test_discards_uncopyright_document() -> None:
    config = PipelineConfig()
    body = " ".join(["metadata"] * 100)

    classification, reason = classify_section(
        section("Uncopyright", body, href="text/uncopyright.xhtml"),
        config,
    )

    assert classification == SectionClassification.FRONT_MATTER
    assert reason == "front matter"


def test_splits_run_on_story_documents_at_internal_headings() -> None:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(
        """
        <html><body>
          <h2>The First Chapter</h2>
          <p>First story text.</p>
          <h2>The Second Chapter</h2>
          <p>Second story text.</p>
          <h3>1</h3>
          <p>Numbered subsection, not a chapter split.</p>
        </body></html>
        """,
        "html.parser",
    )

    sections = _document_raw_sections(
        soup=soup,
        href="part.xhtml",
        title="Part One",
        start_order=4,
        media_type="application/xhtml+xml",
        properties=(),
    )

    assert [raw.title for raw in sections] == ["The First Chapter", "The Second Chapter"]
    assert [raw.section_id for raw in sections] == ["5-the-first-chapter", "6-the-second-chapter"]
    assert sections[0].text == "The First Chapter First story text."
    assert sections[1].text == (
        "The Second Chapter Second story text. 1 Numbered subsection, not a chapter split."
    )


def test_cli_selection_excludes_story_section_by_number() -> None:
    story = section("Chapter I", " ".join(["story"] * 100))
    story_manifest_classification, reason = classify_section(story, PipelineConfig())
    manifest_section = story_manifest_classification
    selected = apply_chapter_selection(
        section=story_to_manifest("12-chapter-i", manifest_section, reason),
        selection=ChapterSelection.parse(exclude="12"),
    )

    assert selected.classification == SectionClassification.DISCARDED
    assert selected.discard_reason == "excluded by CLI section selector"


def test_cli_keep_sections_drops_unselected_story_sections() -> None:
    selected = apply_chapter_selection(
        section=story_to_manifest("12-chapter-i", SectionClassification.STORY, None),
        selection=ChapterSelection.parse(keep="8-11"),
    )

    assert selected.classification == SectionClassification.DISCARDED
    assert selected.discard_reason == "not included by CLI keep selector"


def story_to_manifest(section_id, classification, reason):
    from audiobook_pipeline.models import SectionManifest

    return SectionManifest(
        section_id=section_id,
        href=f"{section_id}.xhtml",
        title=section_id,
        order=0,
        classification=classification,
        discard_reason=reason,
        word_count=100,
    )
