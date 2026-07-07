from audiobook_pipeline.models import BookCast, CastCharacter, Segment, SegmentKind, SegmentationResult, Speaker
from audiobook_pipeline.voices import (
    build_book_voice_catalog,
    build_voice_catalog_from_cast,
    resolve_voice_entry,
)


def segmentation(chapter_id: str, speaker: Speaker) -> SegmentationResult:
    narrator = Speaker(
        speaker_id="narrator",
        display_name="Narrator",
        aliases=[],
        is_narrator=True,
        voice_description="Warm, clear narrator voice.",
    )
    return SegmentationResult(
        chapter_id=chapter_id,
        narrator_speaker_id="narrator",
        speakers=[narrator, speaker],
        segments=[
            Segment(
                segment_id="s1",
                order=0,
                speaker_id=speaker.speaker_id,
                kind=SegmentKind.DIALOGUE,
                text="Hello there.",
            )
        ],
    )


def test_book_voice_catalog_merges_aliases_across_chapters() -> None:
    chapter_one = segmentation(
        "chapter-1",
        Speaker(
            speaker_id="elizabeth",
            display_name="Elizabeth Bennet",
            aliases=["Lizzy"],
            voice_description="Bright, intelligent young woman with dry wit.",
        ),
    )
    chapter_two = segmentation(
        "chapter-2",
        Speaker(
            speaker_id="lizzy",
            display_name="Lizzy",
            aliases=["Elizabeth Bennet"],
            voice_description="Bright, intelligent young woman with dry wit.",
        ),
    )

    catalog = build_book_voice_catalog([chapter_one, chapter_two])
    character_voices = [voice for voice in catalog.voices if voice.speaker_id != "narrator"]

    assert len(character_voices) == 1
    assert resolve_voice_entry(catalog, chapter_two.speakers[1]).speaker_id == character_voices[0].speaker_id


def test_voice_catalog_from_cast_has_one_voice_per_character() -> None:
    cast = BookCast(
        characters=[
            CastCharacter(
                name="Narrator",
                aliases=[],
                description="Neutral adult audiobook voice.",
            ),
            CastCharacter(
                name="Victor Frankenstein",
                aliases=["Victor", "Frankenstein"],
                description="Young adult Swiss-French male voice, tense and refined.",
            ),
        ]
    )

    catalog = build_voice_catalog_from_cast(cast)

    assert [voice.display_name for voice in catalog.voices] == ["Narrator", "Victor Frankenstein"]
    assert catalog.voices[1].aliases == ["Victor Frankenstein", "Victor", "Frankenstein"]


def test_voice_catalog_from_cast_can_filter_unused_characters() -> None:
    cast = BookCast(
        characters=[
            CastCharacter(
                name="Narrator",
                aliases=[],
                description="Neutral adult audiobook voice.",
            ),
            CastCharacter(
                name="Victor Frankenstein",
                aliases=["Victor"],
                description="Young adult Swiss-French male voice, tense and refined.",
            ),
            CastCharacter(
                name="Unused Speaker",
                aliases=[],
                description="Adult voice.",
            ),
        ]
    )
    chapter = segmentation(
        "chapter-1",
        Speaker(
            speaker_id="victor-frankenstein",
            display_name="Victor Frankenstein",
            aliases=["Victor"],
            voice_description="Young adult Swiss-French male voice, tense and refined.",
        ),
    )

    catalog = build_voice_catalog_from_cast(cast, [chapter])

    assert [voice.display_name for voice in catalog.voices] == ["Victor Frankenstein"]
