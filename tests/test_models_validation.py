import pytest

from audiobook_pipeline.models import Segment, SegmentKind, SegmentationResult, Speaker
from audiobook_pipeline.validation import reconstruction_score_message, score_segmentation_reconstruction


def test_segmentation_requires_known_speaker_ids() -> None:
    with pytest.raises(ValueError):
        SegmentationResult(
            chapter_id="chapter-1",
            narrator_speaker_id="narrator",
            speakers=[
                Speaker(
                    speaker_id="narrator",
                    display_name="Narrator",
                    is_narrator=True,
                    voice_description="Warm, clear narrator voice.",
                )
            ],
            segments=[
                Segment(
                    segment_id="s1",
                    order=0,
                    speaker_id="unknown",
                    kind=SegmentKind.NARRATION,
                    text="The story begins.",
                )
            ],
        )


def test_segmentation_reconstruction_returns_low_score_for_missing_text() -> None:
    segmentation = SegmentationResult(
        chapter_id="chapter-1",
        narrator_speaker_id="narrator",
        speakers=[
            Speaker(
                speaker_id="narrator",
                display_name="Narrator",
                is_narrator=True,
                voice_description="Warm, clear narrator voice.",
            )
        ],
        segments=[
            Segment(
                segment_id="s1",
                order=0,
                speaker_id="narrator",
                kind=SegmentKind.NARRATION,
                text="The story begins.",
            )
        ],
    )

    score = score_segmentation_reconstruction(
        "The story begins. Then a lot of important text disappears.", segmentation
    )

    assert score < 0.985


def test_reconstruction_score_does_not_collapse_on_long_repeated_prose() -> None:
    repeated = "nothing is more painful to the human mind "
    chapter_text = "Chapter IX " + repeated * 300
    segmentation = SegmentationResult(
        chapter_id="chapter-1",
        narrator_speaker_id="narrator",
        speakers=[
            Speaker(
                speaker_id="narrator",
                display_name="Narrator",
                is_narrator=True,
                voice_description="Warm, clear narrator voice.",
            )
        ],
        segments=[
            Segment(
                segment_id="s1",
                order=0,
                speaker_id="narrator",
                kind=SegmentKind.NARRATION,
                text=repeated * 300,
            )
        ],
    )

    score = score_segmentation_reconstruction(chapter_text, segmentation)

    assert score > 0.99


def test_reconstruction_score_message_mentions_likely_problem() -> None:
    message = reconstruction_score_message("chapter-1", 0.974)

    assert "warning" in message
    assert "dropped, rewritten, or reordered" in message
