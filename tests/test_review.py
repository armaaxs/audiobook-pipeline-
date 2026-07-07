from pathlib import Path

from audiobook_pipeline.json_io import write_model
from audiobook_pipeline.models import Segment, SegmentKind, SegmentationResult, Speaker
from audiobook_pipeline.review import (
    ReviewOptions,
    SpeakerEdit,
    SpeakerValueEdit,
    merge_speakers,
    review_segmentations,
)


def sample_segmentation() -> SegmentationResult:
    return SegmentationResult(
        chapter_id="chapter-1",
        narrator_speaker_id="narrator",
        speakers=[
            Speaker(
                speaker_id="narrator",
                display_name="Narrator",
                is_narrator=True,
                voice_description="Warm, clear narrator voice.",
            ),
            Speaker(
                speaker_id="lizzy",
                display_name="Lizzy",
                aliases=["Miss Bennet"],
                voice_description="Bright, witty young woman.",
            ),
            Speaker(
                speaker_id="elizabeth",
                display_name="Elizabeth Bennet",
                aliases=[],
                voice_description="Bright, witty young woman.",
            ),
        ],
        segments=[
            Segment(
                segment_id="s1",
                order=0,
                speaker_id="lizzy",
                kind=SegmentKind.DIALOGUE,
                text="Hello.",
            ),
            Segment(
                segment_id="s2",
                order=1,
                speaker_id="narrator",
                kind=SegmentKind.NARRATION,
                text="She smiled.",
            ),
        ],
    )


def test_merge_speakers_repoints_segments_and_keeps_aliases() -> None:
    merged = merge_speakers(sample_segmentation(), "lizzy", "elizabeth")

    assert [speaker.speaker_id for speaker in merged.speakers] == ["narrator", "elizabeth"]
    assert merged.segments[0].speaker_id == "elizabeth"
    assert "Lizzy" in merged.speakers[1].aliases
    assert "Miss Bennet" in merged.speakers[1].aliases


def test_review_segmentation_edits_manifest(tmp_path: Path) -> None:
    manifests = tmp_path / "manifests"
    write_model(manifests / "chapter-1.segmentation.json", sample_segmentation())

    output = review_segmentations(
        tmp_path,
        ReviewOptions(
            merges=(SpeakerEdit("lizzy", "elizabeth"),),
            aliases=(SpeakerValueEdit("elizabeth", "Lizzy Bennet"),),
        ),
    )

    assert "edited 1 segmentation manifest(s)" in output
    assert "elizabeth: Elizabeth Bennet segments=1" in output
