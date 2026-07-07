from pathlib import Path

from audiobook_pipeline.models import SubtitleCue
from audiobook_pipeline.subtitles import (
    TimedSubtitleClip,
    format_srt_timestamp,
    group_subtitle_clips,
    normalize_subtitle_text,
    write_srt,
)


def test_format_srt_timestamp() -> None:
    assert format_srt_timestamp(0) == "00:00:00,000"
    assert format_srt_timestamp(3_661_234) == "01:01:01,234"


def test_write_srt_outputs_davinci_compatible_blocks(tmp_path: Path) -> None:
    path = tmp_path / "chapter.srt"
    cues = [
        SubtitleCue(
            index=1,
            start_ms=0,
            end_ms=1250,
            speaker_ids=["narrator"],
            text="Narrator: The story begins.",
        ),
        SubtitleCue(
            index=2,
            start_ms=1250,
            end_ms=3000,
            speaker_ids=["gatsby"],
            text="Gatsby: Old sport.",
        ),
    ]

    write_srt(path, cues)

    assert path.read_text(encoding="utf-8") == (
        "1\n"
        "00:00:00,000 --> 00:00:01,250\n"
        "Narrator: The story begins.\n"
        "\n"
        "2\n"
        "00:00:01,250 --> 00:00:03,000\n"
        "Gatsby: Old sport.\n"
    )


def test_group_subtitle_clips_preserves_speaker_labels_and_order() -> None:
    cues = group_subtitle_clips(
        [
            TimedSubtitleClip("narrator", "Narrator", "he said.", 0, 500),
            TimedSubtitleClip("gatsby", "Jay Gatsby", "Old sport.", 500, 1100),
            TimedSubtitleClip("gatsby", "Jay Gatsby", "Come in.", 1100, 1700),
        ]
    )

    assert len(cues) == 1
    assert cues[0].start_ms == 0
    assert cues[0].end_ms == 1700
    assert cues[0].speaker_ids == ["narrator", "gatsby"]
    assert cues[0].text == "Narrator: he said.\nJay Gatsby: Old sport. Come in."


def test_normalize_subtitle_text_removes_bom_and_collapses_whitespace() -> None:
    assert normalize_subtitle_text("\ufeff  Hello,\n\nold sport.  ") == "Hello, old sport."
