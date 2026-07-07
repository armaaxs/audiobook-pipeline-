from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .audio import audio_duration_ms
from .exceptions import ProviderError
from .models import ChapterSubtitleManifest, ChapterText, RenderPlan, RenderStatus, SubtitleCue
from .text import normalize_text


MAX_CUE_MS = 6000
MIN_CUE_MS = 1200
MAX_CUE_CHARS = 220
MAX_CUE_SPEAKERS = 3


@dataclass(frozen=True)
class TimedSubtitleClip:
    speaker_id: str
    speaker_name: str
    text: str
    start_ms: int
    end_ms: int


def build_chapter_subtitle_manifest(
    chapter: ChapterText,
    plan: RenderPlan,
    speaker_names: dict[str, str],
    subtitle_path: Path,
) -> ChapterSubtitleManifest:
    timed_clips = timed_subtitle_clips(plan, speaker_names)
    cues = group_subtitle_clips(timed_clips)
    return ChapterSubtitleManifest(
        chapter_id=chapter.chapter_id,
        title=chapter.title,
        subtitle_path=str(subtitle_path),
        cues=cues,
    )


def timed_subtitle_clips(
    plan: RenderPlan,
    speaker_names: dict[str, str],
) -> list[TimedSubtitleClip]:
    timed: list[TimedSubtitleClip] = []
    cursor_ms = 0
    for clip in plan.clips:
        clip_path = Path(clip.output_path)
        if clip.status != RenderStatus.COMPLETE and not clip_path.exists():
            raise ProviderError(f"cannot subtitle incomplete clip: {clip.clip_id}")
        text = normalize_subtitle_text(clip.text)
        duration_ms = audio_duration_ms(clip_path)
        start_ms = cursor_ms
        end_ms = cursor_ms + duration_ms
        cursor_ms = end_ms
        if not text:
            continue
        timed.append(
            TimedSubtitleClip(
                speaker_id=clip.speaker_id,
                speaker_name=speaker_names.get(clip.speaker_id, clip.speaker_id),
                text=text,
                start_ms=start_ms,
                end_ms=end_ms,
            )
        )
    return timed


def group_subtitle_clips(clips: list[TimedSubtitleClip]) -> list[SubtitleCue]:
    cues: list[SubtitleCue] = []
    current: list[TimedSubtitleClip] = []
    for clip in clips:
        if current and _should_start_new_cue(current, clip):
            cues.append(_cue_from_clips(len(cues) + 1, current))
            current = []
        current.append(clip)
    if current:
        cues.append(_cue_from_clips(len(cues) + 1, current))
    return cues


def write_srt(path: Path, cues: list[SubtitleCue]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks = [
        f"{cue.index}\n"
        f"{format_srt_timestamp(cue.start_ms)} --> {format_srt_timestamp(cue.end_ms)}\n"
        f"{cue.text}"
        for cue in cues
    ]
    path.write_text("\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")
    return path


def format_srt_timestamp(milliseconds: int) -> str:
    if milliseconds < 0:
        raise ValueError("SRT timestamp cannot be negative")
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def normalize_subtitle_text(text: str) -> str:
    return normalize_text(text.replace("\ufeff", ""))


def _should_start_new_cue(current: list[TimedSubtitleClip], next_clip: TimedSubtitleClip) -> bool:
    start_ms = current[0].start_ms
    duration_with_next = next_clip.end_ms - start_ms
    chars_with_next = _cue_char_count([*current, next_clip])
    speaker_count_with_next = len({clip.speaker_id for clip in [*current, next_clip]})
    current_duration = current[-1].end_ms - start_ms

    if current_duration < MIN_CUE_MS:
        return False
    if duration_with_next > MAX_CUE_MS:
        return True
    if chars_with_next > MAX_CUE_CHARS:
        return True
    return speaker_count_with_next > MAX_CUE_SPEAKERS


def _cue_from_clips(index: int, clips: list[TimedSubtitleClip]) -> SubtitleCue:
    speaker_ids: list[str] = []
    for clip in clips:
        if clip.speaker_id not in speaker_ids:
            speaker_ids.append(clip.speaker_id)
    return SubtitleCue(
        index=index,
        start_ms=clips[0].start_ms,
        end_ms=clips[-1].end_ms,
        speaker_ids=speaker_ids,
        text=_cue_text(clips),
    )


def _cue_text(clips: list[TimedSubtitleClip]) -> str:
    lines: list[tuple[str, str]] = []
    for clip in clips:
        if lines and lines[-1][0] == clip.speaker_name:
            speaker_name, text = lines[-1]
            lines[-1] = (speaker_name, f"{text} {clip.text}")
        else:
            lines.append((clip.speaker_name, clip.text))
    return "\n".join(f"{speaker_name}: {text}" for speaker_name, text in lines)


def _cue_char_count(clips: list[TimedSubtitleClip]) -> int:
    return len(_cue_text(clips))
