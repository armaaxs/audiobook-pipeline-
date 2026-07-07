from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .json_io import read_model, write_model
from .models import Segment, SegmentationResult, Speaker


@dataclass(frozen=True)
class SpeakerEdit:
    source: str
    target: str

    @classmethod
    def parse(cls, raw: str) -> "SpeakerEdit":
        source, target = _split_assignment(raw, "merge")
        if source == target:
            raise ValueError("merge source and target must be different")
        return cls(source=source, target=target)


@dataclass(frozen=True)
class SpeakerValueEdit:
    speaker_id: str
    value: str

    @classmethod
    def parse(cls, raw: str, label: str) -> "SpeakerValueEdit":
        speaker_id, value = _split_assignment(raw, label)
        return cls(speaker_id=speaker_id, value=value)


@dataclass(frozen=True)
class ReviewOptions:
    chapter_id: str | None = None
    show_segments: bool = False
    merges: tuple[SpeakerEdit, ...] = ()
    renames: tuple[SpeakerValueEdit, ...] = ()
    aliases: tuple[SpeakerValueEdit, ...] = ()
    voice_descriptions: tuple[SpeakerValueEdit, ...] = ()

    def has_edits(self) -> bool:
        return bool(self.merges or self.renames or self.aliases or self.voice_descriptions)


def review_segmentations(out_dir: Path, options: ReviewOptions) -> str:
    manifest_paths = segmentation_manifest_paths(out_dir, options.chapter_id)
    if not manifest_paths:
        raise FileNotFoundError(f"no segmentation manifests found in {out_dir / 'manifests'}")

    lines: list[str] = []
    edited_count = 0
    for path in manifest_paths:
        segmentation = read_model(path, SegmentationResult)
        if options.has_edits():
            segmentation = apply_review_edits(segmentation, options)
            write_model(path, segmentation)
            edited_count += 1
        lines.extend(format_segmentation_summary(segmentation, show_segments=options.show_segments))

    if edited_count:
        lines.append(f"edited {edited_count} segmentation manifest(s)")
    return "\n".join(lines)


def segmentation_manifest_paths(out_dir: Path, chapter_id: str | None = None) -> list[Path]:
    manifests_dir = out_dir / "manifests"
    if chapter_id:
        path = manifests_dir / f"{chapter_id}.segmentation.json"
        return [path] if path.exists() else []
    return sorted(manifests_dir.glob("*.segmentation.json"))


def apply_review_edits(
    segmentation: SegmentationResult, options: ReviewOptions
) -> SegmentationResult:
    edited = segmentation
    for merge in options.merges:
        edited = merge_speakers(edited, merge.source, merge.target)
    for rename in options.renames:
        edited = update_speaker(edited, rename.speaker_id, display_name=rename.value)
    for alias in options.aliases:
        edited = update_speaker(edited, alias.speaker_id, add_alias=alias.value)
    for voice in options.voice_descriptions:
        edited = update_speaker(edited, voice.speaker_id, voice_description=voice.value)
    return edited


def merge_speakers(segmentation: SegmentationResult, source_id: str, target_id: str) -> SegmentationResult:
    speakers_by_id = {speaker.speaker_id: speaker for speaker in segmentation.speakers}
    if source_id not in speakers_by_id:
        raise ValueError(f"merge source speaker not found in {segmentation.chapter_id}: {source_id}")
    if target_id not in speakers_by_id:
        raise ValueError(f"merge target speaker not found in {segmentation.chapter_id}: {target_id}")

    source = speakers_by_id[source_id]
    target = speakers_by_id[target_id]
    if source.is_narrator and not target.is_narrator:
        raise ValueError("cannot merge narrator into a non-narrator speaker")

    merged_aliases = _unique_preserving_order(
        [
            *target.aliases,
            source.display_name,
            source.speaker_id,
            *source.aliases,
        ]
    )
    speakers = [
        speaker.model_copy(update={"aliases": merged_aliases})
        if speaker.speaker_id == target_id
        else speaker
        for speaker in segmentation.speakers
        if speaker.speaker_id != source_id
    ]
    segments = [
        segment.model_copy(update={"speaker_id": target_id})
        if segment.speaker_id == source_id
        else segment
        for segment in segmentation.segments
    ]
    narrator_id = target_id if segmentation.narrator_speaker_id == source_id else segmentation.narrator_speaker_id
    return segmentation.model_copy(
        update={
            "narrator_speaker_id": narrator_id,
            "speakers": speakers,
            "segments": segments,
        }
    )


def update_speaker(
    segmentation: SegmentationResult,
    speaker_id: str,
    display_name: str | None = None,
    add_alias: str | None = None,
    voice_description: str | None = None,
) -> SegmentationResult:
    found = False
    speakers: list[Speaker] = []
    for speaker in segmentation.speakers:
        if speaker.speaker_id != speaker_id:
            speakers.append(speaker)
            continue
        found = True
        update: dict[str, object] = {}
        if display_name is not None:
            update["display_name"] = display_name
        if add_alias is not None:
            update["aliases"] = _unique_preserving_order([*speaker.aliases, add_alias])
        if voice_description is not None:
            update["voice_description"] = voice_description
        speakers.append(speaker.model_copy(update=update))
    if not found:
        raise ValueError(f"speaker not found in {segmentation.chapter_id}: {speaker_id}")
    return segmentation.model_copy(update={"speakers": speakers})


def format_segmentation_summary(segmentation: SegmentationResult, show_segments: bool = False) -> list[str]:
    counts = Counter(segment.speaker_id for segment in segmentation.segments)
    lines = [
        f"{segmentation.chapter_id}",
        f"  narrator: {segmentation.narrator_speaker_id}",
        "  speakers:",
    ]
    for speaker in segmentation.speakers:
        alias_text = f" aliases={speaker.aliases}" if speaker.aliases else ""
        lines.append(
            f"    {speaker.speaker_id}: {speaker.display_name}"
            f" segments={counts[speaker.speaker_id]}{alias_text}"
        )
        lines.append(f"      voice: {speaker.voice_description}")

    if show_segments:
        lines.append("  segments:")
        for segment in segmentation.segments:
            unknown = " unknown" if segment.unknown_speaker else ""
            style = (
                f" | style: {segment.style_instruction}"
                if segment.style_instruction
                else ""
            )
            lines.append(
                f"    {segment.order:04d} {segment.speaker_id} {segment.kind}{unknown}: "
                f"{_preview(segment)}{style}"
            )
    return lines


def _preview(segment: Segment, limit: int = 120) -> str:
    text = " ".join(segment.text.split())
    if len(text) <= limit:
        return text
    return f"{text[: limit - 3]}..."


def _split_assignment(raw: str, label: str) -> tuple[str, str]:
    if "=" not in raw:
        raise ValueError(f"{label} must use FROM=TO format")
    left, right = raw.split("=", 1)
    left = left.strip()
    right = right.strip()
    if not left or not right:
        raise ValueError(f"{label} must include both sides of FROM=TO")
    return left, right


def _unique_preserving_order(values: list[str]) -> list[str]:
    clean: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = value.casefold().strip()
        if not normalized or normalized in seen:
            continue
        clean.append(value)
        seen.add(normalized)
    return clean
