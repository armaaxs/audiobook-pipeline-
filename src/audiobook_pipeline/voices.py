from __future__ import annotations

from .exceptions import ValidationError
from .models import BookCast, SegmentationResult, Speaker, VoiceCatalog, VoiceEntry
from .text import slugify


def build_voice_catalog_from_cast(
    cast: BookCast, segmentations: list[SegmentationResult] | None = None
) -> VoiceCatalog:
    used_names = _used_display_names(segmentations) if segmentations is not None else None
    entries: list[VoiceEntry] = []
    for character in cast.characters:
        if used_names is not None and character.name not in used_names:
            continue
        entries.append(
            VoiceEntry(
                speaker_id=_unique_speaker_id(slugify(character.name, "speaker"), entries),
                display_name=character.name,
                aliases=[character.name, *character.aliases],
                voice_description=character.description,
            )
        )
    return VoiceCatalog(chapter_id=None, voices=entries)


def build_book_voice_catalog(segmentations: list[SegmentationResult]) -> VoiceCatalog:
    entries: list[VoiceEntry] = []
    key_to_index: dict[str, int] = {}

    for segmentation in segmentations:
        for speaker in segmentation.speakers:
            key = _speaker_key(speaker)
            aliases = _speaker_aliases(speaker)
            if key in key_to_index:
                existing = entries[key_to_index[key]]
                merged_aliases = sorted(set(existing.aliases) | set(aliases), key=str.casefold)
                entries[key_to_index[key]] = existing.model_copy(update={"aliases": merged_aliases})
                continue

            speaker_id = _unique_speaker_id(slugify(speaker.display_name, speaker.speaker_id), entries)
            key_to_index[key] = len(entries)
            entries.append(
                VoiceEntry(
                    speaker_id=speaker_id,
                    display_name=speaker.display_name,
                    aliases=aliases,
                    voice_description=speaker.voice_description,
                )
            )

    return VoiceCatalog(chapter_id=None, voices=entries)


def resolve_voice_entry(catalog: VoiceCatalog, speaker: Speaker) -> VoiceEntry:
    local_aliases = {_normalize_alias(alias) for alias in _speaker_aliases(speaker)}
    for voice in catalog.voices:
        voice_aliases = {_normalize_alias(alias) for alias in [voice.speaker_id, voice.display_name, *voice.aliases]}
        if local_aliases & voice_aliases:
            return voice
    raise ValidationError(f"no book-level voice found for speaker: {speaker.speaker_id}")


def speaker_by_id(segmentation: SegmentationResult) -> dict[str, Speaker]:
    return {speaker.speaker_id: speaker for speaker in segmentation.speakers}


def _speaker_key(speaker: Speaker) -> str:
    if speaker.is_narrator:
        return "narrator"
    aliases = [_normalize_alias(alias) for alias in [speaker.display_name, *speaker.aliases]]
    aliases = [alias for alias in aliases if alias]
    return sorted(aliases)[0] if aliases else _normalize_alias(speaker.speaker_id)


def _speaker_aliases(speaker: Speaker) -> list[str]:
    aliases = [speaker.speaker_id, speaker.display_name, *speaker.aliases]
    clean: list[str] = []
    seen: set[str] = set()
    for alias in aliases:
        normalized = _normalize_alias(alias)
        if normalized and normalized not in seen:
            clean.append(alias)
            seen.add(normalized)
    return clean


def _normalize_alias(alias: str) -> str:
    return slugify(alias).replace("-", "")


def _unique_speaker_id(base: str, entries: list[VoiceEntry]) -> str:
    existing = {entry.speaker_id for entry in entries}
    candidate = base
    index = 2
    while candidate in existing:
        candidate = f"{base}-{index}"
        index += 1
    return candidate


def _used_display_names(segmentations: list[SegmentationResult]) -> set[str]:
    used: set[str] = set()
    for segmentation in segmentations:
        speakers = speaker_by_id(segmentation)
        for segment in segmentation.segments:
            used.add(speakers[segment.speaker_id].display_name)
    return used
