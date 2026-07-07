from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .text import (
    loose_identity_key,
    slugify,
    title_alias_conflicts,
    title_alias_variants,
    title_group_for_name,
)


SCHEMA_VERSION = "1.0"
FIRST_NAME_TITLE_GROUP_HINTS = {
    "caroline": "female_unmarried",
    "eliza": "female_unmarried",
    "elizabeth": "female_unmarried",
    "jane": "female_unmarried",
    "louisa": "female_married",
    "mary": "female_unmarried",
    "charles": "male",
    "darcy": "male",
    "fitzwilliam": "male",
    "george": "male",
    "henry": "male",
    "john": "male",
    "victor": "male",
}


def utc_now() -> datetime:
    return datetime.now(UTC)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class SectionClassification(StrEnum):
    STORY = "story"
    FRONT_MATTER = "front_matter"
    BACK_MATTER = "back_matter"
    NAVIGATION = "navigation"
    DISCARDED = "discarded"


class SegmentKind(StrEnum):
    NARRATION = "narration"
    DIALOGUE = "dialogue"
    THOUGHT = "thought"
    SOUND = "sound"


class AtomKind(StrEnum):
    NARRATION = "narration"
    QUOTED_DIALOGUE = "quoted_dialogue"


class RenderStatus(StrEnum):
    PENDING = "pending"
    COMPLETE = "complete"
    FAILED = "failed"
    SKIPPED = "skipped"


class SectionManifest(StrictModel):
    section_id: str
    href: str
    title: str | None = None
    order: int = Field(ge=0)
    classification: SectionClassification
    discard_reason: str | None = None
    word_count: int = Field(ge=0)


class BookManifest(StrictModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    source_path: str
    source_sha256: str
    title: str | None = None
    author: str | None = None
    language: str | None = None
    generated_at: datetime = Field(default_factory=utc_now)
    sections: list[SectionManifest]
    chapter_ids: list[str]

    @model_validator(mode="after")
    def chapter_ids_are_story_sections(self) -> "BookManifest":
        story_ids = {
            section.section_id
            for section in self.sections
            if section.classification == SectionClassification.STORY
        }
        unknown = [chapter_id for chapter_id in self.chapter_ids if chapter_id not in story_ids]
        if unknown:
            raise ValueError(f"chapter_ids must reference story sections only: {unknown}")
        return self


class ChapterText(StrictModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    chapter_id: str
    order: int = Field(ge=0)
    title: str | None = None
    text: str = Field(min_length=1)
    source_href: str
    source_word_count: int = Field(ge=1)


class TextAtom(StrictModel):
    atom_id: str = Field(pattern=r"^a\d{5}$")
    order: int = Field(ge=0)
    text: str = Field(min_length=1)
    kind: AtomKind


class ChapterAtoms(StrictModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    chapter_id: str
    atoms: list[TextAtom] = Field(min_length=1)

    @model_validator(mode="after")
    def atoms_are_ordered_and_unique(self) -> "ChapterAtoms":
        orders = [atom.order for atom in self.atoms]
        if orders != list(range(len(self.atoms))):
            raise ValueError("atoms must be in contiguous order")
        atom_ids = [atom.atom_id for atom in self.atoms]
        if len(atom_ids) != len(set(atom_ids)):
            raise ValueError("atom_id values must be unique")
        return self


class CastCharacter(StrictModel):
    name: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    description: str = Field(min_length=1, max_length=800)

    @field_validator("name", "description")
    @classmethod
    def trim_text_fields(cls, value: str) -> str:
        return value.strip()

    @field_validator("aliases")
    @classmethod
    def aliases_are_unique(cls, aliases: list[str]) -> list[str]:
        clean: list[str] = []
        seen: set[str] = set()
        for alias in aliases:
            normalized = alias.strip()
            key = normalized.casefold()
            if normalized and key not in seen:
                clean.append(normalized)
                seen.add(key)
        return clean


class BookCast(StrictModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    characters: list[CastCharacter] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def normalize_cast_characters(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        characters = data.get("characters")
        if not isinstance(characters, list):
            return data

        characters = _promote_conflicting_titled_aliases(characters)
        characters = _merge_duplicate_character_names(characters)
        return {**data, "characters": characters}

    @model_validator(mode="after")
    def cast_is_canonical(self) -> "BookCast":
        names = [character.name for character in self.characters]
        if len(names) != len(set(names)):
            raise ValueError("character names must be unique")
        narrator_count = sum(1 for name in names if name == "Narrator")
        if narrator_count != 1:
            raise ValueError("cast must contain exactly one Narrator character")
        return self


class CastDiscoveryProgress(StrictModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    chapter_ids: list[str]
    completed_chapter_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def completed_chapters_reference_selected_chapters(self) -> "CastDiscoveryProgress":
        chapter_id_set = set(self.chapter_ids)
        unknown = [
            chapter_id
            for chapter_id in self.completed_chapter_ids
            if chapter_id not in chapter_id_set
        ]
        if unknown:
            raise ValueError(f"completed_chapter_ids must reference chapter_ids: {unknown}")
        if len(self.completed_chapter_ids) != len(set(self.completed_chapter_ids)):
            raise ValueError("completed_chapter_ids must be unique")
        return self


def _promote_conflicting_titled_aliases(characters: list[Any]) -> list[Any]:
    normalized: list[Any] = []
    promoted: list[dict[str, Any]] = []
    existing_names = {
        _character_name(character).casefold().strip()
        for character in characters
        if _character_name(character)
    }

    for character in characters:
        name = _character_name(character)
        aliases = _character_aliases(character)
        if not name:
            normalized.append(character)
            continue

        clean_aliases: list[str] = []
        promoted_for_character: list[dict[str, Any]] = []
        inferred_group = _inferred_title_group(name, aliases)
        for alias in aliases:
            if _alias_conflicts_with_character(name, alias, aliases, inferred_group):
                alias_name = str(alias).strip()
                key = alias_name.casefold()
                if alias_name and key not in existing_names:
                    promoted_character = {
                        "name": alias_name,
                        "aliases": [
                            variant
                            for variant in title_alias_variants(alias_name)
                            if variant.casefold() != key
                        ],
                        "description": _promoted_voice_description(alias_name),
                    }
                    promoted_for_character.append(promoted_character)
                    promoted.append(promoted_character)
                    existing_names.add(key)
                continue
            clean_aliases.append(alias)

        if len(promoted_for_character) == 1:
            clean_aliases = _move_stray_given_aliases_to_promoted_character(
                name, clean_aliases, promoted_for_character[0]
            )

        normalized.append(_character_with_aliases(character, clean_aliases))

    return [*normalized, *promoted]


def _merge_duplicate_character_names(characters: list[Any]) -> list[Any]:
    merged: list[Any] = []
    name_to_index: dict[str, int] = {}
    for character in characters:
        name = _character_name(character)
        key = name.casefold().strip()
        if not key:
            merged.append(character)
            continue

        existing_index = name_to_index.get(key)
        if existing_index is None:
            name_to_index[key] = len(merged)
            merged.append(character)
            continue

        existing = merged[existing_index]
        aliases = _unique_strings(
            [*_character_aliases(existing), *_character_aliases(character)],
            name,
        )
        description = _character_description(existing) or _character_description(character)
        merged[existing_index] = _character_with_fields(
            existing,
            aliases=aliases,
            description=description,
        )
    return merged


def _character_name(character: Any) -> str:
    if isinstance(character, CastCharacter):
        return character.name
    if isinstance(character, dict):
        return str(character.get("name", "")).strip()
    return ""


def _character_aliases(character: Any) -> list[str]:
    if isinstance(character, CastCharacter):
        return character.aliases
    if isinstance(character, dict):
        return [str(alias) for alias in character.get("aliases", [])]
    return []


def _character_description(character: Any) -> str:
    if isinstance(character, CastCharacter):
        return character.description
    if isinstance(character, dict):
        return str(character.get("description", "")).strip()
    return ""


def _character_with_aliases(character: Any, aliases: list[str]) -> Any:
    return _character_with_fields(character, aliases=aliases)


def _character_with_fields(
    character: Any,
    *,
    aliases: list[str] | None = None,
    description: str | None = None,
) -> Any:
    update: dict[str, Any] = {}
    if aliases is not None:
        update["aliases"] = aliases
    if description is not None:
        update["description"] = description
    if isinstance(character, CastCharacter):
        return character.model_copy(update=update)
    if isinstance(character, dict):
        return {**character, **update}
    return character


def _promoted_voice_description(name: str) -> str:
    group = title_group_for_name(name)
    if group == "male":
        return "Adult male voice, clear natural literary dialogue, steady diction."
    if group in {"female_unmarried", "female_married"}:
        return "Adult female voice, clear natural literary dialogue, steady diction."
    return "Adult voice, clear natural literary dialogue, steady diction."


def _alias_conflicts_with_character(
    name: str,
    alias: str,
    aliases: list[str],
    inferred_group: str | None,
) -> bool:
    if title_alias_conflicts(name, alias):
        return True

    alias_group = title_group_for_name(alias)
    if not alias_group or not _same_loose_surname(name, alias):
        return False
    if loose_identity_key(name) == loose_identity_key(alias):
        return False

    group = inferred_group or _inferred_title_group(name, aliases)
    return bool(group and alias_group != group)


def _inferred_title_group(name: str, aliases: list[str]) -> str | None:
    group = title_group_for_name(name)
    if group:
        return group

    first_name = _first_name_key(name)
    hinted = FIRST_NAME_TITLE_GROUP_HINTS.get(first_name)
    if hinted:
        return hinted

    alias_groups = {
        group
        for alias in aliases
        if (group := title_group_for_name(alias)) and _same_loose_surname(name, alias)
    }
    if len(alias_groups) == 1:
        return next(iter(alias_groups))
    return None


def _move_stray_given_aliases_to_promoted_character(
    name: str,
    aliases: list[str],
    promoted_character: dict[str, Any],
) -> list[str]:
    name_parts = set(slugify(name).split("-"))
    kept: list[str] = []
    promoted_aliases = list(promoted_character.get("aliases", []))
    for alias in aliases:
        parts = [part for part in slugify(alias).split("-") if part]
        if len(parts) == 1 and parts[0] not in name_parts:
            promoted_aliases.append(alias)
        else:
            kept.append(alias)
    promoted_character["aliases"] = _unique_strings(promoted_aliases, promoted_character["name"])
    return kept


def _same_loose_surname(left: str, right: str) -> bool:
    left_parts = [part for part in loose_identity_key(left).split("-") if part]
    right_parts = [part for part in loose_identity_key(right).split("-") if part]
    return bool(left_parts and right_parts and left_parts[-1] == right_parts[-1])


def _first_name_key(value: str) -> str:
    parts = [part for part in loose_identity_key(value).split("-") if part]
    return parts[0] if parts else ""


def _unique_strings(values: list[str], self_name: str) -> list[str]:
    clean: list[str] = []
    seen = {self_name.casefold().strip()}
    for value in values:
        normalized = value.strip()
        key = normalized.casefold()
        if normalized and key not in seen:
            clean.append(normalized)
            seen.add(key)
    return clean


class AtomAssignment(StrictModel):
    atom_id: str = Field(pattern=r"^a\d{5}$")
    speaker: str = Field(min_length=1)
    unknown: bool = False

    @field_validator("speaker")
    @classmethod
    def trim_speaker(cls, value: str) -> str:
        return value.strip()


class AtomAssignmentResult(StrictModel):
    assignments: list[AtomAssignment] = Field(min_length=1)


class SegmentStyleInstruction(StrictModel):
    segment_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    style_instruction: str = Field(min_length=1, max_length=500)

    @field_validator("style_instruction")
    @classmethod
    def trim_style_instruction(cls, value: str) -> str:
        clean = value.strip()
        if not clean:
            raise ValueError("style_instruction cannot be blank")
        return clean


class SegmentStyleResult(StrictModel):
    segment_styles: list[SegmentStyleInstruction] = Field(min_length=1)

    @model_validator(mode="after")
    def segment_ids_are_unique(self) -> "SegmentStyleResult":
        segment_ids = [style.segment_id for style in self.segment_styles]
        if len(segment_ids) != len(set(segment_ids)):
            raise ValueError("segment style segment_id values must be unique")
        return self


class Speaker(StrictModel):
    speaker_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    display_name: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    is_narrator: bool = False
    voice_description: str = Field(min_length=1, max_length=800)

    @field_validator("aliases")
    @classmethod
    def aliases_are_unique(cls, aliases: list[str]) -> list[str]:
        normalized = [alias.casefold().strip() for alias in aliases]
        if len(normalized) != len(set(normalized)):
            raise ValueError("speaker aliases must be unique per speaker")
        return aliases


class Segment(StrictModel):
    segment_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    order: int = Field(ge=0)
    speaker_id: str
    kind: SegmentKind
    text: str = Field(min_length=1)
    unknown_speaker: bool = False
    style_instruction: str | None = Field(default=None, max_length=500)

    @field_validator("style_instruction")
    @classmethod
    def trim_optional_style_instruction(cls, value: str | None) -> str | None:
        if value is None:
            return None
        clean = value.strip()
        return clean or None


class SegmentationResult(StrictModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    chapter_id: str
    narrator_speaker_id: str
    speakers: list[Speaker] = Field(min_length=1)
    segments: list[Segment] = Field(min_length=1)

    @model_validator(mode="after")
    def references_are_consistent(self) -> "SegmentationResult":
        speaker_ids = [speaker.speaker_id for speaker in self.speakers]
        if len(speaker_ids) != len(set(speaker_ids)):
            raise ValueError("speaker_id values must be unique")
        speaker_id_set = set(speaker_ids)
        if self.narrator_speaker_id not in speaker_id_set:
            raise ValueError("narrator_speaker_id must reference a speaker")
        narrator_count = sum(1 for speaker in self.speakers if speaker.is_narrator)
        if narrator_count != 1:
            raise ValueError("exactly one speaker must be marked as narrator")
        for segment in self.segments:
            if segment.speaker_id not in speaker_id_set:
                raise ValueError(f"segment references unknown speaker_id: {segment.speaker_id}")
        orders = [segment.order for segment in self.segments]
        if orders != sorted(orders):
            raise ValueError("segments must be sorted by order")
        return self


class VoiceEntry(StrictModel):
    speaker_id: str
    display_name: str
    aliases: list[str] = Field(default_factory=list)
    voice_description: str
    design_sample_path: str | None = None
    deepinfra_voice_id: str | None = None


class VoiceCatalog(StrictModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    chapter_id: str | None = None
    voices: list[VoiceEntry]

    @model_validator(mode="after")
    def voice_ids_are_unique(self) -> "VoiceCatalog":
        speaker_ids = [voice.speaker_id for voice in self.voices]
        if len(speaker_ids) != len(set(speaker_ids)):
            raise ValueError("voice speaker_id values must be unique")
        return self


class RenderClip(StrictModel):
    clip_id: str
    chapter_id: str
    segment_id: str
    order: int = Field(ge=0)
    speaker_id: str
    voice_id: str | None = None
    text: str = Field(min_length=1)
    style_instruction: str | None = Field(default=None, max_length=500)
    output_path: str
    status: RenderStatus = RenderStatus.PENDING
    error: str | None = None

    @field_validator("style_instruction")
    @classmethod
    def trim_optional_style_instruction(cls, value: str | None) -> str | None:
        if value is None:
            return None
        clean = value.strip()
        return clean or None


class RenderPlan(StrictModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    chapter_id: str
    clips: list[RenderClip]

    @model_validator(mode="after")
    def clips_are_sorted(self) -> "RenderPlan":
        orders = [clip.order for clip in self.clips]
        if orders != sorted(orders):
            raise ValueError("clips must be sorted by order")
        return self


class ChapterAudioManifest(StrictModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    chapter_id: str
    title: str | None = None
    clip_paths: list[str]
    final_audio_path: str
    subtitle_path: str | None = None
    output_format: Literal["mp3"] = "mp3"
    generated_at: datetime = Field(default_factory=utc_now)


class SubtitleCue(StrictModel):
    index: int = Field(ge=1)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    speaker_ids: list[str] = Field(min_length=1)
    text: str = Field(min_length=1)

    @model_validator(mode="after")
    def cue_has_positive_duration(self) -> "SubtitleCue":
        if self.end_ms <= self.start_ms:
            raise ValueError("subtitle cue end_ms must be greater than start_ms")
        return self


class ChapterSubtitleManifest(StrictModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    chapter_id: str
    title: str | None = None
    subtitle_path: str
    cues: list[SubtitleCue]
    generated_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def cues_are_sorted_and_non_overlapping(self) -> "ChapterSubtitleManifest":
        expected_index = 1
        previous_end_ms = 0
        for cue in self.cues:
            if cue.index != expected_index:
                raise ValueError("subtitle cue indexes must be contiguous")
            if cue.start_ms < previous_end_ms:
                raise ValueError("subtitle cues must be sorted and non-overlapping")
            expected_index += 1
            previous_end_ms = cue.end_ms
        return self


class IntroAudioManifest(StrictModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    title: str | None = None
    author: str | None = None
    text: str = Field(min_length=1)
    narrator_speaker_id: str
    voice_id: str
    audio_path: str
    prompt_path: str | None = None
    style_instruction: str | None = None
    output_format: Literal["mp3"] = "mp3"
    generated_at: datetime = Field(default_factory=utc_now)


def schema_for(model: type[StrictModel]) -> dict[str, Any]:
    return model.model_json_schema()


def strict_json_schema_for(model: type[StrictModel]) -> dict[str, Any]:
    schema = model.model_json_schema()
    _force_strict_objects(schema)
    return schema


def _force_strict_objects(schema: dict[str, Any]) -> None:
    if schema.get("type") == "object" or "properties" in schema:
        properties = schema.get("properties", {})
        schema["additionalProperties"] = False
        schema["required"] = list(properties.keys())
    schema.pop("default", None)
    for value in schema.values():
        if isinstance(value, dict):
            _force_strict_objects(value)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    _force_strict_objects(item)


def normalize_path(path: Path) -> str:
    return str(path.expanduser().resolve())
