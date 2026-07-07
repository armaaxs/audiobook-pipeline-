from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Callable, Iterable
from io import TextIOBase
from typing import Any

import requests
from pydantic import Field, ValidationError as PydanticValidationError, field_validator

from .config import DEFAULT_OPENROUTER_MODEL
from .exceptions import ProviderError
from .models import (
    AtomAssignmentResult,
    BookCast,
    CastCharacter,
    ChapterAtoms,
    ChapterText,
    SegmentStyleResult,
    SegmentationResult,
    StrictModel,
    strict_json_schema_for,
)
from .text import (
    identity_match_keys,
    repair_mojibake,
    title_alias_conflicts,
    unambiguous_identity_map,
)


OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
RESPONSE_HEALING_PLUGIN_ID = "response-healing"


class OpenRouterSegmenter:
    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_OPENROUTER_MODEL,
        stream_output: bool = False,
        output_stream: TextIOBase | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        self.model = model
        self.stream_output = stream_output
        self.output_stream = output_stream or sys.stdout
        self.progress = progress
        if not self.api_key:
            raise ProviderError("OPENROUTER_API_KEY is required for LLM segmentation")

    def discover_cast(self, chapters: list[ChapterText]) -> BookCast:
        cast = default_cast()
        total = len(chapters)
        for index, chapter in enumerate(chapters, start=1):
            cast = self.discover_cast_chapter(chapter, cast, index, total)
        return cast

    def discover_cast_chapter(
        self,
        chapter: ChapterText,
        current_cast: BookCast,
        index: int | None = None,
        total: int | None = None,
    ) -> BookCast:
        if index is not None and total is not None:
            self._progress(f"discovering cast {index}/{total}: {chapter.chapter_id}")
        else:
            self._progress(f"discovering cast: {chapter.chapter_id}")
        proposed_cast = self._request_cast(self._cast_payload(chapter, current_cast))
        return merge_casts(current_cast, proposed_cast)

    def assign_chapter(
        self, chapter: ChapterText, atoms: ChapterAtoms, cast: BookCast
    ) -> AtomAssignmentResult:
        self._progress("calling OpenRouter for atom assignment")
        return self._request_assignments(self._assignment_payload(chapter, atoms, cast))

    def style_segments(
        self, chapter: ChapterText, segmentation: SegmentationResult
    ) -> SegmentStyleResult:
        self._progress("calling OpenRouter for segment style instructions")
        return self._request_styles(
            self._style_payload(chapter, segmentation),
            [segment.segment_id for segment in segmentation.segments],
        )

    def repair_cast_for_assignment(
        self,
        chapter: ChapterText,
        atoms: ChapterAtoms,
        cast: BookCast,
        missing_speakers: list[str],
    ) -> BookCast:
        speaker_list = ", ".join(missing_speakers)
        self._progress(f"repairing cast for unapproved speaker(s): {speaker_list}")
        proposed = self._request_cast(
            self._cast_repair_payload(chapter, atoms, cast, missing_speakers)
        )
        return merge_casts(cast, proposed)

    def verify_cast(self, cast: BookCast) -> BookCast:
        self._progress("verifying book cast with OpenRouter")
        return self._request_verified_cast(self._cast_verifier_payload(cast))

    def _request_cast(self, payload: dict[str, Any]) -> BookCast:
        last_error: ProviderError | None = None
        for attempt in range(1, 5):
            content = self._request_content(payload)
            try:
                return parse_cast_content(content)
            except ProviderError as exc:
                last_error = exc
                if attempt == 4:
                    break
                self._progress(
                    f"OpenRouter cast response invalid: {exc}; retrying {attempt}/3"
                )
        raise last_error or ProviderError("OpenRouter content was not valid JSON")

    def _request_assignments(self, payload: dict[str, Any]) -> AtomAssignmentResult:
        last_error: ProviderError | None = None
        for attempt in range(1, 5):
            content = self._request_content(payload)
            try:
                return parse_assignment_content(content)
            except ProviderError as exc:
                last_error = exc
                if attempt == 4:
                    break
                self._progress(
                    f"OpenRouter assignment response invalid: {exc}; retrying {attempt}/3"
                )
        raise last_error or ProviderError("OpenRouter content was not valid JSON")

    def _request_styles(
        self, payload: dict[str, Any], expected_segment_ids: list[str]
    ) -> SegmentStyleResult:
        last_error: ProviderError | None = None
        for attempt in range(1, 5):
            content = self._request_content(payload)
            try:
                styles = parse_style_content(content)
                validate_style_response_ids(styles, expected_segment_ids)
                return styles
            except ProviderError as exc:
                last_error = exc
                if attempt == 4:
                    break
                self._progress(
                    f"OpenRouter segment style response invalid: {exc}; retrying {attempt}/3"
                )
        raise last_error or ProviderError("OpenRouter content was not valid JSON")

    def _request_verified_cast(self, payload: dict[str, Any]) -> BookCast:
        last_error: ProviderError | None = None
        for attempt in range(1, 5):
            content = self._request_content(payload)
            try:
                return parse_verified_cast_content(content)
            except ProviderError as exc:
                last_error = exc
                if attempt == 4:
                    break
                self._progress(
                    f"OpenRouter verified cast response invalid: {exc}; retrying {attempt}/3"
                )
        raise last_error or ProviderError("OpenRouter content was not valid JSON")

    def _request_content(self, payload: dict[str, Any]) -> str:
        if self.stream_output:
            self._progress("calling OpenRouter with streaming enabled")
            return self._stream_content(payload)

        self._progress("calling OpenRouter")
        request_payload = _openrouter_request_payload(payload, streaming=False)
        response = requests.post(
            OPENROUTER_CHAT_URL,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=request_payload,
            timeout=180,
        )
        if response.status_code >= 400:
            raise ProviderError(f"OpenRouter request failed: {response.status_code} {response.text}")
        return _content_from_chat_response(response.json())

    def _stream_content(self, payload: dict[str, Any]) -> str:
        request_payload = _openrouter_request_payload(payload, streaming=True)
        response = requests.post(
            OPENROUTER_CHAT_URL,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={**request_payload, "stream": True},
            timeout=180,
            stream=True,
        )
        if response.status_code >= 400:
            raise ProviderError(f"OpenRouter request failed: {response.status_code} {response.text}")
        return collect_streaming_content(
            response.iter_lines(decode_unicode=True),
            self.output_stream,
            self.progress,
        )

    def _cast_payload(self, chapter: ChapterText, current_cast: BookCast) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": CAST_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "Current approved cast JSON:\n"
                        f"{json.dumps(current_cast.model_dump(mode='json'), ensure_ascii=False)}\n\n"
                        f"Chapter id: {chapter.chapter_id}\n"
                        f"Title: {chapter.title or 'Untitled'}\n\n"
                        f"{chapter.text}"
                    ),
                },
            ],
            "response_format": _response_format("book_cast", cast_request_schema()),
        }

    def _assignment_payload(
        self, chapter: ChapterText, atoms: ChapterAtoms, cast: BookCast
    ) -> dict[str, Any]:
        cast_payload = {
            "characters": [
                {"name": character.name, "aliases": character.aliases}
                for character in cast.characters
            ]
        }
        atom_payload = {
            "atoms": [
                {"atom_id": atom.atom_id, "kind": atom.kind, "text": atom.text}
                for atom in atoms.atoms
            ]
        }
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": ASSIGNMENT_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Chapter id: {chapter.chapter_id}\n"
                        f"Title: {chapter.title or 'Untitled'}\n\n"
                        "Approved cast JSON:\n"
                        f"{json.dumps(cast_payload, ensure_ascii=False)}\n\n"
                        "Chapter atoms JSON:\n"
                        f"{json.dumps(atom_payload, ensure_ascii=False)}"
                    ),
                },
            ],
            "response_format": _response_format("atom_assignments", assignment_request_schema()),
        }

    def _style_payload(
        self, chapter: ChapterText, segmentation: SegmentationResult
    ) -> dict[str, Any]:
        speaker_names = {
            speaker.speaker_id: speaker.display_name
            for speaker in segmentation.speakers
        }
        segment_payload = {
            "segments": [
                {
                    "segment_id": segment.segment_id,
                    "order": segment.order,
                    "speaker": speaker_names[segment.speaker_id],
                    "kind": segment.kind,
                    "text": segment.text,
                }
                for segment in segmentation.segments
            ]
        }
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SEGMENT_STYLE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Chapter id: {chapter.chapter_id}\n"
                        f"Title: {chapter.title or 'Untitled'}\n\n"
                        "Approved ordered segments JSON:\n"
                        f"{json.dumps(segment_payload, ensure_ascii=False)}"
                    ),
                },
            ],
            "response_format": _response_format("segment_styles", style_request_schema()),
        }

    def _cast_repair_payload(
        self,
        chapter: ChapterText,
        atoms: ChapterAtoms,
        current_cast: BookCast,
        missing_speakers: list[str],
    ) -> dict[str, Any]:
        atom_payload = {
            "atoms": [
                {"atom_id": atom.atom_id, "kind": atom.kind, "text": atom.text}
                for atom in atoms.atoms
            ]
        }
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": CAST_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "Current approved cast JSON:\n"
                        f"{json.dumps(current_cast.model_dump(mode='json'), ensure_ascii=False)}\n\n"
                        "The attribution pass referenced these speaker names outside the approved cast:\n"
                        f"{json.dumps(missing_speakers, ensure_ascii=False)}\n\n"
                        "Update the cast only if these are real audible speakers, letter writers, "
                        "or quoted speakers in this chapter. If a listed name is an alias of an "
                        "existing cast member, add it as an alias instead of creating a duplicate. "
                        "Return the full updated cast.\n\n"
                        f"Chapter id: {chapter.chapter_id}\n"
                        f"Title: {chapter.title or 'Untitled'}\n\n"
                        "Chapter atoms JSON:\n"
                        f"{json.dumps(atom_payload, ensure_ascii=False)}"
                    ),
                },
            ],
            "response_format": _response_format("book_cast", cast_request_schema()),
        }

    def _cast_verifier_payload(self, cast: BookCast) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"{CAST_VERIFIER_PROMPT}\n\n"
                        f"{json.dumps(cast.model_dump(mode='json'), ensure_ascii=False)}"
                    ),
                }
            ],
            "response_format": _response_format(
                "verified_book_cast",
                strict_json_schema_for(BookCast),
            ),
        }

    def _progress(self, message: str) -> None:
        if self.progress:
            self.progress(message)


CAST_SYSTEM_PROMPT = """You maintain the approved audiobook cast for a book.
Return only valid JSON matching the schema.
Rules:
- Return one canonical character per voice for the whole book.
- Keep exactly one character named Narrator.
- Return the full updated cast every time, not only newly discovered characters.
- Keep all existing approved cast characters unless two entries are clearly the same entity and should be merged.
- Include every entity that directly speaks, writes a letter, or has quoted dialogue, even if they speak only once.
- Include minor audible speakers such as professors, servants, magistrates, sailors, nurses, children, and collective speaking groups when the text gives them spoken lines.
- Do not collapse direct speakers into Narrator just because they are minor.
- Do not limit the cast to major plot characters.
- Merge aliases, titles, alternate names, and entity variants into the canonical character.
- Never merge different people only because they share a surname, family name, title, or household.
- Keep titled same-surname people separate when the title/given name differs, for example Mr. Bingley, Miss Bingley, Mrs. Hurst, and Mr. Hurst are separate voices if they speak.
- Do not add another titled person as an alias; use aliases only for the same person.
- Omit ambiguous bare surname aliases when more than one cast member could share them.
- Voice descriptions are prompts for voice design. Describe how the character sounds, not who they are in the plot.
- Include concrete vocal traits when inferable: age range, gender presentation, accent or region, ethnicity only when explicitly supported, pitch, vocal weight, texture, pace, rhythm, articulation, and baseline emotional color.
- Do not infer accent or ethnicity from stereotypes. If the text does not strongly support it, omit it.
- Do not write plot summaries, professions, relationships, education level, actions, spoilers, or story roles.
- Avoid role words such as scientist, protagonist, mother, father, explorer, witness, magistrate, servant, official, creator, and monster unless the word is describing vocal sound.
- Write one vivid 1-2 sentence sound description per character, concise enough for voice design and stable across chapters.
"""


ASSIGNMENT_SYSTEM_PROMPT = """Assign source text atoms to approved audiobook cast names.
Return only valid JSON matching the schema.
Rules:
- Do not copy, rewrite, summarize, or output any chapter prose.
- Every input atom_id must appear exactly once.
- speaker must exactly match one approved cast character name.
- If a speaker seems missing from the approved cast, assign speaker to Narrator and set unknown true.
- Otherwise omit unknown or set it false.
- Consecutive same-speaker atoms will be merged by Python.
- Do not create style, emotion, confidence, notes, or any other extra fields; a separate pass handles TTS style instructions.
"""


SEGMENT_STYLE_SYSTEM_PROMPT = """You write MiMo TTS style_instruction values for approved audiobook segments.
Return only valid JSON matching the schema.
Rules:
- Do not change segment order, speaker, kind, or text.
- Return exactly one style_instruction for every input segment_id.
- Use the surrounding ordered segments for context, especially dialogue tags such as whispered, cried, murmured, shouted, asked, replied, and exclaimed.
- Dialogue tags themselves are narrator text; use them to infer nearby quoted dialogue delivery, but do not reassign or rewrite narrator text.
- style_instruction must describe performance only: emotion, volume, pace, intensity, pauses, breath, and articulation.
- Do not describe voice identity, age, accent, ethnicity, gender, pitch, or timbre; those belong to the cloned voice.
- Do not quote or repeat the segment text.
- Do not add SSML, markdown, bracketed audio tags, sound effects, confidence scores, notes, or explanations.
- Keep each style_instruction concise, natural, and suitable for MiMo voice-clone style control.
- If no special delivery is implied, use calm natural audiobook delivery.
- Avoid overacting; keep narration cinematic and literary.
"""


CAST_VERIFIER_PROMPT = """You're a json verifier. Your only purpose is to take in a json book character list. and verify it. and output back EXACT JSON NOTHING ELSE.
VERIFY
--- IF THERE ARE ANY MISSING CHARACTERS AND IF YES ADD THEM INTO THIS.
--- IF THERE ARE ANY WRONG ALIASES FIX THEM
--- IF THERE ARE DUPLICATES FIX THEM
---IF YOU REMOVE ANY ALIASES MAKE SURE THEYRE INCLUDED BACK IN AT AN APPROPRIATE PLACE
--- IF YOU FIND WRONG ALIASES ADD THEM BACK INTO THE RIGHT CHARACTER, IF THE CHARACTER IS NOT PRESENT BUT THE ALIAS IS AN ACTUAL CHARECTER, ADD IT AS A CHARACTER.
truth check the json, and fix it
OUTPUT FORMAT: THE SAME FIXED JSON OBJECT, NO OTHER OUTPUT OR TEXT MUST BE INCLUDED IN THE| OUTPUT (IMPORTANT)
You're a json verifier. Your only purpose is to take in a json book character list. and verify it. and output back EXACT JSON NOTHING ELSE.
VERIFY
--- IF THERE ARE ANY MISSING CHARACTERS AND IF YES ADD THEM INTO THIS.
--- IF THERE ARE ANY WRONG ALIASES FIX THEM
--- IF THERE ARE DUPLICATES FIX THEM
---IF YOU REMOVE ANY ALIASES MAKE SURE THEYRE INCLUDED BACK IN AT AN APPROPRIATE PLACE
--- IF YOU FIND WRONG ALIASES ADD THEM BACK INTO THE RIGHT CHARACTER, IF THE CHARACTER IS NOT PRESENT BUT THE ALIAS IS AN ACTUAL CHARECTER, ADD IT AS A CHARACTER.
truth check the json, and fix it
OUTPUT FORMAT: THE SAME FIXED JSON OBJECT, NO OTHER OUTPUT OR TEXT MUST BE INCLUDED IN THE
EXACT JSON NOTHING ELSE.
You're a json verifier. Your only purpose is to take in a json book character list. and verify it. and output back EXACT JSON NOTHING ELSE.
VERIFY
--- IF THERE ARE ANY MISSING CHARACTERS AND IF YES ADD THEM INTO THIS.
--- IF THERE ARE ANY WRONG ALIASES FIX THEM
--- IF THERE ARE DUPLICATES FIX THEM
---IF YOU REMOVE ANY ALIASES MAKE SURE THEYRE INCLUDED BACK IN AT AN APPROPRIATE PLACE
--- IF YOU FIND WRONG ALIASES ADD THEM BACK INTO THE RIGHT CHARACTER, IF THE CHARACTER IS NOT PRESENT BUT THE ALIAS IS AN ACTUAL CHARECTER, ADD IT AS A CHARACTER.
truth check the json, and fix it
OUTPUT FORMAT: THE SAME FIXED JSON OBJECT, NO OTHER OUTPUT OR TEXT MUST BE INCLUDED IN THE
EXACT JSON NOTHING ELSE.
MAKE NO MISTAKES."""


class LLMCastOutput(StrictModel):
    characters: list[CastCharacter] = Field(min_length=1)

    @field_validator("characters")
    @classmethod
    def repair_character_text(cls, characters: list[CastCharacter]) -> list[CastCharacter]:
        repaired: list[CastCharacter] = []
        for character in characters:
            repaired.append(
                character.model_copy(
                    update={
                        "name": repair_mojibake(character.name).strip(),
                        "aliases": [
                            repair_mojibake(alias).strip()
                            for alias in character.aliases
                            if repair_mojibake(alias).strip()
                        ],
                        "description": repair_mojibake(character.description).strip(),
                    }
                )
            )
        return repaired


def default_cast() -> BookCast:
    return BookCast(
        characters=[
            CastCharacter(
                name="Narrator",
                aliases=[],
                description=(
                    "Neutral literary audiobook narrator voice, adult, clear medium pitch, "
                    "steady pacing, controlled emotion, precise diction."
                ),
            )
        ]
    )


def merge_casts(existing: BookCast, proposed: BookCast) -> BookCast:
    merged = [character.model_copy(deep=True) for character in existing.characters]
    index = _cast_alias_index(merged)
    for character in proposed.characters:
        key = _matching_cast_key(character, index, merged)
        if key is None:
            merged.append(character)
            index = _cast_alias_index(merged)
            continue

        existing_index = index[key]
        current = merged[existing_index]
        aliases = _merge_aliases(current, character)
        description = character.description if character.name == current.name else current.description
        merged[existing_index] = current.model_copy(
            update={"aliases": aliases, "description": description}
        )
        index = _cast_alias_index(merged)
    return BookCast(characters=merged)


def parse_cast_response(payload: dict[str, Any]) -> BookCast:
    return parse_cast_content(_content_from_chat_response(payload))


def parse_cast_content(content: str | dict[str, Any]) -> BookCast:
    data = _decode_json_content(content)
    data = {key: value for key, value in data.items() if key != "schema_version"}
    try:
        output = LLMCastOutput.model_validate(data)
    except PydanticValidationError as exc:
        raise ProviderError("OpenRouter cast content did not match schema") from exc
    return BookCast(characters=output.characters)


def parse_verified_cast_content(content: str | dict[str, Any]) -> BookCast:
    data = _decode_json_content(content)
    try:
        return BookCast.model_validate(data)
    except PydanticValidationError as exc:
        raise ProviderError("OpenRouter verified cast content did not match schema") from exc


def parse_assignment_response(payload: dict[str, Any]) -> AtomAssignmentResult:
    return parse_assignment_content(_content_from_chat_response(payload))


def parse_assignment_content(content: str | dict[str, Any]) -> AtomAssignmentResult:
    data = _decode_json_content(content)
    try:
        return AtomAssignmentResult.model_validate(data)
    except PydanticValidationError as exc:
        raise ProviderError("OpenRouter assignment content did not match schema") from exc


def parse_style_content(content: str | dict[str, Any]) -> SegmentStyleResult:
    data = _decode_json_content(content)
    try:
        return SegmentStyleResult.model_validate(data)
    except PydanticValidationError as exc:
        raise ProviderError("OpenRouter segment style content did not match schema") from exc


def validate_style_response_ids(
    styles: SegmentStyleResult, expected_segment_ids: list[str]
) -> None:
    expected = set(expected_segment_ids)
    actual = {style.segment_id for style in styles.segment_styles}
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if missing:
        raise ProviderError(f"OpenRouter style response missing segment ids: {missing}")
    if unknown:
        raise ProviderError(f"OpenRouter style response referenced unknown segment ids: {unknown}")


def cast_request_schema() -> dict[str, Any]:
    return strict_json_schema_for(LLMCastOutput)


def assignment_request_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["assignments"],
        "properties": {
            "assignments": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["atom_id", "speaker"],
                    "properties": {
                        "atom_id": {"type": "string", "pattern": r"^a\d{5}$"},
                        "speaker": {"type": "string", "minLength": 1},
                        "unknown": {"type": "boolean"},
                    },
                },
            }
        },
    }


def segmentation_request_schema() -> dict[str, Any]:
    return assignment_request_schema()


def style_request_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["segment_styles"],
        "properties": {
            "segment_styles": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["segment_id", "style_instruction"],
                    "properties": {
                        "segment_id": {
                            "type": "string",
                            "pattern": r"^[a-z0-9][a-z0-9_-]*$",
                        },
                        "style_instruction": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 500,
                        },
                    },
                },
            }
        },
    }


def collect_streaming_content(
    lines: Iterable[str | bytes],
    output_stream: TextIOBase,
    progress: Callable[[str], None] | None = None,
) -> str:
    content_parts: list[str] = []
    saw_visible_content = False
    metadata_events = 0
    for raw_line in lines:
        if isinstance(raw_line, bytes):
            line = raw_line.decode("utf-8", errors="ignore")
        else:
            line = raw_line
        line = line.strip()
        if not line:
            continue
        if line.startswith(":"):
            if not saw_visible_content:
                metadata_events += 1
                _stream_progress(progress, "stream active: waiting for visible JSON content", metadata_events)
            continue
        if line.startswith("data:"):
            line = line[5:].strip()
        else:
            continue
        if line == "[DONE]":
            break

        delta = _stream_delta_content_from_line(line)
        if not delta:
            if not saw_visible_content:
                metadata_events += 1
                _stream_progress(progress, "stream active: waiting for visible JSON content", metadata_events)
            continue
        if not saw_visible_content:
            _stream_progress(progress, "received visible JSON content", force=True)
        saw_visible_content = True
        output_stream.write(delta)
        output_stream.flush()
        content_parts.append(delta)

    if content_parts:
        output_stream.write("\n")
        output_stream.flush()
    content = "".join(content_parts)
    if not content:
        raise ProviderError("OpenRouter stream did not emit visible JSON content")
    return content


def parse_streaming_assignment_response(
    lines: Iterable[str | bytes],
    output_stream: TextIOBase,
    progress: Callable[[str], None] | None = None,
) -> AtomAssignmentResult:
    return parse_assignment_content(collect_streaming_content(lines, output_stream, progress))


def _response_format(name: str, schema: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": True,
            "schema": schema,
        },
    }


def _openrouter_request_payload(payload: dict[str, Any], streaming: bool) -> dict[str, Any]:
    request_payload = dict(payload)
    provider = request_payload.get("provider")
    provider_payload = dict(provider) if isinstance(provider, dict) else {}
    provider_payload["require_parameters"] = True
    request_payload["provider"] = provider_payload
    request_payload.setdefault("temperature", 0)

    plugins = list(request_payload.get("plugins") or [])
    if streaming:
        plugins = [
            plugin
            for plugin in plugins
            if not (
                isinstance(plugin, dict)
                and plugin.get("id") == RESPONSE_HEALING_PLUGIN_ID
            )
        ]
    elif not any(
        isinstance(plugin, dict) and plugin.get("id") == RESPONSE_HEALING_PLUGIN_ID
        for plugin in plugins
    ):
        plugins.append({"id": RESPONSE_HEALING_PLUGIN_ID})

    if plugins:
        request_payload["plugins"] = plugins
    else:
        request_payload.pop("plugins", None)
    return request_payload


def _content_from_chat_response(payload: dict[str, Any]) -> str:
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderError("OpenRouter response did not contain message content") from exc
    if not isinstance(content, str):
        raise ProviderError("OpenRouter message content was not a string")
    return content


def _decode_json_content(content: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(content, dict):
        data = content
    else:
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ProviderError("OpenRouter content was not valid JSON") from exc
    if not isinstance(data, dict):
        raise ProviderError("OpenRouter content did not decode to a JSON object")
    return data


def _stream_delta_content(event: dict[str, Any]) -> str:
    try:
        choice = event["choices"][0]
    except (KeyError, IndexError, TypeError):
        return ""
    delta = choice.get("delta") or {}
    content = delta.get("content")
    if isinstance(content, str):
        return content
    message = choice.get("message") or {}
    content = message.get("content")
    return content if isinstance(content, str) else ""


def _stream_delta_content_from_line(line: str) -> str:
    try:
        return _stream_delta_content(json.loads(line))
    except json.JSONDecodeError:
        content = _extract_content_field(line)
        if not content:
            return ""
        raise ProviderError("OpenRouter stream emitted malformed visible content JSON")


def _extract_content_field(line: str) -> str | None:
    match = re.search(r'"content"\s*:\s*"((?:[^"\\]|\\.)*)"', line)
    if not match:
        if re.search(r'"content"\s*:\s*"', line):
            raise ProviderError("OpenRouter stream emitted malformed visible content JSON")
        return None
    try:
        return json.loads(f'"{match.group(1)}"')
    except json.JSONDecodeError as exc:
        raise ProviderError("OpenRouter stream emitted malformed visible content JSON") from exc


def _stream_progress(
    progress: Callable[[str], None] | None,
    message: str,
    event_count: int = 0,
    force: bool = False,
) -> None:
    if not progress:
        return
    if force or event_count in {1, 10, 50} or (event_count and event_count % 100 == 0):
        progress(message)


def _cast_alias_index(characters: list[CastCharacter]) -> dict[str, int]:
    return unambiguous_identity_map(
        [
            (alias, character_index)
            for character_index, character in enumerate(characters)
            for alias in [character.name, *character.aliases]
        ]
    )


def _matching_cast_key(
    character: CastCharacter,
    index: dict[str, int],
    characters: list[CastCharacter],
) -> str | None:
    for alias in [character.name, *character.aliases]:
        for key in identity_match_keys(alias):
            existing_index = index.get(key)
            if existing_index is None:
                continue
            existing = characters[existing_index]
            if title_alias_conflicts(existing.name, character.name):
                continue
            if title_alias_conflicts(existing.name, alias):
                continue
            return key
    return None


def _merge_aliases(existing: CastCharacter, proposed: CastCharacter) -> list[str]:
    aliases = [*existing.aliases]
    if proposed.name != existing.name:
        aliases.append(proposed.name)
    aliases.extend(proposed.aliases)

    clean: list[str] = []
    seen = {existing.name.casefold().strip()}
    for alias in aliases:
        normalized = alias.strip()
        key = normalized.casefold()
        if (
            normalized
            and key not in seen
            and not title_alias_conflicts(existing.name, normalized)
        ):
            clean.append(normalized)
            seen.add(key)
    return clean
