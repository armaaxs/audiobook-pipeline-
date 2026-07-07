from __future__ import annotations

import re

from .exceptions import ValidationError
from .models import (
    AtomAssignment,
    AtomAssignmentResult,
    AtomKind,
    BookCast,
    ChapterAtoms,
    ChapterText,
    CastCharacter,
    Segment,
    SegmentKind,
    SegmentationResult,
    Speaker,
    TextAtom,
)
from .text import identity_match_keys, slugify, title_alias_conflicts, unambiguous_identity_map


OPENING_QUOTES = {'"', "“", "‘"}
CLOSING_QUOTES = {'"', "”", "’"}
PARAGRAPH_BREAK_RE = re.compile(r"\n{2,}")
SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")
DEFAULT_MAX_ATOM_CHARS = 1400
MAX_ATTRIBUTION_CHARS = 180
ATTRIBUTION_VERBS = (
    "added",
    "answered",
    "asked",
    "called",
    "continued",
    "cried",
    "exclaimed",
    "observed",
    "rejoined",
    "replied",
    "resumed",
    "returned",
    "said",
    "whispered",
)
ATTRIBUTION_VERB_RE = "|".join(ATTRIBUTION_VERBS)
FORWARD_ATTRIBUTION_RE = re.compile(
    rf"^\s*(?:(?:{ATTRIBUTION_VERB_RE})\b|(?:he|she|they|[A-Z][A-Za-z.'-]*)\s+"
    rf"(?:{ATTRIBUTION_VERB_RE})\b)",
    re.IGNORECASE,
)
BACKWARD_ATTRIBUTION_RE = re.compile(
    rf"(?:{ATTRIBUTION_VERB_RE})\s+(?:he|she|they|[A-Z][A-Za-z.'-]*)[,:;—-]?\s*$",
    re.IGNORECASE,
)


def atomize_chapter(chapter: ChapterText, max_atom_chars: int = DEFAULT_MAX_ATOM_CHARS) -> ChapterAtoms:
    spans: list[tuple[int, int, AtomKind]] = []
    start = 0
    for match in PARAGRAPH_BREAK_RE.finditer(chapter.text):
        end = match.end()
        spans.extend(_quote_spans(chapter.text, start, end))
        start = end
    if start < len(chapter.text):
        spans.extend(_quote_spans(chapter.text, start, len(chapter.text)))

    split_spans: list[tuple[int, int, AtomKind]] = []
    for span_start, span_end, kind in spans:
        split_spans.extend(_split_long_span(chapter.text, span_start, span_end, kind, max_atom_chars))
    split_spans = _absorb_whitespace_spans(chapter.text, split_spans)

    atoms = [
        TextAtom(
            atom_id=f"a{index:05d}",
            order=index,
            text=chapter.text[span_start:span_end],
            kind=kind,
        )
        for index, (span_start, span_end, kind) in enumerate(split_spans)
        if span_start < span_end
    ]
    chapter_atoms = ChapterAtoms(chapter_id=chapter.chapter_id, atoms=atoms)
    validate_atoms_reconstruct_chapter(chapter, chapter_atoms)
    return chapter_atoms


def validate_atoms_reconstruct_chapter(chapter: ChapterText, atoms: ChapterAtoms) -> None:
    reconstructed = "".join(atom.text for atom in atoms.atoms)
    if reconstructed != chapter.text:
        raise ValidationError(f"atoms do not reconstruct chapter text exactly: {chapter.chapter_id}")


def validate_assignments_cover_atoms(
    atoms: ChapterAtoms, assignments: AtomAssignmentResult
) -> None:
    atom_ids = [atom.atom_id for atom in atoms.atoms]
    atom_id_set = set(atom_ids)
    assignment_ids = [assignment.atom_id for assignment in assignments.assignments]
    if len(assignment_ids) != len(set(assignment_ids)):
        raise ValidationError("assignment atom_id values must be unique")
    missing = sorted(atom_id_set - set(assignment_ids))
    if missing:
        raise ValidationError(f"assignments missing atom ids: {missing}")
    unknown_ids = sorted(set(assignment_ids) - atom_id_set)
    if unknown_ids:
        raise ValidationError(f"assignments reference unknown atom ids: {unknown_ids}")


def build_segmentation_from_assignments(
    chapter: ChapterText,
    atoms: ChapterAtoms,
    cast: BookCast,
    assignments: AtomAssignmentResult,
) -> SegmentationResult:
    validate_atoms_reconstruct_chapter(chapter, atoms)
    normalized_assignments = normalize_assignments_for_cast(assignments, cast)
    assignment_by_atom_id = _assignment_by_atom_id(atoms, cast, normalized_assignments)
    cast_speakers = speakers_from_cast(cast)
    speaker_id_by_name = {speaker.display_name: speaker.speaker_id for speaker in cast_speakers}
    narrator_id = speaker_id_by_name["Narrator"]

    merged: list[tuple[str, str, AtomKind, bool]] = []
    for atom in atoms.atoms:
        assignment = assignment_by_atom_id[atom.atom_id]
        speaker_id = speaker_id_by_name[assignment.speaker]
        if merged and merged[-1][0] == speaker_id:
            previous_speaker, previous_text, previous_kind, previous_unknown = merged[-1]
            merged[-1] = (
                previous_speaker,
                previous_text + atom.text,
                previous_kind,
                previous_unknown or assignment.unknown,
            )
        else:
            merged.append((speaker_id, atom.text, atom.kind, assignment.unknown))

    segments = [
        Segment(
            segment_id=f"s{index:05d}",
            order=index,
            speaker_id=speaker_id,
            kind=SegmentKind.NARRATION
            if speaker_id == narrator_id or atom_kind == AtomKind.NARRATION
            else SegmentKind.DIALOGUE,
            text=text,
            unknown_speaker=unknown,
        )
        for index, (speaker_id, text, atom_kind, unknown) in enumerate(merged)
    ]
    return SegmentationResult(
        chapter_id=chapter.chapter_id,
        narrator_speaker_id=narrator_id,
        speakers=cast_speakers,
        segments=segments,
    )


def assignment_speakers_outside_cast(
    assignments: AtomAssignmentResult, cast: BookCast
) -> list[str]:
    missing: list[str] = []
    seen: set[str] = set()
    for assignment in assignments.assignments:
        key = assignment.speaker.casefold().strip()
        if _resolve_canonical_name(assignment.speaker, cast) is None and key not in seen:
            missing.append(assignment.speaker)
            seen.add(key)
    return missing


def canonicalize_assignments_for_cast(
    assignments: AtomAssignmentResult, cast: BookCast
) -> AtomAssignmentResult:
    canonicalized: list[AtomAssignment] = []
    for assignment in assignments.assignments:
        canonical_name = _resolve_canonical_name(assignment.speaker, cast)
        if canonical_name:
            canonicalized.append(assignment.model_copy(update={"speaker": canonical_name}))
        else:
            canonicalized.append(assignment)
    return AtomAssignmentResult(assignments=canonicalized)


def assignments_with_unknown_speakers_as_narrator(
    assignments: AtomAssignmentResult,
) -> AtomAssignmentResult:
    return AtomAssignmentResult(
        assignments=[
            assignment.model_copy(update={"speaker": "Narrator"})
            if assignment.unknown and assignment.speaker != "Narrator"
            else assignment
            for assignment in assignments.assignments
        ]
    )


def normalize_assignments_for_cast(
    assignments: AtomAssignmentResult, cast: BookCast
) -> AtomAssignmentResult:
    return assignments_with_unknown_speakers_as_narrator(
        canonicalize_assignments_for_cast(assignments, cast)
    )


def repair_dialogue_assignments_from_attribution(
    atoms: ChapterAtoms,
    assignments: AtomAssignmentResult,
    cast: BookCast,
) -> AtomAssignmentResult:
    assignments = normalize_assignments_for_cast(assignments, cast)
    by_atom_id = {assignment.atom_id: assignment for assignment in assignments.assignments}
    repaired = list(assignments.assignments)
    assignment_index = {
        assignment.atom_id: index for index, assignment in enumerate(assignments.assignments)
    }

    for atom_index, atom in enumerate(atoms.atoms):
        if atom.kind != AtomKind.NARRATION:
            continue
        assignment = by_atom_id.get(atom.atom_id)
        if (
            assignment is None
            or assignment.speaker == "Narrator"
            or assignment.unknown
            or not _looks_like_dialogue_attribution(atom.text)
        ):
            continue

        repaired[assignment_index[atom.atom_id]] = assignment.model_copy(
            update={"speaker": "Narrator"}
        )
        for quote_atom in _adjacent_quote_atoms_for_attribution(atom_index, atoms):
            quote_assignment = by_atom_id.get(quote_atom.atom_id)
            if quote_assignment is None or quote_assignment.unknown:
                continue
            if quote_assignment.speaker == "Narrator":
                repaired[assignment_index[quote_atom.atom_id]] = quote_assignment.model_copy(
                    update={"speaker": assignment.speaker}
                )

    return AtomAssignmentResult(assignments=repaired)


def assignments_with_unapproved_speakers_as_unknown(
    assignments: AtomAssignmentResult, cast: BookCast
) -> AtomAssignmentResult:
    repaired: list[AtomAssignment] = []
    for assignment in assignments_with_unknown_speakers_as_narrator(assignments).assignments:
        canonical_name = _resolve_canonical_name(assignment.speaker, cast)
        if canonical_name:
            repaired.append(
                assignment.model_copy(
                    update={"speaker": canonical_name, "unknown": assignment.unknown}
                )
            )
        else:
            repaired.append(
                assignment.model_copy(update={"speaker": "Narrator", "unknown": True})
            )
    return AtomAssignmentResult(assignments=repaired)


def speakers_from_cast(cast: BookCast) -> list[Speaker]:
    used_ids: set[str] = set()
    speakers: list[Speaker] = []
    for character in cast.characters:
        speaker_id = _unique_id(slugify(character.name, "speaker"), used_ids)
        used_ids.add(speaker_id)
        speakers.append(
            Speaker(
                speaker_id=speaker_id,
                display_name=character.name,
                aliases=character.aliases,
                is_narrator=character.name == "Narrator",
                voice_description=character.description,
            )
        )
    return speakers


def _quote_spans(text: str, start: int, end: int) -> list[tuple[int, int, AtomKind]]:
    spans: list[tuple[int, int, AtomKind]] = []
    current = start
    in_quote = False
    quote_char = ""
    index = start
    while index < end:
        char = text[index]
        if _is_opening_quote(char, in_quote):
            if current < index:
                spans.append((current, index, AtomKind.NARRATION))
            current = index
            in_quote = True
            quote_char = char
        elif in_quote and _is_closing_quote(char, quote_char):
            spans.append((current, index + 1, AtomKind.QUOTED_DIALOGUE))
            current = index + 1
            in_quote = False
            quote_char = ""
        index += 1
    if current < end:
        spans.append((current, end, AtomKind.QUOTED_DIALOGUE if in_quote else AtomKind.NARRATION))
    return spans


def _is_opening_quote(char: str, in_quote: bool) -> bool:
    return not in_quote and char in OPENING_QUOTES


def _is_closing_quote(char: str, quote_char: str) -> bool:
    if quote_char == '"':
        return char == '"'
    if quote_char == "“":
        return char == "”"
    if quote_char == "‘":
        return char == "’"
    return char in CLOSING_QUOTES


def _split_long_span(
    text: str, start: int, end: int, kind: AtomKind, max_chars: int
) -> list[tuple[int, int, AtomKind]]:
    if end - start <= max_chars:
        return [(start, end, kind)]
    spans: list[tuple[int, int, AtomKind]] = []
    current = start
    for match in SENTENCE_END_RE.finditer(text, start, end):
        split_at = match.end()
        if split_at - current >= max_chars // 2:
            spans.append((current, split_at, kind))
            current = split_at
    if current < end:
        spans.append((current, end, kind))
    return spans


def _absorb_whitespace_spans(
    text: str, spans: list[tuple[int, int, AtomKind]]
) -> list[tuple[int, int, AtomKind]]:
    result: list[tuple[int, int, AtomKind]] = []
    pending_start: int | None = None
    for start, end, kind in spans:
        if not text[start:end].strip():
            if result:
                previous_start, _previous_end, previous_kind = result[-1]
                result[-1] = (previous_start, end, previous_kind)
            elif pending_start is None:
                pending_start = start
            continue
        if pending_start is not None:
            start = pending_start
            pending_start = None
        result.append((start, end, kind))
    if pending_start is not None and result:
        previous_start, _previous_end, previous_kind = result[-1]
        result[-1] = (previous_start, len(text), previous_kind)
    return result


def _assignment_by_atom_id(
    atoms: ChapterAtoms, cast: BookCast, assignments: AtomAssignmentResult
) -> dict[str, AtomAssignment]:
    validate_assignments_cover_atoms(atoms, assignments)

    cast_names = {character.name for character in cast.characters}
    by_id: dict[str, AtomAssignment] = {}
    for assignment in assignments.assignments:
        if assignment.speaker not in cast_names:
            raise ValidationError(f"assignment references speaker outside cast: {assignment.speaker}")
        if assignment.unknown and assignment.speaker != "Narrator":
            raise ValidationError("unknown assignments must use Narrator as the speaker")
        by_id[assignment.atom_id] = assignment
    return by_id


def _canonical_name_by_alias(cast: BookCast) -> dict[str, str]:
    values = [
        (alias, character.name)
        for character in cast.characters
        for alias in [character.name, *character.aliases]
    ]
    return unambiguous_identity_map(values)


def _resolve_canonical_name(value: str, cast: BookCast) -> str | None:
    canonical_names = _canonical_name_by_alias(cast)
    for key in identity_match_keys(value):
        canonical_name = canonical_names.get(key)
        if canonical_name and not title_alias_conflicts(canonical_name, value):
            return canonical_name
    return None


def _adjacent_quote_atoms_for_attribution(
    atom_index: int, atoms: ChapterAtoms
) -> list[TextAtom]:
    quote_atoms: list[TextAtom] = []
    previous_atom = atoms.atoms[atom_index - 1] if atom_index > 0 else None
    if previous_atom and previous_atom.kind == AtomKind.QUOTED_DIALOGUE:
        quote_atoms.append(previous_atom)

    next_atom = atoms.atoms[atom_index + 1] if atom_index + 1 < len(atoms.atoms) else None
    if (
        next_atom
        and next_atom.kind == AtomKind.QUOTED_DIALOGUE
        and atoms.atoms[atom_index].text.rstrip().endswith((";", ",", "—", "-"))
    ):
        quote_atoms.append(next_atom)
    return quote_atoms


def _looks_like_dialogue_attribution(text: str) -> bool:
    stripped = text.strip()
    return (
        len(stripped) <= MAX_ATTRIBUTION_CHARS
        and (
            _looks_like_forward_attribution(stripped)
            or _looks_like_backward_attribution(stripped)
        )
    )


def _looks_like_forward_attribution(text: str) -> bool:
    return bool(FORWARD_ATTRIBUTION_RE.search(text.strip()))


def _looks_like_backward_attribution(text: str) -> bool:
    return bool(BACKWARD_ATTRIBUTION_RE.search(text.strip()[-120:]))


def _unique_id(base: str, used_ids: set[str]) -> str:
    candidate = base
    suffix = 2
    while candidate in used_ids:
        candidate = f"{base}-{suffix}"
        suffix += 1
    return candidate
