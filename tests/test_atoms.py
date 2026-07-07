import pytest

from audiobook_pipeline.atoms import (
    assignment_speakers_outside_cast,
    assignments_with_unapproved_speakers_as_unknown,
    atomize_chapter,
    build_segmentation_from_assignments,
    canonicalize_assignments_for_cast,
    repair_dialogue_assignments_from_attribution,
)
from audiobook_pipeline.exceptions import ValidationError
from audiobook_pipeline.models import (
    AtomAssignment,
    AtomAssignmentResult,
    AtomKind,
    BookCast,
    CastCharacter,
    ChapterAtoms,
    ChapterText,
    TextAtom,
)


def chapter(text: str = 'He said, “Hello.”\n\nThen he left.') -> ChapterText:
    return ChapterText(
        chapter_id="chapter-1",
        order=0,
        title="Chapter 1",
        text=text,
        source_href="chapter-1.xhtml",
        source_word_count=5,
    )


def cast() -> BookCast:
    return BookCast(
        characters=[
            CastCharacter(
                name="Narrator",
                aliases=[],
                description="Neutral adult audiobook narration voice.",
            ),
            CastCharacter(
                name="Victor Frankenstein",
                aliases=["Victor"],
                description="Young adult Swiss-French male voice, tense and refined.",
            ),
        ]
    )


def test_atomizer_reconstructs_chapter_exactly() -> None:
    source = 'He said, “Hello.”\n\nThen he left.'
    atoms = atomize_chapter(chapter(source))

    assert "".join(atom.text for atom in atoms.atoms) == source
    assert atoms.atoms[0].kind == AtomKind.NARRATION
    assert any(atom.kind == AtomKind.QUOTED_DIALOGUE and atom.text.startswith("“Hello.”") for atom in atoms.atoms)
    assert atoms.atoms[-1].kind == AtomKind.NARRATION


def test_atomizer_keeps_dialogue_attribution_as_narration() -> None:
    source = "“Hello,” said Victor; “come in.” Then he left."
    atoms = atomize_chapter(chapter(source))

    assert "".join(atom.text for atom in atoms.atoms) == source
    assert atoms.atoms[0].kind == AtomKind.QUOTED_DIALOGUE
    assert atoms.atoms[0].text == "“Hello,”"
    assert atoms.atoms[1].kind == AtomKind.NARRATION
    assert atoms.atoms[1].text == " said Victor; "
    assert atoms.atoms[2].kind == AtomKind.QUOTED_DIALOGUE
    assert atoms.atoms[2].text == "“come in.”"


def test_build_segmentation_merges_consecutive_same_speaker_atoms() -> None:
    ch = chapter("First sentence. Second sentence.")
    atoms = atomize_chapter(ch, max_atom_chars=10)
    assignments = AtomAssignmentResult(
        assignments=[
            AtomAssignment(atom_id=atom.atom_id, speaker="Narrator")
            for atom in atoms.atoms
        ]
    )

    result = build_segmentation_from_assignments(ch, atoms, cast(), assignments)

    assert len(result.segments) == 1
    assert result.segments[0].speaker_id == "narrator"
    assert result.segments[0].text == ch.text


def test_build_segmentation_preserves_unknown_narrator_fallback() -> None:
    ch = chapter("A voice cried out.")
    atoms = atomize_chapter(ch)
    assignments = AtomAssignmentResult(
        assignments=[
            AtomAssignment(atom_id=atoms.atoms[0].atom_id, speaker="Narrator", unknown=True)
        ]
    )

    result = build_segmentation_from_assignments(ch, atoms, cast(), assignments)

    assert result.segments[0].speaker_id == "narrator"
    assert result.segments[0].unknown_speaker is True


def test_build_segmentation_canonicalizes_alias_speakers() -> None:
    ch = chapter("Victor spoke.")
    atoms = atomize_chapter(ch)
    assignments = AtomAssignmentResult(
        assignments=[AtomAssignment(atom_id=atoms.atoms[0].atom_id, speaker="Victor")]
    )

    result = build_segmentation_from_assignments(ch, atoms, cast(), assignments)

    assert result.segments[0].speaker_id == "victor-frankenstein"


def test_build_segmentation_canonicalizes_title_variants() -> None:
    ch = chapter("The professor spoke.")
    atoms = atomize_chapter(ch)
    book_cast = BookCast(
        characters=[
            CastCharacter(
                name="Narrator",
                aliases=[],
                description="Neutral adult audiobook narration voice.",
            ),
            CastCharacter(
                name="M. Krempe",
                aliases=["Krempe"],
                description="Older German-Swiss male voice, blunt and nasal.",
            ),
        ]
    )
    assignments = AtomAssignmentResult(
        assignments=[AtomAssignment(atom_id=atoms.atoms[0].atom_id, speaker="Mr. Krempe")]
    )

    result = build_segmentation_from_assignments(ch, atoms, book_cast, assignments)

    assert result.segments[0].speaker_id == "m-krempe"


def test_conflicting_titled_speaker_does_not_resolve_to_bare_surname_alias() -> None:
    book_cast = BookCast(
        characters=[
            CastCharacter(
                name="Narrator",
                aliases=[],
                description="Neutral adult audiobook narration voice.",
            ),
            CastCharacter(
                name="Mr. Bingley",
                aliases=["Bingley"],
                description="Young adult male voice, warm and animated.",
            ),
        ]
    )
    assignments = AtomAssignmentResult(
        assignments=[AtomAssignment(atom_id="a00000", speaker="Miss Bingley")]
    )

    canonicalized = canonicalize_assignments_for_cast(assignments, book_cast)

    assert canonicalized.assignments[0].speaker == "Miss Bingley"
    assert assignment_speakers_outside_cast(canonicalized, book_cast) == ["Miss Bingley"]


def test_repairs_narrator_quote_from_following_attribution() -> None:
    ch = chapter("“Hello,” said Victor.")
    atoms = ChapterAtoms(
        chapter_id=ch.chapter_id,
        atoms=[
            TextAtom(
                atom_id="a00000",
                order=0,
                text="“Hello,”",
                kind=AtomKind.QUOTED_DIALOGUE,
            ),
            TextAtom(
                atom_id="a00001",
                order=1,
                text=" said Victor.",
                kind=AtomKind.NARRATION,
            ),
        ],
    )
    assignments = AtomAssignmentResult(
        assignments=[
            AtomAssignment(atom_id=atoms.atoms[0].atom_id, speaker="Narrator"),
            AtomAssignment(atom_id=atoms.atoms[1].atom_id, speaker="Victor Frankenstein"),
        ]
    )

    repaired = repair_dialogue_assignments_from_attribution(atoms, assignments, cast())
    result = build_segmentation_from_assignments(ch, atoms, cast(), repaired)

    assert result.segments[0].speaker_id == "victor-frankenstein"
    assert result.segments[0].text == "“Hello,”"
    assert result.segments[1].speaker_id == "narrator"
    assert result.segments[1].text == " said Victor."


def test_repairs_split_quote_around_narrator_attribution() -> None:
    ch = chapter("“Hello,” said Victor; “come in.”")
    atoms = atomize_chapter(ch)
    assignments = AtomAssignmentResult(
        assignments=[
            AtomAssignment(atom_id=atoms.atoms[0].atom_id, speaker="Narrator"),
            AtomAssignment(atom_id=atoms.atoms[1].atom_id, speaker="Victor Frankenstein"),
            AtomAssignment(atom_id=atoms.atoms[2].atom_id, speaker="Narrator"),
        ]
    )

    repaired = repair_dialogue_assignments_from_attribution(atoms, assignments, cast())
    result = build_segmentation_from_assignments(ch, atoms, cast(), repaired)

    assert [segment.speaker_id for segment in result.segments] == [
        "victor-frankenstein",
        "narrator",
        "victor-frankenstein",
    ]
    assert [segment.text for segment in result.segments] == [
        "“Hello,”",
        " said Victor; ",
        "“come in.”",
    ]


def test_unapproved_speakers_can_be_marked_unknown_for_narrator() -> None:
    ch = chapter("A voice cried out.")
    atoms = atomize_chapter(ch)
    assignments = AtomAssignmentResult(
        assignments=[
            AtomAssignment(atom_id=atoms.atoms[0].atom_id, speaker="Missing Speaker")
        ]
    )

    repaired = assignments_with_unapproved_speakers_as_unknown(assignments, cast())
    result = build_segmentation_from_assignments(ch, atoms, cast(), repaired)

    assert result.segments[0].speaker_id == "narrator"
    assert result.segments[0].unknown_speaker is True


def test_assignments_must_cover_every_atom_once() -> None:
    ch = chapter()
    atoms = atomize_chapter(ch)
    assignments = AtomAssignmentResult(
        assignments=[AtomAssignment(atom_id=atoms.atoms[0].atom_id, speaker="Narrator")]
    )

    with pytest.raises(ValidationError, match="assignments missing atom ids"):
        build_segmentation_from_assignments(ch, atoms, cast(), assignments)


def test_assignments_reject_unknown_speakers() -> None:
    ch = chapter()
    atoms = atomize_chapter(ch)
    assignments = AtomAssignmentResult(
        assignments=[
            AtomAssignment(atom_id=atom.atom_id, speaker="Missing Speaker")
            for atom in atoms.atoms
        ]
    )

    with pytest.raises(ValidationError, match="speaker outside cast"):
        build_segmentation_from_assignments(ch, atoms, cast(), assignments)


def test_unknown_assignment_is_normalized_to_narrator() -> None:
    ch = chapter()
    atoms = atomize_chapter(ch)
    assignments = AtomAssignmentResult(
        assignments=[
            AtomAssignment(
                atom_id=atom.atom_id,
                speaker="Victor Frankenstein",
                unknown=True,
            )
            for atom in atoms.atoms
        ]
    )

    result = build_segmentation_from_assignments(ch, atoms, cast(), assignments)

    assert [segment.speaker_id for segment in result.segments] == ["narrator"]
    assert result.segments[0].unknown_speaker is True


def test_cast_requires_narrator() -> None:
    with pytest.raises(ValueError, match="Narrator"):
        BookCast(
            characters=[
                CastCharacter(
                    name="Victor Frankenstein",
                    aliases=[],
                    description="Young adult Swiss-French male voice.",
                )
            ]
        )
