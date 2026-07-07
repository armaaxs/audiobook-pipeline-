from __future__ import annotations

import re
from difflib import SequenceMatcher

from .exceptions import ValidationError
from .models import SegmentationResult, VoiceCatalog
from .text import normalize_text
from .voices import resolve_voice_entry, speaker_by_id


PUNCT_RE = re.compile(r"[^\w\s']", re.UNICODE)


def normalize_for_comparison(text: str) -> str:
    return normalize_text(PUNCT_RE.sub(" ", text).casefold())


def score_segmentation_reconstruction(
    chapter_text: str, segmentation: SegmentationResult
) -> float:
    if "".join(segment.text for segment in segmentation.segments) == chapter_text:
        return 1.0
    original = normalize_for_comparison(chapter_text)
    reconstructed = normalize_for_comparison(" ".join(segment.text for segment in segmentation.segments))
    if not original or not reconstructed:
        raise ValidationError("chapter text and reconstructed segment text must be non-empty")
    return SequenceMatcher(None, original, reconstructed, autojunk=False).ratio()


def reconstruction_score_message(chapter_id: str, score: float) -> str:
    base = f"reconstruction score {chapter_id}: {score:.3f}"
    if score >= 0.985:
        return f"{base} ok"
    if score >= 0.950:
        return f"{base} warning: some text may be dropped, rewritten, or reordered"
    return f"{base} poor: likely substantial dropped, rewritten, or reordered text"


def validate_voice_catalog(segmentation: SegmentationResult, catalog: VoiceCatalog) -> None:
    speakers = speaker_by_id(segmentation)
    for segment in segmentation.segments:
        resolve_voice_entry(catalog, speakers[segment.speaker_id])
    for voice in catalog.voices:
        sentences = [part for part in re.split(r"[.!?]+", voice.voice_description) if part.strip()]
        if not 1 <= len(sentences) <= 4:
            raise ValidationError(
                f"voice description for {voice.speaker_id} must be 1-4 concise sentences"
            )
