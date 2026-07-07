from __future__ import annotations

from .exceptions import ValidationError
from .models import SegmentStyleResult, SegmentationResult


def segmentation_needs_style_instructions(segmentation: SegmentationResult) -> bool:
    return any(not segment.style_instruction for segment in segmentation.segments)


def apply_segment_style_instructions(
    segmentation: SegmentationResult, styles: SegmentStyleResult
) -> SegmentationResult:
    expected_ids = [segment.segment_id for segment in segmentation.segments]
    style_by_id = {style.segment_id: style.style_instruction for style in styles.segment_styles}

    missing = sorted(set(expected_ids) - set(style_by_id))
    if missing:
        raise ValidationError(f"style instructions missing segment ids: {missing}")

    unknown = sorted(set(style_by_id) - set(expected_ids))
    if unknown:
        raise ValidationError(f"style instructions reference unknown segment ids: {unknown}")

    return segmentation.model_copy(
        update={
            "segments": [
                segment.model_copy(update={"style_instruction": style_by_id[segment.segment_id]})
                for segment in segmentation.segments
            ]
        }
    )
