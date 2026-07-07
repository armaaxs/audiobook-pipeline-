from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import PipelineConfig
from .intro import DEFAULT_INTRO_BRAND, DEFAULT_INTRO_STYLE_INSTRUCTION
from .json_io import write_json
from .llm_openrouter import (
    assignment_request_schema,
    cast_request_schema,
    segmentation_request_schema,
    style_request_schema,
)
from .models import (
    AtomAssignmentResult,
    BookCast,
    BookManifest,
    ChapterAtoms,
    ChapterSubtitleManifest,
    ChapterText,
    IntroAudioManifest,
    SegmentationResult,
    VoiceCatalog,
    schema_for,
)
from .pipeline import AudiobookPipeline
from .review import ReviewOptions, SpeakerEdit, SpeakerValueEdit, review_segmentations
from .selection import ChapterSelection


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="audiobook-pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="run full EPUB to chapter MP3 pipeline")
    run.add_argument("epub", type=Path)
    run.add_argument("--out", type=Path, help="default: output/<epub filename without extension>")
    run.add_argument("--openrouter-model", default=PipelineConfig().openrouter_model)
    run.add_argument(
        "--cast-verifier-model",
        default=PipelineConfig().cast_verifier_model,
        help=f"OpenRouter model for cast verification; default: {PipelineConfig().cast_verifier_model}",
    )
    run.add_argument(
        "--tts-workers",
        type=positive_int,
        default=PipelineConfig().tts_workers,
        help=f"parallel DeepInfra TTS clip requests; default: {PipelineConfig().tts_workers}",
    )
    run.add_argument(
        "--repeat-untill-complete",
        "--repeat-until-complete",
        dest="repeat_until_complete",
        action="store_true",
        help="after each full render pass, retry incomplete clips until all are complete",
    )
    run.add_argument("--no-srt", action="store_true", help="skip SRT subtitle generation")
    run.add_argument("--no-resume", action="store_true")
    run.add_argument(
        "--stream-output",
        action="store_true",
        help="stream the model's visible JSON response while segmenting",
    )
    run.add_argument("--keep-acknowledgements", action="store_true")
    run.add_argument("--keep-dedication", action="store_true")
    run.add_argument(
        "--keep-sections",
        help="only keep these section numbers/ids as chapters, e.g. 3,4,8-36",
    )
    run.add_argument(
        "--exclude-sections",
        help="drop these section numbers/ids from chapters, e.g. 37 or 3,4,37-colophon",
    )

    segment = subparsers.add_parser(
        "segment",
        help="extract chapters and segment them using saved book.cast.json",
    )
    segment.add_argument("epub", type=Path)
    segment.add_argument("--out", type=Path, help="default: output/<epub filename without extension>")
    segment.add_argument("--openrouter-model", default=PipelineConfig().openrouter_model)
    segment.add_argument("--no-resume", action="store_true")
    segment.add_argument(
        "--stream-output",
        action="store_true",
        help="stream the model's visible JSON response while segmenting",
    )
    segment.add_argument("--keep-acknowledgements", action="store_true")
    segment.add_argument("--keep-dedication", action="store_true")
    segment.add_argument(
        "--keep-sections",
        help="only keep these section numbers/ids as chapters, e.g. 3,4,8-36",
    )
    segment.add_argument(
        "--exclude-sections",
        help="drop these section numbers/ids from chapters, e.g. 37 or 3,4,37-colophon",
    )

    cast = subparsers.add_parser(
        "cast",
        help="extract chapters, generate book.cast.generated.json, and verify book.cast.json",
    )
    cast.add_argument("epub", type=Path)
    cast.add_argument("--out", type=Path, help="default: output/<epub filename without extension>")
    cast.add_argument("--openrouter-model", default=PipelineConfig().openrouter_model)
    cast.add_argument(
        "--cast-verifier-model",
        default=PipelineConfig().cast_verifier_model,
        help=f"OpenRouter model for cast verification; default: {PipelineConfig().cast_verifier_model}",
    )
    cast.add_argument("--no-resume", action="store_true")
    cast.add_argument(
        "--stream-output",
        action="store_true",
        help="stream the model's visible JSON response while discovering cast",
    )
    cast.add_argument("--keep-acknowledgements", action="store_true")
    cast.add_argument("--keep-dedication", action="store_true")
    cast.add_argument(
        "--keep-sections",
        help="only keep these section numbers/ids as chapters, e.g. 3,4,8-36",
    )
    cast.add_argument(
        "--exclude-sections",
        help="drop these section numbers/ids from chapters, e.g. 37 or 3,4,37-colophon",
    )

    extract = subparsers.add_parser("extract", help="extract and filter story chapters only")
    extract.add_argument("epub", type=Path)
    extract.add_argument("--out", type=Path, help="default: output/<epub filename without extension>")
    extract.add_argument("--keep-acknowledgements", action="store_true")
    extract.add_argument("--keep-dedication", action="store_true")
    extract.add_argument(
        "--keep-sections",
        help="only keep these section numbers/ids as chapters, e.g. 3,4,8-36",
    )
    extract.add_argument(
        "--exclude-sections",
        help="drop these section numbers/ids from chapters, e.g. 37 or 3,4,37-colophon",
    )

    schema = subparsers.add_parser("schema", help="print a manifest JSON schema")
    schema.add_argument(
        "name",
        choices=[
            "assignments",
            "atoms",
            "book",
            "cast",
            "chapter",
            "intro",
            "segmentation",
            "styles",
            "subtitles",
            "voices",
        ],
    )
    schema.add_argument("--out", type=Path)

    review = subparsers.add_parser(
        "review-segmentation",
        help="inspect or edit saved segmentation speaker mappings before TTS",
    )
    review.add_argument("--out", type=Path, required=True)
    review.add_argument("--chapter", help="limit review/editing to one chapter id")
    review.add_argument("--show-segments", action="store_true")
    review.add_argument(
        "--merge",
        action="append",
        default=[],
        help="merge one speaker into another, e.g. lizzy=elizabeth",
    )
    review.add_argument(
        "--rename",
        action="append",
        default=[],
        help="rename a speaker display name, e.g. elizabeth='Elizabeth Bennet'",
    )
    review.add_argument(
        "--alias",
        action="append",
        default=[],
        help="add a speaker alias, e.g. elizabeth=Lizzy",
    )
    review.add_argument(
        "--set-voice",
        action="append",
        default=[],
        help="replace a speaker voice description, e.g. narrator='Warm mature voice.'",
    )

    voices = subparsers.add_parser(
        "voices",
        help="generate voice samples and cloned DeepInfra voices from reviewed segmentation",
    )
    voices.add_argument("--out", type=Path, required=True)
    voices.add_argument(
        "--tts-workers",
        type=positive_int,
        default=PipelineConfig().tts_workers,
        help=f"parallel DeepInfra voice sample/clone requests; default: {PipelineConfig().tts_workers}",
    )
    voices.add_argument("--no-resume", action="store_true")

    plan_render = subparsers.add_parser(
        "plan-render",
        help="create render-plan manifests from reviewed voices and segmentations",
    )
    plan_render.add_argument("--out", type=Path, required=True)

    intro = subparsers.add_parser(
        "intro",
        help="generate a narrator-voice intro MP3 from an editable prompt template",
    )
    intro.add_argument("--out", type=Path, required=True)
    intro.add_argument(
        "--description",
        help="short line used in the intro template",
    )
    intro.add_argument(
        "--brand",
        default=DEFAULT_INTRO_BRAND,
        help=f"brand name used in the intro template; default: {DEFAULT_INTRO_BRAND}",
    )
    intro.add_argument(
        "--prompt-file",
        type=Path,
        help="override the default intro template file",
    )
    intro.add_argument(
        "--style-instruction",
        default=DEFAULT_INTRO_STYLE_INSTRUCTION,
        help="DeepInfra style instruction for the intro render",
    )
    intro.add_argument("--no-resume", action="store_true")

    render = subparsers.add_parser(
        "render",
        help="render TTS clips from saved render-plan manifests",
    )
    render.add_argument("--out", type=Path, required=True)
    render.add_argument(
        "--tts-workers",
        type=positive_int,
        default=PipelineConfig().tts_workers,
        help=f"parallel DeepInfra TTS clip requests; default: {PipelineConfig().tts_workers}",
    )
    render.add_argument(
        "--repeat-untill-complete",
        "--repeat-until-complete",
        dest="repeat_until_complete",
        action="store_true",
        help="after each full render pass, retry incomplete clips until all are complete",
    )
    render.add_argument("--no-resume", action="store_true")

    stitch = subparsers.add_parser(
        "stitch",
        help="stitch completed TTS clips into chapter MP3 files",
    )
    stitch.add_argument("--out", type=Path, required=True)
    stitch.add_argument("--no-srt", action="store_true", help="skip SRT subtitle generation")
    stitch.add_argument("--no-resume", action="store_true")

    subtitles = subparsers.add_parser(
        "subtitles",
        help="regenerate chapter SRT subtitle files from completed render plans",
    )
    subtitles.add_argument("--out", type=Path, required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "schema":
            payload = _schema_payload(args.name)
            if args.out:
                write_json(args.out, payload)
            else:
                import json

                print(json.dumps(payload, indent=2))
            return 0

        if args.command == "review-segmentation":
            output = review_segmentations(
                args.out,
                ReviewOptions(
                    chapter_id=args.chapter,
                    show_segments=args.show_segments,
                    merges=tuple(SpeakerEdit.parse(value) for value in args.merge),
                    renames=tuple(SpeakerValueEdit.parse(value, "rename") for value in args.rename),
                    aliases=tuple(SpeakerValueEdit.parse(value, "alias") for value in args.alias),
                    voice_descriptions=tuple(
                        SpeakerValueEdit.parse(value, "set-voice") for value in args.set_voice
                    ),
                ),
            )
            print(output)
            return 0

        config = PipelineConfig(
            openrouter_model=getattr(args, "openrouter_model", PipelineConfig().openrouter_model),
            cast_verifier_model=getattr(
                args,
                "cast_verifier_model",
                PipelineConfig().cast_verifier_model,
            ),
            keep_acknowledgements=getattr(args, "keep_acknowledgements", False),
            keep_dedication=getattr(args, "keep_dedication", False),
            tts_workers=getattr(args, "tts_workers", PipelineConfig().tts_workers),
        )
        pipeline = AudiobookPipeline(config)
        selection = ChapterSelection.parse(
            keep=getattr(args, "keep_sections", None),
            exclude=getattr(args, "exclude_sections", None),
        )

        if args.command == "extract":
            out_dir = resolve_output_dir(args.epub, args.out)
            chapters = pipeline.extract(args.epub, out_dir, selection)
            print(f"extracted {len(chapters)} story chapters into {out_dir}")
            return 0

        if args.command == "segment":
            out_dir = resolve_output_dir(args.epub, args.out)
            progress = stderr_progress
            segmentations = pipeline.segment(
                args.epub,
                out_dir,
                resume=not args.no_resume,
                selection=selection,
                stream_output=args.stream_output,
                progress=progress,
            )
            print(f"wrote {len(segmentations)} segmentation manifest(s) into {out_dir}")
            return 0

        if args.command == "cast":
            out_dir = resolve_output_dir(args.epub, args.out)
            progress = stderr_progress
            cast = pipeline.cast(
                args.epub,
                out_dir,
                resume=not args.no_resume,
                selection=selection,
                stream_output=args.stream_output,
                progress=progress,
            )
            print(
                f"wrote {len(cast.characters)} verified cast character(s) into "
                f"{out_dir / 'manifests' / 'book.cast.json'}"
            )
            return 0

        if args.command == "voices":
            progress = stderr_progress
            catalog = pipeline.voices(
                args.out,
                resume=not args.no_resume,
                progress=progress,
            )
            print(f"prepared {len(catalog.voices)} voice(s) into {args.out / 'manifests' / 'book.voices.json'}")
            return 0

        if args.command == "plan-render":
            progress = stderr_progress
            plans = pipeline.plan_render(args.out, progress=progress)
            total_clips = sum(len(plan.clips) for plan in plans)
            print(f"wrote {len(plans)} render plan(s), {total_clips} clip(s), into {args.out / 'manifests'}")
            return 0

        if args.command == "intro":
            progress = stderr_progress
            manifest = pipeline.intro(
                args.out,
                description=args.description,
                brand=args.brand,
                prompt_file=args.prompt_file,
                style_instruction=args.style_instruction,
                resume=not args.no_resume,
                progress=progress,
            )
            print(f"wrote intro audio into {manifest.audio_path}")
            print(manifest.text)
            return 0

        if args.command == "render":
            progress = stderr_progress
            plans = pipeline.render(
                args.out,
                resume=not args.no_resume,
                repeat_until_complete=args.repeat_until_complete,
                progress=progress,
            )
            total_clips = sum(len(plan.clips) for plan in plans)
            print(f"rendered {total_clips} clip(s) into {args.out / 'clips'}")
            return 0

        if args.command == "stitch":
            progress = stderr_progress
            manifests = pipeline.stitch(
                args.out,
                resume=not args.no_resume,
                generate_srt=not args.no_srt,
                progress=progress,
            )
            print(f"stitched {len(manifests)} chapter audio file(s) into {args.out / 'audio'}")
            return 0

        if args.command == "subtitles":
            progress = stderr_progress
            manifests = pipeline.subtitles(args.out, progress=progress)
            print(f"wrote {len(manifests)} subtitle file(s) into {args.out / 'audio'}")
            return 0

        if args.command == "run":
            out_dir = resolve_output_dir(args.epub, args.out)
            progress = stderr_progress
            pipeline.run(
                args.epub,
                out_dir,
                resume=not args.no_resume,
                selection=selection,
                stream_output=args.stream_output,
                repeat_until_complete=args.repeat_until_complete,
                generate_srt=not args.no_srt,
                progress=progress,
            )
            print(f"wrote audiobook chapter audio into {out_dir}")
            return 0

    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    parser.error(f"unknown command: {args.command}")
    return 2


def _schema_payload(name: str) -> dict[str, object]:
    if name == "segmentation":
        return segmentation_request_schema()
    if name == "assignments":
        return assignment_request_schema()
    if name == "cast":
        return cast_request_schema()
    if name == "styles":
        return style_request_schema()
    models = {
        "atoms": ChapterAtoms,
        "book": BookManifest,
        "cast": BookCast,
        "chapter": ChapterText,
        "intro": IntroAudioManifest,
        "assignments": AtomAssignmentResult,
        "subtitles": ChapterSubtitleManifest,
        "voices": VoiceCatalog,
    }
    return schema_for(models[name])


def resolve_output_dir(epub_path: Path, explicit_out: Path | None = None) -> Path:
    if explicit_out is not None:
        return explicit_out
    return Path("output") / epub_path.stem


def stderr_progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed
