from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from .audio import copy_single_clip_as_chapter, stitch_mp3
from .atoms import (
    assignment_speakers_outside_cast,
    assignments_with_unapproved_speakers_as_unknown,
    atomize_chapter,
    build_segmentation_from_assignments,
    normalize_assignments_for_cast,
    repair_dialogue_assignments_from_attribution,
    validate_assignments_cover_atoms,
    validate_atoms_reconstruct_chapter,
)
from .config import OutputLayout, PipelineConfig
from .deepinfra import DeepInfraMiMoClient
from .epub import extract_story_chapters
from .intro import (
    DEFAULT_INTRO_BRAND,
    DEFAULT_INTRO_PROMPT_PATH,
    DEFAULT_INTRO_STYLE_INSTRUCTION,
    build_intro_text,
)
from .json_io import read_model, write_model
from .llm_openrouter import OpenRouterSegmenter, default_cast
from .models import (
    AtomAssignmentResult,
    BookCast,
    CastDiscoveryProgress,
    BookManifest,
    ChapterAtoms,
    ChapterAudioManifest,
    ChapterSubtitleManifest,
    ChapterText,
    IntroAudioManifest,
    RenderClip,
    RenderPlan,
    RenderStatus,
    SegmentationResult,
    VoiceCatalog,
    VoiceEntry,
)
from .selection import ChapterSelection
from .styles import apply_segment_style_instructions, segmentation_needs_style_instructions
from .subtitles import build_chapter_subtitle_manifest, write_srt
from .text import slugify, split_for_tts
from .validation import (
    reconstruction_score_message,
    score_segmentation_reconstruction,
    validate_voice_catalog,
)
from .voices import (
    build_book_voice_catalog,
    build_voice_catalog_from_cast,
    resolve_voice_entry,
    speaker_by_id,
)


class AudiobookPipeline:
    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()

    def extract(
        self, epub_path: Path, out_dir: Path, selection: ChapterSelection | None = None
    ) -> list[ChapterText]:
        layout = OutputLayout(out_dir)
        layout.ensure()
        extracted = extract_story_chapters(epub_path, self.config, selection)
        write_model(layout.manifests / "book.json", extracted.manifest)
        for chapter in extracted.chapters:
            write_model(layout.chapters / f"{chapter.chapter_id}.json", chapter)
        return extracted.chapters

    def run(
        self,
        epub_path: Path,
        out_dir: Path,
        resume: bool = True,
        selection: ChapterSelection | None = None,
        stream_output: bool = False,
        repeat_until_complete: bool = False,
        generate_srt: bool = True,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        layout = OutputLayout(out_dir)
        layout.ensure()
        with _timed_step(progress, "extract"):
            _progress(progress, f"extracting {epub_path}...")
            chapters = self.extract(epub_path, out_dir, selection)
        _progress(progress, f"selected {len(chapters)} chapters")
        tts = DeepInfraMiMoClient(
            voice_design_model=self.config.voice_design_model,
            voice_clone_model=self.config.voice_clone_model,
        )
        with _timed_step(progress, "cast"):
            cast = self._get_or_create_cast(layout, chapters, resume, stream_output, progress)
        with _timed_step(progress, "segment"):
            segmentations = self._segment_chapters(
                layout, chapters, cast, resume, stream_output, progress
            )
        with _timed_step(progress, "voices"):
            catalog = self._prepare_book_voices(layout, tts, segmentations, resume, cast, progress)

        with _timed_step(progress, "plan render"):
            plans = [
                self._prepare_render_plan(layout, segmentation, catalog)
                for segmentation in segmentations
            ]
        with _timed_step(progress, "render"):
            plans = self._render_plans_until_complete(
                layout,
                tts,
                plans,
                resume,
                repeat_until_complete,
                progress,
            )
        with _timed_step(progress, "stitch"):
            for chapter, plan in zip(chapters, plans, strict=True):
                self._stitch_chapter(layout, chapter, plan, resume, generate_srt, progress)

    def cast(
        self,
        epub_path: Path,
        out_dir: Path,
        resume: bool = True,
        selection: ChapterSelection | None = None,
        stream_output: bool = False,
        progress: Callable[[str], None] | None = None,
    ) -> BookCast:
        layout = OutputLayout(out_dir)
        layout.ensure()
        with _timed_step(progress, "extract"):
            _progress(progress, f"extracting {epub_path}...")
            chapters = self.extract(epub_path, out_dir, selection)
        _progress(progress, f"selected {len(chapters)} chapters")
        with _timed_step(progress, "cast"):
            return self._get_or_create_cast(layout, chapters, resume, stream_output, progress)

    def segment(
        self,
        epub_path: Path,
        out_dir: Path,
        resume: bool = True,
        selection: ChapterSelection | None = None,
        stream_output: bool = False,
        progress: Callable[[str], None] | None = None,
    ) -> list[SegmentationResult]:
        layout = OutputLayout(out_dir)
        layout.ensure()
        with _timed_step(progress, "extract"):
            _progress(progress, f"extracting {epub_path}...")
            chapters = self.extract(epub_path, out_dir, selection)
        _progress(progress, f"selected {len(chapters)} chapters")
        cast = self._load_cast(layout)
        with _timed_step(progress, "segment"):
            return self._segment_chapters(layout, chapters, cast, resume, stream_output, progress)

    def voices(
        self,
        out_dir: Path,
        resume: bool = True,
        progress: Callable[[str], None] | None = None,
    ) -> VoiceCatalog:
        layout = OutputLayout(out_dir)
        chapters = self._load_chapters(layout)
        cast = self._load_cast(layout)
        segmentations = self._load_segmentations(layout, chapters)
        tts = DeepInfraMiMoClient(
            voice_design_model=self.config.voice_design_model,
            voice_clone_model=self.config.voice_clone_model,
        )
        with _timed_step(progress, "voices"):
            return self._prepare_book_voices(layout, tts, segmentations, resume, cast, progress)

    def plan_render(
        self,
        out_dir: Path,
        progress: Callable[[str], None] | None = None,
    ) -> list[RenderPlan]:
        layout = OutputLayout(out_dir)
        chapters = self._load_chapters(layout)
        segmentations = self._load_segmentations(layout, chapters)
        catalog = self._load_voice_catalog(layout)
        for segmentation in segmentations:
            validate_voice_catalog(segmentation, catalog)
        with _timed_step(progress, "plan render"):
            plans = [
                self._prepare_render_plan(layout, segmentation, catalog)
                for segmentation in segmentations
            ]
        _progress(progress, f"wrote {len(plans)} render plan manifest(s)")
        return plans

    def intro(
        self,
        out_dir: Path,
        description: str | None = None,
        brand: str = DEFAULT_INTRO_BRAND,
        prompt_file: Path | None = None,
        style_instruction: str | None = DEFAULT_INTRO_STYLE_INSTRUCTION,
        resume: bool = True,
        progress: Callable[[str], None] | None = None,
    ) -> IntroAudioManifest:
        layout = OutputLayout(out_dir)
        layout.ensure()
        book = read_model(layout.manifests / "book.json", BookManifest)
        catalog = self._load_voice_catalog(layout)
        narrator = _narrator_voice_entry(catalog)
        if not narrator.deepinfra_voice_id:
            raise RuntimeError("narrator voice is missing a DeepInfra clone id; rerun voices")

        intro_text = build_intro_text(
            title=book.title,
            author=book.author,
            description=description,
            brand=brand,
            template_path=prompt_file,
        )
        audio_path = layout.audio / "000-intro.mp3"
        manifest_path = layout.manifests / "intro.audio.json"
        actual_prompt_path = prompt_file or DEFAULT_INTRO_PROMPT_PATH
        if resume and audio_path.exists() and manifest_path.exists():
            manifest = read_model(manifest_path, IntroAudioManifest)
            if (
                manifest.text == intro_text
                and manifest.voice_id == narrator.deepinfra_voice_id
                and manifest.style_instruction == style_instruction
                and manifest.prompt_path == str(actual_prompt_path)
            ):
                _progress(progress, "using cached intro audio")
                return manifest

        tts = DeepInfraMiMoClient(
            voice_design_model=self.config.voice_design_model,
            voice_clone_model=self.config.voice_clone_model,
        )
        _progress(progress, f"rendering intro with narrator voice: {narrator.display_name}")
        with _timed_step(progress, "intro render"):
            tts.synthesize(
                intro_text,
                narrator.deepinfra_voice_id,
                audio_path,
                style_instruction=style_instruction,
            )

        manifest = IntroAudioManifest(
            title=book.title,
            author=book.author,
            text=intro_text,
            narrator_speaker_id=narrator.speaker_id,
            voice_id=narrator.deepinfra_voice_id,
            audio_path=str(audio_path),
            prompt_path=str(actual_prompt_path),
            style_instruction=style_instruction,
        )
        write_model(manifest_path, manifest)
        return manifest

    def render(
        self,
        out_dir: Path,
        resume: bool = True,
        repeat_until_complete: bool = False,
        progress: Callable[[str], None] | None = None,
    ) -> list[RenderPlan]:
        layout = OutputLayout(out_dir)
        chapters = self._load_chapters(layout)
        plans = self._load_render_plans(layout, chapters)
        tts = DeepInfraMiMoClient(
            voice_design_model=self.config.voice_design_model,
            voice_clone_model=self.config.voice_clone_model,
        )
        with _timed_step(progress, "render"):
            return self._render_plans_until_complete(
                layout,
                tts,
                plans,
                resume,
                repeat_until_complete,
                progress,
            )

    def stitch(
        self,
        out_dir: Path,
        resume: bool = True,
        generate_srt: bool = True,
        progress: Callable[[str], None] | None = None,
    ) -> list[ChapterAudioManifest]:
        layout = OutputLayout(out_dir)
        chapters = self._load_chapters(layout)
        plans = self._load_render_plans(layout, chapters)
        with _timed_step(progress, "stitch"):
            return [
                self._stitch_chapter(layout, chapter, plan, resume, generate_srt, progress)
                for chapter, plan in zip(chapters, plans, strict=True)
            ]

    def subtitles(
        self,
        out_dir: Path,
        progress: Callable[[str], None] | None = None,
    ) -> list[ChapterSubtitleManifest]:
        layout = OutputLayout(out_dir)
        chapters = self._load_chapters(layout)
        plans = self._load_render_plans(layout, chapters)
        catalog = self._load_voice_catalog(layout)
        with _timed_step(progress, "subtitles"):
            return [
                self._write_chapter_subtitles(layout, chapter, plan, catalog, progress)
                for chapter, plan in zip(chapters, plans, strict=True)
            ]

    def _load_chapters(self, layout: OutputLayout) -> list[ChapterText]:
        manifest_path = layout.manifests / "book.json"
        if not manifest_path.exists():
            raise RuntimeError(
                f"missing {manifest_path}; run extract first"
            )
        manifest = read_model(manifest_path, BookManifest)
        chapters: list[ChapterText] = []
        for chapter_id in manifest.chapter_ids:
            path = layout.chapters / f"{chapter_id}.json"
            if not path.exists():
                raise RuntimeError(f"missing {path}; rerun extract")
            chapters.append(read_model(path, ChapterText))
        return chapters

    def _load_cast(self, layout: OutputLayout) -> BookCast:
        path = layout.manifests / "book.cast.json"
        if not path.exists():
            raise RuntimeError(f"missing {path}; run cast first")
        return read_model(path, BookCast)

    def _load_segmentations(
        self, layout: OutputLayout, chapters: list[ChapterText]
    ) -> list[SegmentationResult]:
        segmentations: list[SegmentationResult] = []
        for chapter in chapters:
            path = layout.manifests / f"{chapter.chapter_id}.segmentation.json"
            if not path.exists():
                raise RuntimeError(f"missing {path}; run segment first")
            segmentations.append(read_model(path, SegmentationResult))
        return segmentations

    def _load_voice_catalog(self, layout: OutputLayout) -> VoiceCatalog:
        path = layout.manifests / "book.voices.json"
        if not path.exists():
            raise RuntimeError(f"missing {path}; run voices first")
        catalog = read_model(path, VoiceCatalog)
        missing_ids = [voice.display_name for voice in catalog.voices if not voice.deepinfra_voice_id]
        if missing_ids:
            raise RuntimeError(
                "voice catalog has entries without DeepInfra clone ids; rerun voices: "
                + ", ".join(missing_ids)
            )
        return catalog

    def _load_render_plans(
        self, layout: OutputLayout, chapters: list[ChapterText]
    ) -> list[RenderPlan]:
        plans: list[RenderPlan] = []
        for chapter in chapters:
            path = layout.manifests / f"{chapter.chapter_id}.render-plan.json"
            if not path.exists():
                raise RuntimeError(f"missing {path}; run plan-render first")
            plans.append(read_model(path, RenderPlan))
        return plans

    def _get_or_create_cast(
        self,
        layout: OutputLayout,
        chapters: list[ChapterText],
        resume: bool,
        stream_output: bool,
        progress: Callable[[str], None] | None = None,
    ) -> BookCast:
        path = layout.manifests / "book.cast.json"
        generated_path = layout.manifests / "book.cast.generated.json"
        progress_path = layout.manifests / "book.cast.progress.json"
        if resume and path.exists():
            _progress(progress, "using cached book cast")
            return read_model(path, BookCast)
        generated_cast = self._discover_cast_with_checkpoints(
            chapters=chapters,
            resume=resume,
            stream_output=stream_output,
            progress=progress,
            generated_path=generated_path,
            progress_path=progress_path,
        )

        verifier = OpenRouterSegmenter(
            model=self.config.cast_verifier_model,
            stream_output=stream_output,
            progress=progress,
        )
        verified_cast = verifier.verify_cast(generated_cast)
        write_model(path, verified_cast)
        return verified_cast

    def _discover_cast_with_checkpoints(
        self,
        chapters: list[ChapterText],
        resume: bool,
        stream_output: bool,
        generated_path: Path,
        progress_path: Path,
        progress: Callable[[str], None] | None = None,
    ) -> BookCast:
        chapter_ids = [chapter.chapter_id for chapter in chapters]
        checkpoint = (
            _load_cast_progress(progress_path, chapter_ids)
            if resume and progress_path.exists()
            else None
        )
        if resume and generated_path.exists() and not progress_path.exists():
            _progress(progress, "using cached generated book cast")
            return read_model(generated_path, BookCast)

        if resume and generated_path.exists() and checkpoint is not None:
            generated_cast = read_model(generated_path, BookCast)
            completed_ids = set(checkpoint.completed_chapter_ids)
            if len(completed_ids) == len(chapter_ids):
                _progress(progress, "using cached generated book cast")
                return generated_cast
            _progress(
                progress,
                f"resuming cast discovery after {len(completed_ids)}/{len(chapter_ids)} chapter(s)",
            )
        else:
            if resume and generated_path.exists() and progress_path.exists():
                _progress(
                    progress,
                    "cached generated cast progress does not match selected chapters; regenerating",
                )
            generated_cast = default_cast()
            completed_ids = set()

        segmenter = OpenRouterSegmenter(
            model=self.config.openrouter_model,
            stream_output=stream_output,
            progress=progress,
        )
        for index, chapter in enumerate(chapters, start=1):
            if chapter.chapter_id in completed_ids:
                _progress(
                    progress,
                    f"using cached cast discovery {index}/{len(chapters)}: {chapter.chapter_id}",
                )
                continue
            with _timed_step(
                progress,
                f"cast discovery {index}/{len(chapters)}: {chapter.chapter_id}",
            ):
                generated_cast = segmenter.discover_cast_chapter(
                    chapter,
                    generated_cast,
                    index,
                    len(chapters),
                )
            completed_ids.add(chapter.chapter_id)
            write_model(generated_path, generated_cast)
            write_model(
                progress_path,
                CastDiscoveryProgress(
                    chapter_ids=chapter_ids,
                    completed_chapter_ids=[
                        chapter_id for chapter_id in chapter_ids if chapter_id in completed_ids
                    ],
                ),
            )

        return generated_cast

    def _segment_chapters(
        self,
        layout: OutputLayout,
        chapters: list[ChapterText],
        cast: BookCast,
        resume: bool,
        stream_output: bool,
        progress: Callable[[str], None] | None = None,
    ) -> list[SegmentationResult]:
        max_passes = 5
        for pass_index in range(1, max_passes + 1):
            segmenter: OpenRouterSegmenter | None = None
            segmentations: list[SegmentationResult] = []
            cast_changed = False
            total = len(chapters)
            if pass_index > 1:
                _progress(
                    progress,
                    "book cast changed during segmentation; rechecking stale chapter assignments",
                )
            for index, chapter in enumerate(chapters, start=1):
                use_cache = resume and self._segmentation_cache_valid(layout, chapter, cast)
                if use_cache:
                    _progress(
                        progress,
                        f"using cached segmentation {index}/{total}: {chapter.chapter_id}",
                    )
                else:
                    _progress(progress, f"segmenting {index}/{total}: {chapter.chapter_id}")
                    segmenter = segmenter or OpenRouterSegmenter(
                        model=self.config.openrouter_model,
                        stream_output=stream_output,
                        progress=progress,
                    )
                before = _cast_signature(cast)
                with _timed_step(progress, f"segmentation {index}/{total}: {chapter.chapter_id}"):
                    segmentations.append(
                        self._segment_chapter(
                            layout=layout,
                            segmenter=segmenter,
                            chapter=chapter,
                            cast=cast,
                            resume=resume,
                            stream_output=stream_output,
                            progress=progress,
                            use_segmentation_cache=use_cache,
                            chapter_label=f"{index}/{total}: {chapter.chapter_id}",
                        )
                    )
                if _cast_signature(cast) != before:
                    cast_changed = True
            if not cast_changed:
                return segmentations

        raise RuntimeError("cast kept changing during segmentation; rerun after reviewing book.cast.json")

    def _segmentation_cache_valid(
        self, layout: OutputLayout, chapter: ChapterText, cast: BookCast
    ) -> bool:
        segmentation_path = layout.manifests / f"{chapter.chapter_id}.segmentation.json"
        assignments_path = layout.manifests / f"{chapter.chapter_id}.assignments.json"
        if not segmentation_path.exists() or not assignments_path.exists():
            return False
        try:
            segmentation = read_model(segmentation_path, SegmentationResult)
        except Exception:
            return False
        return _segmentation_cast_identity(segmentation) == _cast_identity(cast)

    def _segment_chapter(
        self,
        layout: OutputLayout,
        segmenter: OpenRouterSegmenter | None,
        chapter: ChapterText,
        cast: BookCast,
        resume: bool,
        stream_output: bool = False,
        progress: Callable[[str], None] | None = None,
        use_segmentation_cache: bool | None = None,
        chapter_label: str | None = None,
    ) -> SegmentationResult:
        atoms_path = layout.manifests / f"{chapter.chapter_id}.atoms.json"
        assignments_path = layout.manifests / f"{chapter.chapter_id}.assignments.json"
        segmentation_path = layout.manifests / f"{chapter.chapter_id}.segmentation.json"
        atoms = self._load_or_create_atoms(chapter, atoms_path, resume, progress, chapter_label)

        load_segmentation_cache = (
            resume
            and segmentation_path.exists()
            and assignments_path.exists()
            and (use_segmentation_cache if use_segmentation_cache is not None else True)
        )
        loaded_segmentation_from_cache = False
        if load_segmentation_cache:
            segmentation = read_model(segmentation_path, SegmentationResult)
            loaded_segmentation_from_cache = True
        else:
            assignments: AtomAssignmentResult | None = None
            if resume and assignments_path.exists():
                try:
                    assignments = read_model(assignments_path, AtomAssignmentResult)
                    validate_assignments_cover_atoms(atoms, assignments)
                    _progress(
                        progress,
                        f"using cached assignments {chapter_label or chapter.chapter_id}",
                    )
                except Exception as exc:
                    assignments = None
                    assignments_path.unlink(missing_ok=True)
                    _progress(
                        progress,
                        "cached assignments invalid; regenerating "
                        f"{chapter_label or chapter.chapter_id}: {exc}",
                    )
            if assignments is None:
                segmenter = segmenter or OpenRouterSegmenter(
                    model=self.config.openrouter_model,
                    stream_output=stream_output,
                    progress=progress,
                )
                with _timed_step(
                    progress,
                    f"atom assignment {chapter_label or chapter.chapter_id}",
                ):
                    assignments = segmenter.assign_chapter(chapter, atoms, cast)
            assignments = self._approve_assignments(
                layout, segmenter, chapter, atoms, cast, assignments, progress
            )
            segmentation = build_segmentation_from_assignments(chapter, atoms, cast, assignments)
            write_model(assignments_path, assignments)
        added_styles = False
        if segmentation_needs_style_instructions(segmentation):
            segmenter = segmenter or OpenRouterSegmenter(
                model=self.config.openrouter_model,
                stream_output=stream_output,
                progress=progress,
            )
            with _timed_step(
                progress,
                f"segment style {chapter_label or chapter.chapter_id}",
            ):
                styles = segmenter.style_segments(chapter, segmentation)
            segmentation = apply_segment_style_instructions(segmentation, styles)
            added_styles = True
        score = score_segmentation_reconstruction(chapter.text, segmentation)
        _progress(progress, reconstruction_score_message(chapter.chapter_id, score))
        if not loaded_segmentation_from_cache or added_styles:
            write_model(segmentation_path, segmentation)
        return segmentation

    def _load_or_create_atoms(
        self,
        chapter: ChapterText,
        atoms_path: Path,
        resume: bool,
        progress: Callable[[str], None] | None = None,
        chapter_label: str | None = None,
    ) -> ChapterAtoms:
        if resume and atoms_path.exists():
            try:
                atoms = read_model(atoms_path, ChapterAtoms)
                if atoms.chapter_id != chapter.chapter_id:
                    raise ValueError("cached atoms chapter_id does not match chapter")
                validate_atoms_reconstruct_chapter(chapter, atoms)
                _progress(progress, f"using cached atoms {chapter_label or chapter.chapter_id}")
                return atoms
            except Exception:
                _progress(
                    progress,
                    f"cached atoms invalid; regenerating {chapter_label or chapter.chapter_id}",
                )
        with _timed_step(progress, f"atomization {chapter_label or chapter.chapter_id}"):
            atoms = atomize_chapter(chapter)
        write_model(atoms_path, atoms)
        return atoms

    def _approve_assignments(
        self,
        layout: OutputLayout,
        segmenter: OpenRouterSegmenter | None,
        chapter: ChapterText,
        atoms: ChapterAtoms,
        cast: BookCast,
        assignments: AtomAssignmentResult,
        progress: Callable[[str], None] | None = None,
    ) -> AtomAssignmentResult:
        assignments = normalize_assignments_for_cast(assignments, cast)
        missing = assignment_speakers_outside_cast(assignments, cast)
        if not missing:
            return repair_dialogue_assignments_from_attribution(atoms, assignments, cast)

        segmenter = segmenter or OpenRouterSegmenter(
            model=self.config.openrouter_model,
            progress=progress,
        )
        repaired_cast = segmenter.repair_cast_for_assignment(chapter, atoms, cast, missing)
        if _cast_signature(repaired_cast) != _cast_signature(cast):
            cast.characters = repaired_cast.characters
            write_model(layout.manifests / "book.cast.json", cast)
            _progress(progress, f"updated book cast to {len(cast.characters)} character(s)")

        assignments = normalize_assignments_for_cast(assignments, cast)
        missing = assignment_speakers_outside_cast(assignments, cast)
        if missing:
            _progress(
                progress,
                "unapproved speaker(s) remain after cast repair; assigning to Narrator "
                f"with unknown=true: {', '.join(missing)}",
            )
            assignments = assignments_with_unapproved_speakers_as_unknown(assignments, cast)
        return repair_dialogue_assignments_from_attribution(atoms, assignments, cast)

    def _prepare_book_voices(
        self,
        layout: OutputLayout,
        tts: DeepInfraMiMoClient,
        segmentations: list[SegmentationResult],
        resume: bool,
        cast: BookCast | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> VoiceCatalog:
        path = layout.manifests / "book.voices.json"
        expected_catalog = build_voice_catalog_from_cast(cast, segmentations) if cast else None
        if resume and path.exists():
            catalog = read_model(path, VoiceCatalog)
            if expected_catalog and _voice_signature(catalog) != _voice_signature(expected_catalog):
                catalog = expected_catalog
            if all(voice.deepinfra_voice_id for voice in catalog.voices):
                for segmentation in segmentations:
                    validate_voice_catalog(segmentation, catalog)
                return catalog
        else:
            catalog = expected_catalog or build_book_voice_catalog(segmentations)

        workers = max(1, self.config.tts_workers)
        total = len(catalog.voices)
        _progress(progress, f"preparing {total} book voice(s) with {workers} voice worker(s)")
        voices: list[VoiceEntry | None] = [None] * total
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    self._prepare_one_book_voice,
                    layout,
                    tts,
                    voice,
                    index,
                    total,
                    resume,
                    progress,
                ): index
                for index, voice in enumerate(catalog.voices, start=1)
            }
            for future in as_completed(futures):
                index = futures[future]
                voices[index - 1] = future.result()

        catalog = VoiceCatalog(
            chapter_id=None,
            voices=[voice for voice in voices if voice is not None],
        )
        for segmentation in segmentations:
            validate_voice_catalog(segmentation, catalog)
        write_model(path, catalog)
        return catalog

    def _prepare_one_book_voice(
        self,
        layout: OutputLayout,
        tts: DeepInfraMiMoClient,
        voice: VoiceEntry,
        index: int,
        total: int,
        resume: bool,
        progress: Callable[[str], None] | None = None,
    ) -> VoiceEntry:
        sample_path = layout.voices / f"{voice.speaker_id}.sample.wav"
        if voice.design_sample_path:
            sample_path = Path(voice.design_sample_path)
        if not (resume and sample_path.exists()):
            _progress(
                progress,
                f"generating voice sample {index}/{total}: {voice.display_name}",
            )
            with _timed_step(progress, f"voice sample {index}/{total}: {voice.display_name}"):
                tts.generate_voice_sample(voice.voice_description, sample_path)
        else:
            _progress(
                progress,
                f"using cached voice sample {index}/{total}: {voice.display_name}",
            )
        if voice.deepinfra_voice_id:
            voice_id = voice.deepinfra_voice_id
            _progress(
                progress,
                f"using cached cloned voice {index}/{total}: {voice.display_name}",
            )
        else:
            _progress(
                progress,
                f"uploading cloned voice {index}/{total}: {voice.display_name}",
            )
            with _timed_step(progress, f"voice clone {index}/{total}: {voice.display_name}"):
                voice_id = tts.upload_custom_voice(voice.speaker_id, sample_path)
        return voice.model_copy(
            update={"design_sample_path": str(sample_path), "deepinfra_voice_id": voice_id}
        )

    def _prepare_render_plan(
        self, layout: OutputLayout, segmentation: SegmentationResult, catalog: VoiceCatalog
    ) -> RenderPlan:
        speakers = speaker_by_id(segmentation)
        clips: list[RenderClip] = []
        clip_order = 0
        for segment in segmentation.segments:
            voice = resolve_voice_entry(catalog, speakers[segment.speaker_id])
            parts = split_for_tts(segment.text, self.config.max_tts_chars)
            for part_index, part in enumerate(parts):
                clip_id = f"{segmentation.chapter_id}-{clip_order:05d}"
                clips.append(
                    RenderClip(
                        clip_id=clip_id,
                        chapter_id=segmentation.chapter_id,
                        segment_id=segment.segment_id,
                        order=clip_order,
                        speaker_id=voice.speaker_id,
                        voice_id=voice.deepinfra_voice_id,
                        text=part,
                        style_instruction=segment.style_instruction,
                        output_path=str(
                            layout.clips
                            / f"{segmentation.chapter_id}-{segment.order:05d}-{part_index:02d}.mp3"
                        ),
                    )
                )
                clip_order += 1
        plan = RenderPlan(chapter_id=segmentation.chapter_id, clips=clips)
        write_model(layout.manifests / f"{segmentation.chapter_id}.render-plan.json", plan)
        return plan

    def _render_clips(
        self,
        layout: OutputLayout,
        tts: DeepInfraMiMoClient,
        plan: RenderPlan,
        resume: bool,
        progress: Callable[[str], None] | None = None,
    ) -> RenderPlan:
        return self._render_plans(layout, tts, [plan], resume, progress)[0]

    def _render_plans_until_complete(
        self,
        layout: OutputLayout,
        tts: DeepInfraMiMoClient,
        plans: list[RenderPlan],
        resume: bool,
        repeat_until_complete: bool,
        progress: Callable[[str], None] | None = None,
    ) -> list[RenderPlan]:
        if not repeat_until_complete:
            return self._render_plans(layout, tts, plans, resume, progress)

        attempt = 1
        current_plans = plans
        current_resume = resume
        while True:
            _progress(progress, f"starting render pass {attempt}")
            try:
                return self._render_plans(
                    layout,
                    tts,
                    current_plans,
                    current_resume,
                    progress,
                )
            except RuntimeError as exc:
                current_plans = _reload_render_plans(layout, current_plans)
                incomplete = _incomplete_render_clips(current_plans)
                if not incomplete:
                    return current_plans
                blocking = [clip.clip_id for clip in incomplete if not clip.voice_id]
                if blocking:
                    raise RuntimeError(
                        "cannot repeat render until complete; clip(s) are missing voice_id: "
                        + ", ".join(blocking[:10])
                    ) from exc
                _progress(
                    progress,
                    f"render pass {attempt} ended with {len(incomplete)} incomplete clip(s); "
                    "retrying failed/missing clips",
                )
                attempt += 1
                current_resume = True

    def _render_plans(
        self,
        layout: OutputLayout,
        tts: DeepInfraMiMoClient,
        plans: list[RenderPlan],
        resume: bool,
        progress: Callable[[str], None] | None = None,
    ) -> list[RenderPlan]:
        total = sum(len(plan.clips) for plan in plans)
        if total == 0:
            return plans

        workers = max(1, self.config.tts_workers)
        _progress(progress, f"rendering {total} clip(s) with {workers} TTS worker(s)")
        rendered: list[list[RenderClip | None]] = [
            [None] * len(plan.clips) for plan in plans
        ]
        futures = {}
        failures: list[str] = []
        completed = 0
        scheduled = 0

        with ThreadPoolExecutor(max_workers=workers) as executor:
            for plan_index, plan in enumerate(plans):
                for clip_index, clip in enumerate(plan.clips):
                    output_path = Path(clip.output_path)
                    if resume and output_path.exists():
                        completed += 1
                        _progress(progress, f"using cached clip {completed}/{total}: {clip.clip_id}")
                        rendered[plan_index][clip_index] = clip.model_copy(
                            update={"status": RenderStatus.COMPLETE, "error": None}
                        )
                        continue
                    if not clip.voice_id:
                        completed += 1
                        failures.append(f"{clip.clip_id}: missing voice_id")
                        rendered[plan_index][clip_index] = clip.model_copy(
                            update={"status": RenderStatus.FAILED, "error": "missing voice_id"}
                        )
                        continue
                    scheduled += 1
                    future = executor.submit(_render_one_clip, tts, clip)
                    futures[future] = (plan_index, clip_index, clip, time.perf_counter())

            for future in as_completed(futures):
                plan_index, clip_index, clip, started_at = futures[future]
                completed += 1
                elapsed = _format_duration(time.perf_counter() - started_at)
                try:
                    rendered_clip = future.result()
                    _progress(progress, f"completed clip {completed}/{total}: {clip.clip_id} in {elapsed}")
                except Exception as exc:
                    error = _short_error(str(exc))
                    rendered_clip = clip.model_copy(
                        update={"status": RenderStatus.FAILED, "error": error}
                    )
                    failures.append(f"{clip.clip_id}: {error}")
                    _progress(progress, f"failed clip {completed}/{total}: {clip.clip_id} after {elapsed}: {error}")
                rendered[plan_index][clip_index] = rendered_clip

        updated_plans: list[RenderPlan] = []
        for plan, rendered_clips in zip(plans, rendered, strict=True):
            complete_rendered_clips = [
                clip
                for clip in rendered_clips
                if clip is not None
            ]
            if len(complete_rendered_clips) != len(plan.clips):
                raise RuntimeError(f"internal render error for chapter: {plan.chapter_id}")
            updated = RenderPlan(chapter_id=plan.chapter_id, clips=complete_rendered_clips)
            write_model(layout.manifests / f"{plan.chapter_id}.render-plan.json", updated)
            updated_plans.append(updated)

        if failures:
            raise RuntimeError(f"{len(failures)} TTS clip render(s) failed: {failures[:5]}")
        if scheduled == 0:
            _progress(progress, "all TTS clips were already cached")
        return updated_plans

    def _stitch_chapter(
        self,
        layout: OutputLayout,
        chapter: ChapterText,
        plan: RenderPlan,
        resume: bool,
        generate_srt: bool,
        progress: Callable[[str], None] | None = None,
    ) -> ChapterAudioManifest:
        final_path = _chapter_audio_path(layout, chapter)
        subtitle_path = final_path.with_suffix(".srt")
        manifest_path = layout.manifests / f"{chapter.chapter_id}.audio.json"
        if resume and final_path.exists() and manifest_path.exists():
            _progress(progress, f"using cached chapter audio: {chapter.chapter_id}")
            manifest = read_model(manifest_path, ChapterAudioManifest)
            if generate_srt and not subtitle_path.exists():
                catalog = self._load_voice_catalog(layout)
                subtitle_manifest = self._write_chapter_subtitles(
                    layout, chapter, plan, catalog, progress
                )
                manifest = manifest.model_copy(
                    update={"subtitle_path": subtitle_manifest.subtitle_path}
                )
                write_model(manifest_path, manifest)
            return manifest

        complete_clips = [
            clip
            for clip in plan.clips
            if clip.status == RenderStatus.COMPLETE or Path(clip.output_path).exists()
        ]
        if len(complete_clips) != len(plan.clips):
            missing = [
                clip.clip_id
                for clip in plan.clips
                if clip.status != RenderStatus.COMPLETE and not Path(clip.output_path).exists()
            ]
            raise RuntimeError(f"cannot stitch chapter; clips are incomplete: {missing}")

        clip_paths = [Path(clip.output_path) for clip in complete_clips]
        _progress(progress, f"stitching chapter audio: {chapter.chapter_id}")
        with _timed_step(progress, f"chapter stitch {chapter.chapter_id}"):
            if len(clip_paths) == 1:
                copy_single_clip_as_chapter(clip_paths[0], final_path)
            else:
                stitch_mp3(clip_paths, final_path)

        subtitle_manifest = None
        if generate_srt:
            catalog = self._load_voice_catalog(layout)
            subtitle_manifest = self._write_chapter_subtitles(
                layout, chapter, plan, catalog, progress
            )

        manifest = ChapterAudioManifest(
            chapter_id=chapter.chapter_id,
            title=chapter.title,
            clip_paths=[str(path) for path in clip_paths],
            final_audio_path=str(final_path),
            subtitle_path=subtitle_manifest.subtitle_path if subtitle_manifest else None,
        )
        write_model(manifest_path, manifest)
        return manifest

    def _write_chapter_subtitles(
        self,
        layout: OutputLayout,
        chapter: ChapterText,
        plan: RenderPlan,
        catalog: VoiceCatalog,
        progress: Callable[[str], None] | None = None,
    ) -> ChapterSubtitleManifest:
        subtitle_path = _chapter_audio_path(layout, chapter).with_suffix(".srt")
        speaker_names = _speaker_names_from_catalog(catalog)
        manifest = build_chapter_subtitle_manifest(chapter, plan, speaker_names, subtitle_path)
        write_srt(subtitle_path, manifest.cues)
        write_model(layout.manifests / f"{chapter.chapter_id}.subtitles.json", manifest)
        _progress(progress, f"wrote subtitles: {chapter.chapter_id}")
        return manifest


def _progress(progress: Callable[[str], None] | None, message: str) -> None:
    if progress:
        progress(message)


@contextmanager
def _timed_step(
    progress: Callable[[str], None] | None,
    label: str,
) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    except Exception:
        _progress(progress, f"failed {label} after {_format_duration(time.perf_counter() - start)}")
        raise
    else:
        _progress(progress, f"completed {label} in {_format_duration(time.perf_counter() - start)}")


def _format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, remaining_seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {remaining_seconds:.1f}s"
    hours, remaining_minutes = divmod(minutes, 60)
    return f"{int(hours)}h {int(remaining_minutes)}m {remaining_seconds:.1f}s"


def _render_one_clip(tts: DeepInfraMiMoClient, clip: RenderClip) -> RenderClip:
    if not clip.voice_id:
        return clip.model_copy(update={"status": RenderStatus.FAILED, "error": "missing voice_id"})
    tts.synthesize(
        clip.text,
        clip.voice_id,
        Path(clip.output_path),
        style_instruction=clip.style_instruction,
    )
    return clip.model_copy(update={"status": RenderStatus.COMPLETE, "error": None})


def _reload_render_plans(layout: OutputLayout, plans: list[RenderPlan]) -> list[RenderPlan]:
    return [
        read_model(layout.manifests / f"{plan.chapter_id}.render-plan.json", RenderPlan)
        for plan in plans
    ]


def _incomplete_render_clips(plans: list[RenderPlan]) -> list[RenderClip]:
    return [
        clip
        for plan in plans
        for clip in plan.clips
        if clip.status != RenderStatus.COMPLETE or not Path(clip.output_path).exists()
    ]


def _narrator_voice_entry(catalog: VoiceCatalog) -> VoiceEntry:
    for voice in catalog.voices:
        aliases = [voice.speaker_id, voice.display_name, *voice.aliases]
        if any(slugify(alias) == "narrator" for alias in aliases):
            return voice
    raise RuntimeError("book voice catalog does not contain a Narrator voice; rerun voices")


def _speaker_names_from_catalog(catalog: VoiceCatalog) -> dict[str, str]:
    return {voice.speaker_id: voice.display_name for voice in catalog.voices}


def _chapter_audio_path(layout: OutputLayout, chapter: ChapterText) -> Path:
    return layout.audio / f"{chapter.order + 1:03d}-{slugify(chapter.title or chapter.chapter_id)}.mp3"


def _short_error(message: str, limit: int = 500) -> str:
    return message if len(message) <= limit else f"{message[:limit]}..."


def _voice_signature(catalog: VoiceCatalog) -> set[tuple[str, str]]:
    return {(voice.display_name, voice.voice_description) for voice in catalog.voices}


def _cast_signature(cast: BookCast) -> tuple[tuple[str, tuple[str, ...], str], ...]:
    return tuple(
        (character.name, tuple(character.aliases), character.description)
        for character in cast.characters
    )


def _cast_identity(cast: BookCast) -> tuple[tuple[str, tuple[str, ...]], ...]:
    return tuple((character.name, tuple(character.aliases)) for character in cast.characters)


def _segmentation_cast_identity(
    segmentation: SegmentationResult,
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    return tuple((speaker.display_name, tuple(speaker.aliases)) for speaker in segmentation.speakers)


def _load_cast_progress(
    progress_path: Path, chapter_ids: list[str]
) -> CastDiscoveryProgress | None:
    try:
        progress = read_model(progress_path, CastDiscoveryProgress)
    except Exception:
        return None
    if progress.chapter_ids != chapter_ids:
        return None
    return progress
