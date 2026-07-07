from pathlib import Path
import wave

import pytest

from audiobook_pipeline import pipeline as pipeline_module
from audiobook_pipeline.atoms import atomize_chapter
from audiobook_pipeline.config import OutputLayout, PipelineConfig
from audiobook_pipeline.json_io import read_model, write_model
from audiobook_pipeline.models import (
    AtomAssignment,
    AtomAssignmentResult,
    AtomKind,
    BookCast,
    BookManifest,
    CastCharacter,
    CastDiscoveryProgress,
    ChapterAtoms,
    ChapterSubtitleManifest,
    ChapterText,
    IntroAudioManifest,
    RenderClip,
    RenderPlan,
    RenderStatus,
    Segment,
    SegmentKind,
    SegmentStyleInstruction,
    SegmentStyleResult,
    SegmentationResult,
    SectionClassification,
    SectionManifest,
    Speaker,
    TextAtom,
    VoiceCatalog,
    VoiceEntry,
)
from audiobook_pipeline.pipeline import AudiobookPipeline
from audiobook_pipeline.text import split_for_tts


class FakeTTS:
    calls = 0

    def synthesize(
        self,
        text: str,
        voice_id: str,
        output_path: Path,
        style_instruction: str | None = None,
    ) -> Path:
        self.calls += 1
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"audio")
        return output_path


class FailOnceTTS:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.failures_remaining = 1

    def synthesize(
        self,
        text: str,
        voice_id: str,
        output_path: Path,
        style_instruction: str | None = None,
    ) -> Path:
        self.calls.append(text)
        if text == "Retry me." and self.failures_remaining:
            self.failures_remaining -= 1
            raise RuntimeError("transient provider failure")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"audio")
        return output_path


class IntroFakeTTS:
    calls: list[tuple[str, str, str | None]] = []

    def __init__(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
        self.args = args
        self.kwargs = kwargs

    def synthesize(
        self,
        text: str,
        voice_id: str,
        output_path: Path,
        style_instruction: str | None = None,
    ) -> Path:
        self.calls.append((text, voice_id, style_instruction))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"intro")
        return output_path


class VoicePrepFakeTTS:
    def __init__(self) -> None:
        self.generated: list[str] = []
        self.uploaded: list[str] = []

    def generate_voice_sample(self, description: str, output_path: Path) -> Path:
        self.generated.append(output_path.name)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(description.encode())
        return output_path

    def upload_custom_voice(self, speaker_id: str, sample_path: Path) -> str:
        assert sample_path.exists()
        self.uploaded.append(speaker_id)
        return f"voice-{speaker_id}"


def calm_styles(segmentation: SegmentationResult) -> SegmentStyleResult:
    return SegmentStyleResult(
        segment_styles=[
            SegmentStyleInstruction(
                segment_id=segment.segment_id,
                style_instruction="Calm natural audiobook delivery.",
            )
            for segment in segmentation.segments
        ]
    )


class AssignmentSegmenter:
    def assign_chapter(self, chapter, atoms, cast) -> AtomAssignmentResult:  # noqa: ANN001
        return AtomAssignmentResult(
            assignments=[
                AtomAssignment(atom_id=atom.atom_id, speaker="Narrator")
                for atom in atoms.atoms
            ]
        )

    def style_segments(self, chapter, segmentation):  # noqa: ANN001
        return calm_styles(segmentation)


class RepairingAssignmentSegmenter:
    def assign_chapter(self, chapter, atoms, cast) -> AtomAssignmentResult:  # noqa: ANN001
        return AtomAssignmentResult(
            assignments=[
                AtomAssignment(atom_id=atom.atom_id, speaker="M. Krempe")
                for atom in atoms.atoms
            ]
        )

    def style_segments(self, chapter, segmentation):  # noqa: ANN001
        return calm_styles(segmentation)

    def repair_cast_for_assignment(self, chapter, atoms, cast, missing_speakers):  # noqa: ANN001
        return BookCast(
            characters=[
                *cast.characters,
                CastCharacter(
                    name="M. Krempe",
                    aliases=["Krempe", "Professor Krempe"],
                    description="Older German-Swiss male voice, blunt and nasal.",
                ),
            ]
        )


def _test_chapter(index: int) -> ChapterText:
    return ChapterText(
        chapter_id=f"chapter-{index}",
        order=index - 1,
        title=f"Chapter {index}",
        text=f"Chapter {index} text.",
        source_href=f"chapter-{index}.xhtml",
        source_word_count=3,
    )


def _write_wav(path: Path, frames: bytes = b"\x00\x00" * 2400) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(24000)
        output.writeframes(frames)


def test_cast_stage_writes_generated_and_verified_cast(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    generated = BookCast(
        characters=[
            CastCharacter(
                name="Narrator",
                aliases=[],
                description="Warm, clear narrator voice.",
            ),
            CastCharacter(
                name="Bad Alias Holder",
                aliases=["Wrong Alias"],
                description="Adult voice.",
            ),
        ]
    )
    verified = BookCast(
        characters=[
            generated.characters[0],
            CastCharacter(
                name="Corrected Speaker",
                aliases=["Wrong Alias"],
                description="Adult voice.",
            ),
        ]
    )

    class FakeSegmenter:
        def __init__(self, *args, **kwargs):  # noqa: ANN002, ANN003
            self.model = kwargs["model"]

        def discover_cast(self, chapters):  # noqa: ANN001
            assert chapters
            return generated

        def discover_cast_chapter(self, chapter, current_cast, index, total):  # noqa: ANN001
            assert chapter
            return generated

        def verify_cast(self, cast):  # noqa: ANN001
            assert cast == generated
            assert self.model == "deepseek/deepseek-v4-pro"
            return verified

    monkeypatch.setattr(pipeline_module, "OpenRouterSegmenter", FakeSegmenter)
    layout = OutputLayout(tmp_path)
    layout.ensure()
    chapter = ChapterText(
        chapter_id="chapter-1",
        order=0,
        title="Chapter 1",
        text="The story begins.",
        source_href="chapter-1.xhtml",
        source_word_count=3,
    )

    result = AudiobookPipeline(PipelineConfig())._get_or_create_cast(  # noqa: SLF001
        layout=layout,
        chapters=[chapter],
        resume=False,
        stream_output=False,
    )

    assert result == verified
    assert read_model(layout.manifests / "book.cast.generated.json", BookCast) == generated
    assert read_model(layout.manifests / "book.cast.json", BookCast) == verified


def test_cast_discovery_checkpoints_before_late_failure(
    tmp_path: Path, monkeypatch
) -> None:  # noqa: ANN001
    calls: list[str] = []

    class FailingSegmenter:
        def __init__(self, *args, **kwargs):  # noqa: ANN002, ANN003
            self.model = kwargs["model"]

        def discover_cast_chapter(self, chapter, current_cast, index, total):  # noqa: ANN001
            calls.append(chapter.chapter_id)
            if chapter.chapter_id == "chapter-3":
                raise RuntimeError("provider failed")
            return BookCast(
                characters=[
                    *current_cast.characters,
                    CastCharacter(
                        name=f"Speaker {index}",
                        aliases=[],
                        description="Adult voice.",
                    ),
                ]
            )

        def verify_cast(self, cast):  # noqa: ANN001
            return cast

    monkeypatch.setattr(pipeline_module, "OpenRouterSegmenter", FailingSegmenter)
    layout = OutputLayout(tmp_path)
    layout.ensure()
    chapters = [_test_chapter(index) for index in range(1, 4)]

    with pytest.raises(RuntimeError, match="provider failed"):
        AudiobookPipeline(PipelineConfig())._get_or_create_cast(  # noqa: SLF001
            layout=layout,
            chapters=chapters,
            resume=True,
            stream_output=False,
        )

    generated = read_model(layout.manifests / "book.cast.generated.json", BookCast)
    progress = read_model(layout.manifests / "book.cast.progress.json", CastDiscoveryProgress)

    assert calls == ["chapter-1", "chapter-2", "chapter-3"]
    assert [character.name for character in generated.characters] == [
        "Narrator",
        "Speaker 1",
        "Speaker 2",
    ]
    assert progress.completed_chapter_ids == ["chapter-1", "chapter-2"]


def test_cast_discovery_resumes_from_first_unfinished_chapter(
    tmp_path: Path, monkeypatch
) -> None:  # noqa: ANN001
    calls: list[str] = []

    class ResumingSegmenter:
        def __init__(self, *args, **kwargs):  # noqa: ANN002, ANN003
            self.model = kwargs["model"]

        def discover_cast_chapter(self, chapter, current_cast, index, total):  # noqa: ANN001
            calls.append(chapter.chapter_id)
            return BookCast(
                characters=[
                    *current_cast.characters,
                    CastCharacter(
                        name=f"Speaker {index}",
                        aliases=[],
                        description="Adult voice.",
                    ),
                ]
            )

        def verify_cast(self, cast):  # noqa: ANN001
            return cast

    monkeypatch.setattr(pipeline_module, "OpenRouterSegmenter", ResumingSegmenter)
    layout = OutputLayout(tmp_path)
    layout.ensure()
    chapters = [_test_chapter(index) for index in range(1, 4)]
    write_model(
        layout.manifests / "book.cast.generated.json",
        BookCast(
            characters=[
                CastCharacter(
                    name="Narrator",
                    aliases=[],
                    description="Warm, clear narrator voice.",
                ),
                CastCharacter(name="Speaker 1", aliases=[], description="Adult voice."),
                CastCharacter(name="Speaker 2", aliases=[], description="Adult voice."),
            ]
        ),
    )
    write_model(
        layout.manifests / "book.cast.progress.json",
        CastDiscoveryProgress(
            chapter_ids=[chapter.chapter_id for chapter in chapters],
            completed_chapter_ids=["chapter-1", "chapter-2"],
        ),
    )

    result = AudiobookPipeline(PipelineConfig())._get_or_create_cast(  # noqa: SLF001
        layout=layout,
        chapters=chapters,
        resume=True,
        stream_output=False,
    )

    assert calls == ["chapter-3"]
    assert [character.name for character in result.characters] == [
        "Narrator",
        "Speaker 1",
        "Speaker 2",
        "Speaker 3",
    ]
    assert read_model(
        layout.manifests / "book.cast.progress.json", CastDiscoveryProgress
    ).completed_chapter_ids == ["chapter-1", "chapter-2", "chapter-3"]


def test_render_skips_existing_clips(tmp_path: Path) -> None:
    clip_path = tmp_path / "clips" / "chapter-1-00000.mp3"
    clip_path.parent.mkdir()
    clip_path.write_bytes(b"existing")
    plan = RenderPlan(
        chapter_id="chapter-1",
        clips=[
            RenderClip(
                clip_id="chapter-1-00000",
                chapter_id="chapter-1",
                segment_id="s1",
                order=0,
                speaker_id="narrator",
                voice_id="voice-1",
                text="The story begins.",
                output_path=str(clip_path),
            )
        ],
    )

    updated = AudiobookPipeline(PipelineConfig())._render_clips(  # noqa: SLF001
        layout=type(
            "Layout",
            (),
            {"manifests": tmp_path / "manifests"},
        )(),
        tts=FakeTTS(),
        plan=plan,
        resume=True,
    )

    assert updated.clips[0].status == RenderStatus.COMPLETE


def test_render_plans_writes_multiple_chapter_manifests(tmp_path: Path) -> None:
    manifests = tmp_path / "manifests"
    layout = type("Layout", (), {"manifests": manifests})()
    plans = [
        RenderPlan(
            chapter_id="chapter-1",
            clips=[
                RenderClip(
                    clip_id="chapter-1-00000",
                    chapter_id="chapter-1",
                    segment_id="s1",
                    order=0,
                    speaker_id="narrator",
                    voice_id="voice-1",
                    text="First.",
                    output_path=str(tmp_path / "clips" / "chapter-1.mp3"),
                )
            ],
        ),
        RenderPlan(
            chapter_id="chapter-2",
            clips=[
                RenderClip(
                    clip_id="chapter-2-00000",
                    chapter_id="chapter-2",
                    segment_id="s1",
                    order=0,
                    speaker_id="narrator",
                    voice_id="voice-1",
                    text="Second.",
                    output_path=str(tmp_path / "clips" / "chapter-2.mp3"),
                )
            ],
        ),
    ]

    updated = AudiobookPipeline(PipelineConfig(tts_workers=2))._render_plans(  # noqa: SLF001
        layout=layout,
        tts=FakeTTS(),
        plans=plans,
        resume=True,
    )

    assert [plan.clips[0].status for plan in updated] == [
        RenderStatus.COMPLETE,
        RenderStatus.COMPLETE,
    ]
    assert (manifests / "chapter-1.render-plan.json").exists()
    assert (manifests / "chapter-2.render-plan.json").exists()


def test_repeat_until_complete_retries_failed_clips_after_full_pass(tmp_path: Path) -> None:
    manifests = tmp_path / "manifests"
    layout = type("Layout", (), {"manifests": manifests})()
    plan = RenderPlan(
        chapter_id="chapter-1",
        clips=[
            RenderClip(
                clip_id="chapter-1-00000",
                chapter_id="chapter-1",
                segment_id="s1",
                order=0,
                speaker_id="narrator",
                voice_id="voice-1",
                text="Retry me.",
                output_path=str(tmp_path / "clips" / "retry.mp3"),
            ),
            RenderClip(
                clip_id="chapter-1-00001",
                chapter_id="chapter-1",
                segment_id="s2",
                order=1,
                speaker_id="narrator",
                voice_id="voice-1",
                text="Render once.",
                output_path=str(tmp_path / "clips" / "once.mp3"),
            ),
        ],
    )
    progress: list[str] = []
    tts = FailOnceTTS()

    updated = AudiobookPipeline(PipelineConfig(tts_workers=1))._render_plans_until_complete(  # noqa: SLF001
        layout=layout,
        tts=tts,
        plans=[plan],
        resume=True,
        repeat_until_complete=True,
        progress=progress.append,
    )

    assert [clip.status for clip in updated[0].clips] == [
        RenderStatus.COMPLETE,
        RenderStatus.COMPLETE,
    ]
    assert tts.calls == ["Retry me.", "Render once.", "Retry me."]
    assert any("render pass 1 ended with 1 incomplete clip(s)" in line for line in progress)
    assert "starting render pass 2" in progress


def test_intro_uses_narrator_clone_and_writes_manifest(
    tmp_path: Path, monkeypatch
) -> None:  # noqa: ANN001
    IntroFakeTTS.calls = []
    monkeypatch.setattr(pipeline_module, "DeepInfraMiMoClient", IntroFakeTTS)
    layout = OutputLayout(tmp_path)
    layout.ensure()
    write_model(
        layout.manifests / "book.json",
        BookManifest(
            source_path="gatsby.epub",
            source_sha256="abc",
            title="The Great Gatsby",
            author="F. Scott Fitzgerald",
            sections=[],
            chapter_ids=[],
        ),
    )
    write_model(
        layout.manifests / "book.voices.json",
        VoiceCatalog(
            voices=[
                VoiceEntry(
                    speaker_id="narrator",
                    display_name="Narrator",
                    aliases=["Narrator"],
                    voice_description="Warm narrator voice.",
                    deepinfra_voice_id="voice-narrator",
                )
            ]
        ),
    )

    manifest = AudiobookPipeline(PipelineConfig()).intro(
        tmp_path,
        description="A tragedy of wealth, longing, and illusion.",
        progress=[].append,
    )

    assert manifest.audio_path == str(layout.audio / "000-intro.mp3")
    assert (layout.audio / "000-intro.mp3").read_bytes() == b"intro"
    assert IntroFakeTTS.calls == [
        (
            "You are listening to The Great Gatsby, by F. Scott Fitzgerald.\n"
            "A tragedy of wealth, longing, and illusion.\n"
            "A Mimesa Exclusive.\n"
            "Let the story begin.",
            "voice-narrator",
            "Warm, polished cinematic audiobook opening; clear, inviting, and restrained.",
        )
    ]
    saved = read_model(layout.manifests / "intro.audio.json", IntroAudioManifest)
    assert saved.text == manifest.text
    assert saved.voice_id == "voice-narrator"


def _write_stitch_fixture(tmp_path: Path) -> OutputLayout:
    layout = OutputLayout(tmp_path)
    layout.ensure()
    chapter = ChapterText(
        chapter_id="chapter-1",
        order=0,
        title="Chapter One",
        text="The story begins. Old sport.",
        source_href="chapter-1.xhtml",
        source_word_count=5,
    )
    write_model(
        layout.manifests / "book.json",
        BookManifest(
            source_path="book.epub",
            source_sha256="abc",
            sections=[
                SectionManifest(
                    section_id="chapter-1",
                    href="chapter-1.xhtml",
                    title="Chapter One",
                    order=0,
                    classification=SectionClassification.STORY,
                    word_count=5,
                )
            ],
            chapter_ids=["chapter-1"],
        ),
    )
    write_model(layout.chapters / "chapter-1.json", chapter)
    write_model(
        layout.manifests / "book.voices.json",
        VoiceCatalog(
            voices=[
                VoiceEntry(
                    speaker_id="narrator",
                    display_name="Narrator",
                    aliases=["Narrator"],
                    voice_description="Warm narrator voice.",
                    deepinfra_voice_id="voice-narrator",
                ),
                VoiceEntry(
                    speaker_id="gatsby",
                    display_name="Jay Gatsby",
                    aliases=["Gatsby"],
                    voice_description="Smooth tenor voice.",
                    deepinfra_voice_id="voice-gatsby",
                ),
            ]
        ),
    )
    first_clip = layout.clips / "chapter-1-00000.wav"
    second_clip = layout.clips / "chapter-1-00001.wav"
    _write_wav(first_clip)
    _write_wav(second_clip)
    write_model(
        layout.manifests / "chapter-1.render-plan.json",
        RenderPlan(
            chapter_id="chapter-1",
            clips=[
                RenderClip(
                    clip_id="chapter-1-00000",
                    chapter_id="chapter-1",
                    segment_id="s1",
                    order=0,
                    speaker_id="narrator",
                    voice_id="voice-narrator",
                    text="The story begins.",
                    output_path=str(first_clip),
                    status=RenderStatus.COMPLETE,
                ),
                RenderClip(
                    clip_id="chapter-1-00001",
                    chapter_id="chapter-1",
                    segment_id="s2",
                    order=1,
                    speaker_id="gatsby",
                    voice_id="voice-gatsby",
                    text="Old sport.",
                    output_path=str(second_clip),
                    status=RenderStatus.COMPLETE,
                ),
            ],
        ),
    )
    return layout


def test_stitch_writes_chapter_srt_and_subtitle_manifest(tmp_path: Path) -> None:
    layout = _write_stitch_fixture(tmp_path)

    manifests = AudiobookPipeline(PipelineConfig()).stitch(tmp_path)

    assert len(manifests) == 1
    assert manifests[0].subtitle_path == str(layout.audio / "001-chapter-one.srt")
    assert (layout.audio / "001-chapter-one.mp3").exists()
    assert (layout.audio / "001-chapter-one.srt").read_text(encoding="utf-8") == (
        "1\n"
        "00:00:00,000 --> 00:00:00,200\n"
        "Narrator: The story begins.\n"
        "Jay Gatsby: Old sport.\n"
    )
    subtitle_manifest = read_model(
        layout.manifests / "chapter-1.subtitles.json",
        ChapterSubtitleManifest,
    )
    assert subtitle_manifest.cues[0].start_ms == 0
    assert subtitle_manifest.cues[0].end_ms == 200


def test_stitch_accepts_existing_clip_files_with_stale_pending_status(tmp_path: Path) -> None:
    layout = _write_stitch_fixture(tmp_path)
    plan_path = layout.manifests / "chapter-1.render-plan.json"
    plan = read_model(plan_path, RenderPlan)
    write_model(
        plan_path,
        plan.model_copy(
            update={
                "clips": [
                    clip.model_copy(update={"status": RenderStatus.PENDING})
                    for clip in plan.clips
                ]
            }
        ),
    )

    manifests = AudiobookPipeline(PipelineConfig()).stitch(tmp_path)

    assert manifests[0].subtitle_path == str(layout.audio / "001-chapter-one.srt")
    assert (layout.audio / "001-chapter-one.mp3").exists()
    assert (layout.audio / "001-chapter-one.srt").exists()


def test_cached_stitch_regenerates_missing_srt_without_restitching(tmp_path: Path) -> None:
    layout = _write_stitch_fixture(tmp_path)
    pipeline = AudiobookPipeline(PipelineConfig())
    pipeline.stitch(tmp_path)
    audio_path = layout.audio / "001-chapter-one.mp3"
    srt_path = layout.audio / "001-chapter-one.srt"
    audio_path.write_bytes(b"cached-audio")
    srt_path.unlink()

    pipeline.stitch(tmp_path, resume=True)

    assert audio_path.read_bytes() == b"cached-audio"
    assert srt_path.exists()


def test_stitch_can_skip_srt_generation(tmp_path: Path) -> None:
    layout = _write_stitch_fixture(tmp_path)

    manifests = AudiobookPipeline(PipelineConfig()).stitch(tmp_path, generate_srt=False)

    assert manifests[0].subtitle_path is None
    assert not (layout.audio / "001-chapter-one.srt").exists()


def test_subtitles_stage_regenerates_srt_from_render_plan(tmp_path: Path) -> None:
    layout = _write_stitch_fixture(tmp_path)

    manifests = AudiobookPipeline(PipelineConfig()).subtitles(tmp_path)

    assert len(manifests) == 1
    assert manifests[0].subtitle_path == str(layout.audio / "001-chapter-one.srt")
    assert (layout.audio / "001-chapter-one.srt").exists()


def test_render_plan_carries_segment_style_instruction(tmp_path: Path) -> None:
    layout = type(
        "Layout",
        (),
        {"manifests": tmp_path / "manifests", "clips": tmp_path / "clips"},
    )()
    layout.manifests.mkdir()
    segmentation = SegmentationResult(
        chapter_id="chapter-1",
        narrator_speaker_id="narrator",
        speakers=[
            Speaker(
                speaker_id="narrator",
                display_name="Narrator",
                aliases=[],
                is_narrator=True,
                voice_description="Warm, clear narrator voice.",
            )
        ],
        segments=[
            Segment(
                segment_id="s00000",
                order=0,
                speaker_id="narrator",
                kind=SegmentKind.NARRATION,
                text="The story begins.",
                style_instruction="Slow, ominous literary narration.",
            )
        ],
    )
    catalog = VoiceCatalog(
        voices=[
            VoiceEntry(
                speaker_id="narrator",
                display_name="Narrator",
                aliases=[],
                voice_description="Warm, clear narrator voice.",
                deepinfra_voice_id="voice-1",
            )
        ]
    )

    plan = AudiobookPipeline(PipelineConfig())._prepare_render_plan(  # noqa: SLF001
        layout, segmentation, catalog
    )

    assert plan.clips[0].style_instruction == "Slow, ominous literary narration."


def test_prepare_book_voices_uses_configured_workers_and_preserves_order(tmp_path: Path) -> None:
    layout = OutputLayout(tmp_path)
    layout.ensure()
    cast = BookCast(
        characters=[
            CastCharacter(
                name="Narrator",
                aliases=[],
                description="Warm, clear narrator voice.",
            ),
            CastCharacter(
                name="Victor Frankenstein",
                aliases=["Victor"],
                description="Young adult male voice.",
            ),
        ]
    )
    segmentation = SegmentationResult(
        chapter_id="chapter-1",
        narrator_speaker_id="narrator",
        speakers=[
            Speaker(
                speaker_id="narrator",
                display_name="Narrator",
                aliases=[],
                is_narrator=True,
                voice_description="Warm, clear narrator voice.",
            ),
            Speaker(
                speaker_id="victor-frankenstein",
                display_name="Victor Frankenstein",
                aliases=["Victor"],
                voice_description="Young adult male voice.",
            ),
        ],
        segments=[
            Segment(
                segment_id="s00000",
                order=0,
                speaker_id="narrator",
                kind=SegmentKind.NARRATION,
                text="He said,",
            ),
            Segment(
                segment_id="s00001",
                order=1,
                speaker_id="victor-frankenstein",
                kind=SegmentKind.DIALOGUE,
                text='"Hello."',
            ),
        ],
    )
    progress_messages: list[str] = []

    catalog = AudiobookPipeline(PipelineConfig(tts_workers=3))._prepare_book_voices(  # noqa: SLF001
        layout=layout,
        tts=VoicePrepFakeTTS(),
        segmentations=[segmentation],
        resume=True,
        cast=cast,
        progress=progress_messages.append,
    )

    assert [voice.display_name for voice in catalog.voices] == [
        "Narrator",
        "Victor Frankenstein",
    ]
    assert [voice.deepinfra_voice_id for voice in catalog.voices] == [
        "voice-narrator",
        "voice-victor-frankenstein",
    ]
    assert any("with 3 voice worker(s)" in message for message in progress_messages)
    assert any("completed voice sample" in message for message in progress_messages)
    assert any("completed voice clone" in message for message in progress_messages)


def test_duration_formatting_is_human_readable() -> None:
    assert pipeline_module._format_duration(3.21) == "3.2s"  # noqa: SLF001
    assert pipeline_module._format_duration(65.4) == "1m 5.4s"  # noqa: SLF001
    assert pipeline_module._format_duration(3661.2) == "1h 1m 1.2s"  # noqa: SLF001


def test_split_for_tts_keeps_ordered_parts_under_limit() -> None:
    text = "First sentence. Second sentence. Third sentence."

    parts = split_for_tts(text, max_chars=25)

    assert parts == ["First sentence.", "Second sentence.", "Third sentence."]


def test_atom_assignment_segmentation_is_cached(tmp_path: Path) -> None:
    chapter = ChapterText(
        chapter_id="chapter-1",
        order=0,
        title="Chapter 1",
        text="The story begins. This exact chapter text must be preserved.",
        source_href="chapter-1.xhtml",
        source_word_count=10,
    )
    layout = type("Layout", (), {"manifests": tmp_path / "manifests"})()
    layout.manifests.mkdir()
    progress_messages: list[str] = []
    cast = BookCast(
        characters=[
            CastCharacter(
                name="Narrator",
                aliases=[],
                description="Warm, clear narrator voice.",
            )
        ]
    )

    try:
        AudiobookPipeline(PipelineConfig())._segment_chapter(  # noqa: SLF001
            layout=layout,
            segmenter=AssignmentSegmenter(),
            chapter=chapter,
            cast=cast,
            resume=True,
            progress=progress_messages.append,
        )
    except Exception as exc:  # pragma: no cover - keeps failure output direct
        raise AssertionError("atom assignment segmentation should not fail") from exc

    assert (layout.manifests / "chapter-1.atoms.json").exists()
    assert (layout.manifests / "chapter-1.assignments.json").exists()
    assert (layout.manifests / "chapter-1.segmentation.json").exists()
    segmentation = read_model(layout.manifests / "chapter-1.segmentation.json", SegmentationResult)
    assert all(
        segment.style_instruction == "Calm natural audiobook delivery."
        for segment in segmentation.segments
    )
    assert any("completed atomization chapter-1" in message for message in progress_messages)
    assert any("completed atom assignment chapter-1" in message for message in progress_messages)
    assert any("completed segment style chapter-1" in message for message in progress_messages)


def test_cached_segmentation_without_styles_is_rewritten_with_styles(tmp_path: Path) -> None:
    chapter = ChapterText(
        chapter_id="chapter-1",
        order=0,
        title="Chapter 1",
        text="The story begins.",
        source_href="chapter-1.xhtml",
        source_word_count=3,
    )
    layout = type("Layout", (), {"manifests": tmp_path / "manifests"})()
    layout.manifests.mkdir()
    book_cast = BookCast(
        characters=[
            CastCharacter(
                name="Narrator",
                aliases=[],
                description="Warm, clear narrator voice.",
            )
        ]
    )
    assignments = AtomAssignmentResult(
        assignments=[AtomAssignment(atom_id="a00000", speaker="Narrator")]
    )
    write_model(layout.manifests / "chapter-1.assignments.json", assignments)
    old_segmentation = SegmentationResult(
        chapter_id="chapter-1",
        narrator_speaker_id="narrator",
        speakers=[
            Speaker(
                speaker_id="narrator",
                display_name="Narrator",
                aliases=[],
                is_narrator=True,
                voice_description="Warm, clear narrator voice.",
            )
        ],
        segments=[
            Segment(
                segment_id="s00000",
                order=0,
                speaker_id="narrator",
                kind=SegmentKind.NARRATION,
                text="The story begins.",
            )
        ],
    )
    segmentation_path = layout.manifests / "chapter-1.segmentation.json"
    write_model(segmentation_path, old_segmentation)

    result = AudiobookPipeline(PipelineConfig())._segment_chapter(  # noqa: SLF001
        layout=layout,
        segmenter=AssignmentSegmenter(),
        chapter=chapter,
        cast=book_cast,
        resume=True,
    )

    persisted = read_model(segmentation_path, SegmentationResult)
    assert result.segments[0].style_instruction == "Calm natural audiobook delivery."
    assert persisted.segments[0].style_instruction == "Calm natural audiobook delivery."


def test_incomplete_segmentation_reuses_cached_atoms_and_assignments(
    tmp_path: Path, monkeypatch
) -> None:  # noqa: ANN001
    chapter = ChapterText(
        chapter_id="chapter-1",
        order=0,
        title="Chapter 1",
        text="The story begins.",
        source_href="chapter-1.xhtml",
        source_word_count=3,
    )
    layout = type("Layout", (), {"manifests": tmp_path / "manifests"})()
    layout.manifests.mkdir()
    atoms = atomize_chapter(chapter)
    write_model(layout.manifests / "chapter-1.atoms.json", atoms)
    write_model(
        layout.manifests / "chapter-1.assignments.json",
        AtomAssignmentResult(
            assignments=[
                AtomAssignment(atom_id=atom.atom_id, speaker="Narrator")
                for atom in atoms.atoms
            ]
        ),
    )
    book_cast = BookCast(
        characters=[
            CastCharacter(
                name="Narrator",
                aliases=[],
                description="Warm, clear narrator voice.",
            )
        ]
    )

    class CachedOnlySegmenter:
        def assign_chapter(self, chapter, atoms, cast):  # noqa: ANN001
            raise AssertionError("cached assignments should be reused")

        def style_segments(self, chapter, segmentation):  # noqa: ANN001
            return calm_styles(segmentation)

    def fail_atomize(chapter):  # noqa: ANN001
        raise AssertionError("cached atoms should be reused")

    monkeypatch.setattr(pipeline_module, "atomize_chapter", fail_atomize)
    progress_messages: list[str] = []

    result = AudiobookPipeline(PipelineConfig())._segment_chapter(  # noqa: SLF001
        layout=layout,
        segmenter=CachedOnlySegmenter(),
        chapter=chapter,
        cast=book_cast,
        resume=True,
        progress=progress_messages.append,
    )

    assert result.segments[0].text == chapter.text
    assert (layout.manifests / "chapter-1.segmentation.json").exists()
    assert any("using cached atoms chapter-1" in message for message in progress_messages)
    assert any("using cached assignments chapter-1" in message for message in progress_messages)


def test_invalid_cached_assignments_are_deleted_and_regenerated(tmp_path: Path) -> None:
    chapter = ChapterText(
        chapter_id="chapter-1",
        order=0,
        title="Chapter 1",
        text="First part. Second part.",
        source_href="chapter-1.xhtml",
        source_word_count=4,
    )
    layout = type("Layout", (), {"manifests": tmp_path / "manifests"})()
    layout.manifests.mkdir()
    atoms = ChapterAtoms(
        chapter_id=chapter.chapter_id,
        atoms=[
            TextAtom(
                atom_id="a00000",
                order=0,
                text="First part. ",
                kind=AtomKind.NARRATION,
            ),
            TextAtom(
                atom_id="a00001",
                order=1,
                text="Second part.",
                kind=AtomKind.NARRATION,
            ),
        ],
    )
    write_model(layout.manifests / "chapter-1.atoms.json", atoms)
    write_model(
        layout.manifests / "chapter-1.assignments.json",
        AtomAssignmentResult(
            assignments=[AtomAssignment(atom_id="a00000", speaker="Narrator")]
        ),
    )
    book_cast = BookCast(
        characters=[
            CastCharacter(
                name="Narrator",
                aliases=[],
                description="Warm, clear narrator voice.",
            )
        ]
    )

    class RegeneratingSegmenter:
        calls = 0

        def assign_chapter(self, chapter, atoms, cast):  # noqa: ANN001
            self.calls += 1
            return AtomAssignmentResult(
                assignments=[
                    AtomAssignment(atom_id=atom.atom_id, speaker="Narrator")
                    for atom in atoms.atoms
                ]
            )

        def style_segments(self, chapter, segmentation):  # noqa: ANN001
            return calm_styles(segmentation)

    segmenter = RegeneratingSegmenter()
    progress_messages: list[str] = []

    result = AudiobookPipeline(PipelineConfig())._segment_chapter(  # noqa: SLF001
        layout=layout,
        segmenter=segmenter,
        chapter=chapter,
        cast=book_cast,
        resume=True,
        progress=progress_messages.append,
    )

    persisted = read_model(layout.manifests / "chapter-1.assignments.json", AtomAssignmentResult)
    assert segmenter.calls == 1
    assert result.segments[0].text == chapter.text
    assert [assignment.atom_id for assignment in persisted.assignments] == ["a00000", "a00001"]
    assert any("cached assignments invalid; regenerating chapter-1" in message for message in progress_messages)


def test_generated_invalid_assignments_are_not_cached(tmp_path: Path) -> None:
    chapter = ChapterText(
        chapter_id="chapter-1",
        order=0,
        title="Chapter 1",
        text="First part. Second part.",
        source_href="chapter-1.xhtml",
        source_word_count=4,
    )
    layout = type("Layout", (), {"manifests": tmp_path / "manifests"})()
    layout.manifests.mkdir()
    atoms = ChapterAtoms(
        chapter_id=chapter.chapter_id,
        atoms=[
            TextAtom(
                atom_id="a00000",
                order=0,
                text="First part. ",
                kind=AtomKind.NARRATION,
            ),
            TextAtom(
                atom_id="a00001",
                order=1,
                text="Second part.",
                kind=AtomKind.NARRATION,
            ),
        ],
    )
    write_model(layout.manifests / "chapter-1.atoms.json", atoms)
    book_cast = BookCast(
        characters=[
            CastCharacter(
                name="Narrator",
                aliases=[],
                description="Warm, clear narrator voice.",
            )
        ]
    )

    class BadAssignmentSegmenter:
        def assign_chapter(self, chapter, atoms, cast):  # noqa: ANN001
            return AtomAssignmentResult(
                assignments=[AtomAssignment(atom_id="a00000", speaker="Narrator")]
            )

    with pytest.raises(Exception, match="assignments missing atom ids"):
        AudiobookPipeline(PipelineConfig())._segment_chapter(  # noqa: SLF001
            layout=layout,
            segmenter=BadAssignmentSegmenter(),
            chapter=chapter,
            cast=book_cast,
            resume=True,
        )

    assert not (layout.manifests / "chapter-1.assignments.json").exists()
    assert not (layout.manifests / "chapter-1.segmentation.json").exists()


def test_segmentation_repairs_and_persists_missing_cast_speaker(tmp_path: Path) -> None:
    chapter = ChapterText(
        chapter_id="chapter-1",
        order=0,
        title="Chapter 1",
        text='"D--n the fellow!" cried the professor.',
        source_href="chapter-1.xhtml",
        source_word_count=6,
    )
    layout = type("Layout", (), {"manifests": tmp_path / "manifests"})()
    layout.manifests.mkdir()
    cast = BookCast(
        characters=[
            CastCharacter(
                name="Narrator",
                aliases=[],
                description="Warm, clear narrator voice.",
            )
        ]
    )

    result = AudiobookPipeline(PipelineConfig())._segment_chapter(  # noqa: SLF001
        layout=layout,
        segmenter=RepairingAssignmentSegmenter(),
        chapter=chapter,
        cast=cast,
        resume=False,
    )

    persisted_cast = read_model(layout.manifests / "book.cast.json", BookCast)
    assert "M. Krempe" in [character.name for character in persisted_cast.characters]
    assert result.segments[0].speaker_id == "m-krempe"


def test_segmentation_cache_is_stale_when_cast_identity_changes(tmp_path: Path) -> None:
    chapter = ChapterText(
        chapter_id="chapter-1",
        order=0,
        title="Chapter 1",
        text="The story begins.",
        source_href="chapter-1.xhtml",
        source_word_count=3,
    )
    layout = type("Layout", (), {"manifests": tmp_path / "manifests"})()
    layout.manifests.mkdir()
    old_cast = BookCast(
        characters=[
            CastCharacter(
                name="Narrator",
                aliases=[],
                description="Warm, clear narrator voice.",
            )
        ]
    )
    new_cast = BookCast(
        characters=[
            *old_cast.characters,
            CastCharacter(
                name="Victor Frankenstein",
                aliases=["Victor"],
                description="Young adult male voice.",
            ),
        ]
    )
    AudiobookPipeline(PipelineConfig())._segment_chapter(  # noqa: SLF001
        layout=layout,
        segmenter=AssignmentSegmenter(),
        chapter=chapter,
        cast=old_cast,
        resume=False,
    )

    is_valid = AudiobookPipeline(PipelineConfig())._segmentation_cache_valid(  # noqa: SLF001
        layout, chapter, new_cast
    )

    assert is_valid is False


def test_segmentation_cache_survives_cast_description_change(tmp_path: Path) -> None:
    chapter = ChapterText(
        chapter_id="chapter-1",
        order=0,
        title="Chapter 1",
        text="The story begins.",
        source_href="chapter-1.xhtml",
        source_word_count=3,
    )
    layout = type("Layout", (), {"manifests": tmp_path / "manifests"})()
    layout.manifests.mkdir()
    original_cast = BookCast(
        characters=[
            CastCharacter(
                name="Narrator",
                aliases=[],
                description="Warm, clear narrator voice.",
            )
        ]
    )
    updated_description_cast = BookCast(
        characters=[
            CastCharacter(
                name="Narrator",
                aliases=[],
                description="Cooler, slower narrator voice.",
            )
        ]
    )
    AudiobookPipeline(PipelineConfig())._segment_chapter(  # noqa: SLF001
        layout=layout,
        segmenter=AssignmentSegmenter(),
        chapter=chapter,
        cast=original_cast,
        resume=False,
    )

    is_valid = AudiobookPipeline(PipelineConfig())._segmentation_cache_valid(  # noqa: SLF001
        layout, chapter, updated_description_cast
    )

    assert is_valid is True
