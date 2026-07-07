from pathlib import Path

from audiobook_pipeline.cli import _schema_payload, build_parser, resolve_output_dir


def test_resolve_output_dir_defaults_to_output_book_stem() -> None:
    assert resolve_output_dir(Path("books/frankenstein.epub")) == Path("output/frankenstein")


def test_extract_out_is_optional() -> None:
    parser = build_parser()
    args = parser.parse_args(["extract", "frankenstein.epub"])

    assert args.out is None


def test_explicit_output_dir_is_preserved() -> None:
    assert resolve_output_dir(Path("frankenstein.epub"), Path("custom/out")) == Path("custom/out")


def test_run_accepts_tts_workers() -> None:
    parser = build_parser()
    args = parser.parse_args(["run", "frankenstein.epub", "--tts-workers", "12"])

    assert args.tts_workers == 12


def test_cast_verifier_model_is_configurable() -> None:
    parser = build_parser()

    run_args = parser.parse_args(
        ["run", "frankenstein.epub", "--cast-verifier-model", "deepseek/deepseek-v4-pro"]
    )
    cast_args = parser.parse_args(
        ["cast", "frankenstein.epub", "--cast-verifier-model", "deepseek/deepseek-v4-pro"]
    )

    assert run_args.cast_verifier_model == "deepseek/deepseek-v4-pro"
    assert cast_args.cast_verifier_model == "deepseek/deepseek-v4-pro"


def test_stage_commands_use_output_directory() -> None:
    parser = build_parser()

    assert parser.parse_args(["voices", "--out", "output/book"]).out == Path("output/book")
    assert parser.parse_args(["plan-render", "--out", "output/book"]).out == Path("output/book")
    assert parser.parse_args(["intro", "--out", "output/book"]).out == Path("output/book")
    assert parser.parse_args(["subtitles", "--out", "output/book"]).out == Path("output/book")
    assert parser.parse_args(["stitch", "--out", "output/book"]).out == Path("output/book")


def test_render_accepts_tts_workers() -> None:
    parser = build_parser()
    args = parser.parse_args(["render", "--out", "output/book", "--tts-workers", "4"])

    assert args.tts_workers == 4


def test_render_accepts_repeat_until_complete_aliases() -> None:
    parser = build_parser()

    misspelled = parser.parse_args(
        ["render", "--out", "output/book", "--repeat-untill-complete"]
    )
    corrected = parser.parse_args(
        ["render", "--out", "output/book", "--repeat-until-complete"]
    )

    assert misspelled.repeat_until_complete is True
    assert corrected.repeat_until_complete is True


def test_stitch_and_run_accept_no_srt() -> None:
    parser = build_parser()

    stitch_args = parser.parse_args(["stitch", "--out", "output/book", "--no-srt"])
    run_args = parser.parse_args(["run", "book.epub", "--no-srt"])

    assert stitch_args.no_srt is True
    assert run_args.no_srt is True


def test_voices_accepts_tts_workers() -> None:
    parser = build_parser()
    args = parser.parse_args(["voices", "--out", "output/book", "--tts-workers", "3"])

    assert args.tts_workers == 3


def test_schema_styles_is_available() -> None:
    parser = build_parser()
    args = parser.parse_args(["schema", "styles"])

    assert args.name == "styles"
    assert "segment_styles" in _schema_payload("styles")["properties"]


def test_schema_intro_is_available() -> None:
    parser = build_parser()
    args = parser.parse_args(["schema", "intro"])

    assert args.name == "intro"
    assert "audio_path" in _schema_payload("intro")["properties"]


def test_schema_subtitles_is_available() -> None:
    parser = build_parser()
    args = parser.parse_args(["schema", "subtitles"])

    assert args.name == "subtitles"
    assert "cues" in _schema_payload("subtitles")["properties"]
