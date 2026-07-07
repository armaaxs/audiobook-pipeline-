from pathlib import Path
import wave

import pytest

from audiobook_pipeline.audio import (
    audio_duration_ms,
    copy_single_clip_as_chapter,
    stitch_mp3,
    write_audio_bytes_as_mp3,
)
from audiobook_pipeline.exceptions import ProviderError


def id3v2(payload: bytes) -> bytes:
    size = len(payload)
    header = bytes(
        [
            ord("I"),
            ord("D"),
            ord("3"),
            4,
            0,
            0,
            (size >> 21) & 0x7F,
            (size >> 14) & 0x7F,
            (size >> 7) & 0x7F,
            size & 0x7F,
        ]
    )
    return header + payload


def write_wav(path: Path, frames: bytes = b"\x00\x00" * 2400) -> None:
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(24000)
        output.writeframes(frames)


def is_mp3(path: Path) -> bool:
    header = path.read_bytes()[:3]
    return header == b"ID3" or (len(header) >= 2 and header[0] == 0xFF and header[1] & 0xE0 == 0xE0)


def test_stitch_mp3_encodes_wave_clips_without_ffmpeg(tmp_path: Path) -> None:
    first = tmp_path / "first.mp3"
    second = tmp_path / "second.mp3"
    output = tmp_path / "chapter.mp3"
    write_wav(first)
    write_wav(second)

    stitch_mp3([first, second], output)

    assert is_mp3(output)
    assert output.stat().st_size > 0


def test_stitch_mp3_strips_duplicate_id3_tags_between_clips(tmp_path: Path) -> None:
    first = tmp_path / "first.mp3"
    second = tmp_path / "second.mp3"
    output = tmp_path / "chapter.mp3"
    first.write_bytes(id3v2(b"meta") + b"audio1" + b"TAG" + (b"x" * 125))
    second.write_bytes(id3v2(b"meta") + b"audio2")

    stitch_mp3([first, second], output)

    assert output.read_bytes() == id3v2(b"meta") + b"audio1" + b"audio2"


def test_stitch_mp3_rejects_missing_clip(tmp_path: Path) -> None:
    with pytest.raises(ProviderError, match="rendered clip is missing"):
        stitch_mp3([tmp_path / "missing.mp3"], tmp_path / "chapter.mp3")


def test_copy_single_clip_rejects_missing_clip(tmp_path: Path) -> None:
    with pytest.raises(ProviderError, match="rendered clip is missing"):
        copy_single_clip_as_chapter(tmp_path / "missing.mp3", tmp_path / "chapter.mp3")


def test_copy_single_wave_clip_encodes_mp3(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp3"
    output = tmp_path / "chapter.mp3"
    write_wav(clip)

    copy_single_clip_as_chapter(clip, output)

    assert is_mp3(output)


def test_write_audio_bytes_as_mp3_encodes_wave_payload(tmp_path: Path) -> None:
    clip = tmp_path / "clip.wav"
    output = tmp_path / "clip.mp3"
    write_wav(clip)

    write_audio_bytes_as_mp3(clip.read_bytes(), output)

    assert is_mp3(output)


def test_audio_duration_reads_wave_duration(tmp_path: Path) -> None:
    clip = tmp_path / "clip.wav"
    write_wav(clip)

    assert audio_duration_ms(clip) == 100


def test_audio_duration_reads_encoded_mp3_duration(tmp_path: Path) -> None:
    wav = tmp_path / "clip.wav"
    mp3 = tmp_path / "clip.mp3"
    write_wav(wav)
    write_audio_bytes_as_mp3(wav.read_bytes(), mp3)

    assert audio_duration_ms(mp3) > 0
