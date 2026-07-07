from __future__ import annotations

import shutil
import wave
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

from .exceptions import ProviderError


def write_audio_bytes_as_mp3(audio: bytes, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if _is_mp3_bytes(audio):
        output_path.write_bytes(audio)
        return output_path
    if _is_wave_bytes(audio):
        _encode_wave_bytes_to_mp3(audio, output_path)
        return output_path
    raise ProviderError("DeepInfra response audio was neither MP3 nor WAV")


def stitch_mp3(clip_paths: list[Path], output_path: Path) -> Path:
    if not clip_paths:
        raise ValueError("at least one clip is required to stitch chapter audio")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    _validate_clip_paths(clip_paths)
    if all(_is_wave_file(path) for path in clip_paths):
        _encode_wave_clips_to_mp3(clip_paths, output_path)
        return output_path
    if not all(_is_mp3_file(path) for path in clip_paths):
        raise ProviderError("cannot stitch mixed or unknown audio clip formats")

    with output_path.open("wb") as output:
        for index, clip_path in enumerate(clip_paths):
            data = clip_path.read_bytes()
            if index > 0:
                data = _strip_id3v2(data)
            if index < len(clip_paths) - 1:
                data = _strip_id3v1(data)
            output.write(data)
    return output_path


def audio_duration_ms(path: Path) -> int:
    if not path.exists():
        raise ProviderError(f"audio clip is missing: {path}")
    if _is_wave_file(path):
        with wave.open(str(path), "rb") as source:
            frame_rate = source.getframerate()
            if frame_rate <= 0:
                raise ProviderError(f"audio clip has invalid frame rate: {path}")
            return max(1, round(source.getnframes() / frame_rate * 1000))
    if _is_mp3_file(path):
        return _mp3_duration_ms(path)
    raise ProviderError(f"cannot determine audio duration for unsupported file: {path}")


def _validate_clip_paths(clip_paths: list[Path]) -> None:
    for clip_path in clip_paths:
        if not clip_path.exists():
            raise ProviderError(f"rendered clip is missing: {clip_path}")


def _is_wave_file(path: Path) -> bool:
    with path.open("rb") as handle:
        header = handle.read(12)
    return _is_wave_bytes(header)


def _is_mp3_file(path: Path) -> bool:
    with path.open("rb") as handle:
        header = handle.read(3)
    return _is_mp3_bytes(header)


def _is_wave_bytes(data: bytes) -> bool:
    return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"


def _is_mp3_bytes(data: bytes) -> bool:
    return data[:3] == b"ID3" or (len(data) >= 2 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0)


def _mp3_duration_ms(path: Path) -> int:
    try:
        from mutagen import File as mutagen_file
    except ImportError as exc:
        raise RuntimeError(
            "MP3 duration reading requires mutagen. Install with: pip install -e ."
        ) from exc
    try:
        audio = mutagen_file(path)
    except Exception as exc:  # pragma: no cover - mutagen uses broad parser exceptions
        raise ProviderError(f"could not read MP3 duration for {path}: {exc}") from exc
    length = getattr(getattr(audio, "info", None), "length", None)
    if length is None or length <= 0:
        raise ProviderError(f"could not read MP3 duration for {path}")
    return max(1, round(length * 1000))


def _encode_wave_clips_to_mp3(clip_paths: list[Path], output_path: Path) -> None:
    try:
        import lameenc
    except ImportError as exc:
        raise RuntimeError("MP3 encoding requires lameenc. Install with: pip install -e .") from exc

    encoder = None
    params: tuple[int, int, int] | None = None
    with output_path.open("wb") as output:
        for clip_path in clip_paths:
            with wave.open(str(clip_path), "rb") as source:
                encoder, params = _encode_wave_source_to_mp3(source, output, encoder, params, clip_path)
        if encoder is not None:
            output.write(encoder.flush())


def _encode_wave_bytes_to_mp3(audio: bytes, output_path: Path) -> None:
    try:
        import lameenc
    except ImportError as exc:
        raise RuntimeError("MP3 encoding requires lameenc. Install with: pip install -e .") from exc

    encoder = None
    params: tuple[int, int, int] | None = None
    with wave.open(BytesIO(audio), "rb") as source, output_path.open("wb") as output:
        encoder, params = _encode_wave_source_to_mp3(source, output, encoder, params, output_path)
        if encoder is not None:
            output.write(encoder.flush())


def _encode_wave_source_to_mp3(
    source: wave.Wave_read,
    output: BinaryIO,
    encoder,
    params: tuple[int, int, int] | None,
    source_name: Path,
):
    import lameenc

    current = (source.getnchannels(), source.getsampwidth(), source.getframerate())
    if source.getcomptype() != "NONE" or source.getsampwidth() != 2:
        raise ProviderError(f"unsupported WAV clip format: {source_name}")
    if encoder is None:
        params = current
        encoder = lameenc.Encoder()
        encoder.set_bit_rate(128)
        encoder.set_in_sample_rate(source.getframerate())
        encoder.set_channels(source.getnchannels())
        encoder.set_quality(2)
    elif current != params:
        raise ProviderError(f"WAV clip format does not match chapter: {source_name}")

    while True:
        frames = source.readframes(1152 * 16)
        if not frames:
            break
        output.write(encoder.encode(frames))
    return encoder, params


def _strip_id3v2(data: bytes) -> bytes:
    if len(data) < 10 or data[:3] != b"ID3":
        return data
    tag_size = (
        ((data[6] & 0x7F) << 21)
        | ((data[7] & 0x7F) << 14)
        | ((data[8] & 0x7F) << 7)
        | (data[9] & 0x7F)
    )
    audio_start = 10 + tag_size
    return data[audio_start:] if audio_start < len(data) else b""


def _strip_id3v1(data: bytes) -> bytes:
    if len(data) >= 128 and data[-128:-125] == b"TAG":
        return data[:-128]
    return data


def copy_single_clip_as_chapter(clip_path: Path, output_path: Path) -> Path:
    if not clip_path.exists():
        raise ProviderError(f"rendered clip is missing: {clip_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if _is_wave_file(clip_path):
        _encode_wave_clips_to_mp3([clip_path], output_path)
        return output_path
    shutil.copyfile(clip_path, output_path)
    return output_path
