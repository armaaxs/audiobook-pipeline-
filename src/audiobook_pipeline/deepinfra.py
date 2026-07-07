from __future__ import annotations

import base64
import os
import time
from pathlib import Path
from typing import Any

import requests

from .audio import write_audio_bytes_as_mp3
from .config import DEFAULT_DEEPINFRA_VOICE_CLONE_MODEL, DEFAULT_DEEPINFRA_VOICE_DESIGN_MODEL
from .exceptions import ProviderError


DEEPINFRA_BASE_URL = "https://api.deepinfra.com/v1/inference"
DEEPINFRA_VOICE_ADD_URL = "https://api.deepinfra.com/v1/voices/add"
RETRY_STATUS_CODES = {408, 409, 425, 429, 500, 502, 503, 504}
VOICE_REFERENCE_SAMPLE_TEXT = (
    "Tonight, the room is quiet, but I can still feel the storm outside. "
    "At first I speak calmly, almost amused. Then fear rises in my chest, "
    "and I whisper, no, not yet. A moment later I laugh softly, because hope returns. "
    "I grow firm, then tender. Sorrow, wonder, anger, and relief can all live inside "
    "one steady human voice."
)


class DeepInfraMiMoClient:
    def __init__(
        self,
        token: str | None = None,
        voice_design_model: str = DEFAULT_DEEPINFRA_VOICE_DESIGN_MODEL,
        voice_clone_model: str = DEFAULT_DEEPINFRA_VOICE_CLONE_MODEL,
        max_retries: int = 4,
    ) -> None:
        self.token = token or os.environ.get("DEEPINFRA_TOKEN")
        self.voice_design_model = voice_design_model
        self.voice_clone_model = voice_clone_model
        self.max_retries = max_retries
        if not self.token:
            raise ProviderError("DEEPINFRA_TOKEN is required for voice design, cloning, and TTS")

    def generate_voice_sample(self, description: str, output_path: Path) -> Path:
        payload = {
            "text": VOICE_REFERENCE_SAMPLE_TEXT,
            "voice": description,
            "output_format": "wav",
        }
        audio = self._post_audio(f"{DEEPINFRA_BASE_URL}/{self.voice_design_model}", payload)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(audio)
        return output_path

    def upload_custom_voice(self, speaker_id: str, sample_path: Path) -> str:
        with sample_path.open("rb") as handle:
            response = None
            for attempt in range(self.max_retries + 1):
                handle.seek(0)
                try:
                    response = requests.post(
                        DEEPINFRA_VOICE_ADD_URL,
                        headers={"Authorization": f"Bearer {self.token}"},
                        files={"files": (sample_path.name, handle, "audio/wav")},
                        data={"name": speaker_id, "description": f"Audiobook voice for {speaker_id}"},
                        timeout=180,
                    )
                except requests.RequestException as exc:
                    if attempt >= self.max_retries:
                        raise ProviderError(f"DeepInfra voice upload failed: {exc}") from exc
                    _sleep_before_retry(attempt)
                    continue
                if response.status_code not in RETRY_STATUS_CODES or attempt >= self.max_retries:
                    break
                _sleep_before_retry(attempt)
        if response is None:
            raise ProviderError("DeepInfra voice upload failed without a response")
        if response.status_code >= 400:
            raise ProviderError(f"DeepInfra voice upload failed: {response.status_code} {response.text}")
        payload = response.json()
        voice_id = payload.get("voice_id") or payload.get("id")
        if not voice_id:
            raise ProviderError("DeepInfra voice upload response did not include voice_id")
        return str(voice_id)

    def synthesize(
        self,
        text: str,
        voice_id: str,
        output_path: Path,
        style_instruction: str | None = None,
    ) -> Path:
        payload = {"text": text, "voice": voice_id, "output_format": "mp3"}
        if style_instruction and style_instruction.strip():
            payload["style_instruction"] = style_instruction.strip()
        audio = self._post_audio(f"{DEEPINFRA_BASE_URL}/{self.voice_clone_model}", payload)
        return write_audio_bytes_as_mp3(audio, output_path)

    def _post_audio(self, url: str, payload: dict[str, Any]) -> bytes:
        response = None
        for attempt in range(self.max_retries + 1):
            try:
                response = requests.post(
                    url,
                    headers={
                        "Authorization": f"Bearer {self.token}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=180,
                )
            except requests.RequestException as exc:
                if attempt >= self.max_retries:
                    raise ProviderError(f"DeepInfra request failed: {exc}") from exc
                _sleep_before_retry(attempt)
                continue
            if response.status_code not in RETRY_STATUS_CODES or attempt >= self.max_retries:
                break
            _sleep_before_retry(attempt)
        if response is None:
            raise ProviderError("DeepInfra request failed without a response")
        if response.status_code >= 400:
            raise ProviderError(f"DeepInfra request failed: {response.status_code} {response.text}")

        content_type = response.headers.get("content-type", "")
        if content_type.startswith("audio/"):
            return response.content

        payload = response.json()
        audio = payload.get("audio") or payload.get("output")
        if isinstance(audio, str):
            if audio.startswith("data:"):
                audio = audio.split(",", 1)[1]
            return base64.b64decode(audio)
        raise ProviderError("DeepInfra response did not contain audio bytes")


def _sleep_before_retry(attempt: int) -> None:
    time.sleep(min(2**attempt, 8))
