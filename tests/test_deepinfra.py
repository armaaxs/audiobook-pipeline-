from pathlib import Path

from audiobook_pipeline.deepinfra import DeepInfraMiMoClient, VOICE_REFERENCE_SAMPLE_TEXT


class FakeResponse:
    status_code = 200
    content = b"ID3audio"
    headers = {"content-type": "audio/wav"}

    def json(self):  # noqa: D102
        return {"voice_id": "voice-123"}


class FakeRetryResponse(FakeResponse):
    def __init__(self, status_code: int, text: str = "") -> None:
        self.status_code = status_code
        self.text = text
        self.content = b"ID3audio"
        self.headers = {"content-type": "audio/wav"}


def test_voice_design_uses_deepinfra_voice_field(monkeypatch, tmp_path: Path) -> None:
    captured = {}

    def fake_post(url, headers, json, timeout):  # noqa: ANN001
        captured["json"] = json
        return FakeResponse()

    monkeypatch.setattr("audiobook_pipeline.deepinfra.requests.post", fake_post)

    client = DeepInfraMiMoClient(token="token")
    client.generate_voice_sample("Warm adult female voice.", tmp_path / "sample.wav")

    assert captured["json"]["text"] == VOICE_REFERENCE_SAMPLE_TEXT
    assert len(VOICE_REFERENCE_SAMPLE_TEXT.split()) >= 50
    assert captured["json"]["voice"] == "Warm adult female voice."
    assert captured["json"]["output_format"] == "wav"
    assert "voice_prompt" not in captured["json"]


def test_voice_upload_uses_deepinfra_files_and_description_fields(
    monkeypatch, tmp_path: Path
) -> None:
    captured = {}
    sample_path = tmp_path / "sample.wav"
    sample_path.write_bytes(b"audio")

    def fake_post(url, headers, files, data, timeout):  # noqa: ANN001
        captured["files"] = files
        captured["data"] = data
        return FakeResponse()

    monkeypatch.setattr("audiobook_pipeline.deepinfra.requests.post", fake_post)

    client = DeepInfraMiMoClient(token="token")
    voice_id = client.upload_custom_voice("narrator", sample_path)

    assert voice_id == "voice-123"
    assert "files" in captured["files"]
    assert captured["data"]["name"] == "narrator"
    assert captured["data"]["description"] == "Audiobook voice for narrator"


def test_synthesize_uses_deepinfra_voice_field(monkeypatch, tmp_path: Path) -> None:
    captured = {}

    def fake_post(url, headers, json, timeout):  # noqa: ANN001
        captured["json"] = json
        return FakeResponse()

    monkeypatch.setattr("audiobook_pipeline.deepinfra.requests.post", fake_post)

    client = DeepInfraMiMoClient(token="token")
    client.synthesize("Hello.", "voice-123", tmp_path / "clip.mp3")

    assert captured["json"] == {
        "text": "Hello.",
        "voice": "voice-123",
        "output_format": "mp3",
    }


def test_synthesize_sends_style_instruction_when_present(monkeypatch, tmp_path: Path) -> None:
    captured = {}

    def fake_post(url, headers, json, timeout):  # noqa: ANN001
        captured["json"] = json
        return FakeResponse()

    monkeypatch.setattr("audiobook_pipeline.deepinfra.requests.post", fake_post)

    client = DeepInfraMiMoClient(token="token")
    client.synthesize(
        "Hello.",
        "voice-123",
        tmp_path / "clip.mp3",
        style_instruction="  Whisper with restrained fear.  ",
    )

    assert captured["json"] == {
        "text": "Hello.",
        "voice": "voice-123",
        "output_format": "mp3",
        "style_instruction": "Whisper with restrained fear.",
    }


def test_synthesize_retries_transient_deepinfra_failures(monkeypatch, tmp_path: Path) -> None:
    responses = [FakeRetryResponse(429, "rate limited"), FakeRetryResponse(200)]

    def fake_post(url, headers, json, timeout):  # noqa: ANN001
        return responses.pop(0)

    monkeypatch.setattr("audiobook_pipeline.deepinfra.requests.post", fake_post)
    monkeypatch.setattr("audiobook_pipeline.deepinfra.time.sleep", lambda seconds: None)

    client = DeepInfraMiMoClient(token="token", max_retries=1)
    client.synthesize("Hello.", "voice-123", tmp_path / "clip.mp3")

    assert not responses
