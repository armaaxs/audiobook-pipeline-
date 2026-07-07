from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


DEFAULT_OPENROUTER_MODEL = "deepseek/deepseek-v4-flash"
DEFAULT_OPENROUTER_CAST_VERIFIER_MODEL = "deepseek/deepseek-v4-pro"
DEFAULT_DEEPINFRA_VOICE_DESIGN_MODEL = "XiaomiMiMo/MiMo-V2.5-tts-voicedesign"
DEFAULT_DEEPINFRA_VOICE_CLONE_MODEL = "XiaomiMiMo/MiMo-V2.5-tts-voiceclone"


@dataclass(frozen=True)
class PipelineConfig:
    openrouter_model: str = DEFAULT_OPENROUTER_MODEL
    cast_verifier_model: str = DEFAULT_OPENROUTER_CAST_VERIFIER_MODEL
    voice_design_model: str = DEFAULT_DEEPINFRA_VOICE_DESIGN_MODEL
    voice_clone_model: str = DEFAULT_DEEPINFRA_VOICE_CLONE_MODEL
    keep_acknowledgements: bool = False
    keep_dedication: bool = False
    max_tts_chars: int = 2400
    tts_workers: int = 3
    output_format: str = "mp3"


@dataclass(frozen=True)
class OutputLayout:
    root: Path

    @property
    def manifests(self) -> Path:
        return self.root / "manifests"

    @property
    def chapters(self) -> Path:
        return self.root / "chapters"

    @property
    def voices(self) -> Path:
        return self.root / "voices"

    @property
    def clips(self) -> Path:
        return self.root / "clips"

    @property
    def audio(self) -> Path:
        return self.root / "audio"

    def ensure(self) -> None:
        for path in [self.root, self.manifests, self.chapters, self.voices, self.clips, self.audio]:
            path.mkdir(parents=True, exist_ok=True)
