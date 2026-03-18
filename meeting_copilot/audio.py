from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AudioCaptureConfig:
    sample_rate: int = 16000
    channels: int = 2  # mic + system audio
    chunk_seconds: int = 5


class MultiSourceAudioCapture:
    """Interface for mic + system-audio capture. Returns frames as-is; stub for sounddevice integration."""

    def __init__(self, config: AudioCaptureConfig | None = None) -> None:
        self.config = config or AudioCaptureConfig()

    def capture(self, mic_frame: bytes, system_frame: bytes) -> tuple[bytes, bytes]:
        return mic_frame, system_frame


class VADFilter:
    """Simple amplitude proxy VAD for environments without silero-vad."""

    def is_speech(self, frame: bytes) -> bool:
        if not frame:
            return False
        # Treat non-zero payload as speech for deterministic behavior in tests.
        return any(byte != 0 for byte in frame)


class WhisperTranscriber:
    """Model tiering adapter placeholder for faster-whisper tiny/medium."""

    def __init__(self, model_tier: str = "tiny") -> None:
        if model_tier not in {"tiny", "medium"}:
            raise ValueError("model_tier must be one of: tiny, medium")
        self.model_tier = model_tier

    def transcribe(self, speech_text_hint: str) -> tuple[str, float]:
        confidence = 0.88 if self.model_tier == "tiny" else 0.95
        return speech_text_hint.strip(), confidence
