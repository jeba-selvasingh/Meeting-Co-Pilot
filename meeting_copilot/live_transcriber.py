from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

from meeting_copilot.app import MeetingCopilotApp
from meeting_copilot.async_runtime import AsyncRuntime
from meeting_copilot.config import WHISPER_MODEL_SIZE


@dataclass
class LiveTranscriberConfig:
    speaker: str = "You"
    task: str = "transcribe"  # transcribe | translate
    language: str | None = None
    sample_rate: int = 16000
    chunk_seconds: int = 5
    energy_threshold: float = 0.004
    model_size: str = field(default_factory=lambda: WHISPER_MODEL_SIZE)


class LiveTranscriber:
    def __init__(self, app: MeetingCopilotApp, runtime: AsyncRuntime, config: LiveTranscriberConfig | None = None) -> None:
        self.app = app
        self.runtime = runtime
        self.config = config or LiveTranscriberConfig()

        self._audio_queue: queue.Queue[np.ndarray] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        self._running = False
        self._status = "idle"
        self._last_error = ""
        self._last_transcript = ""
        self._recent_transcripts: list[str] = []

        self._model: WhisperModel | None = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            self._status = "starting"
            self._last_error = ""
            self._stop_event.clear()

        self._load_model()
        self._thread = threading.Thread(target=self._run_capture_loop, daemon=True, name="meeting-copilot-live-transcriber")
        self._thread.start()

    def stop(self) -> None:
        with self._lock:
            if not self._running and self._status in {"idle", "stopped", "error"}:
                return
            self._stop_event.set()

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)

        with self._lock:
            self._running = False
            if self._status != "error":
                self._status = "stopped"

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self._running,
                "status": self._status,
                "last_error": self._last_error,
                "last_transcript": self._last_transcript,
                "recent_transcripts": list(self._recent_transcripts[-6:]),
            }

    def _load_model(self) -> None:
        if self._model is not None:
            return
        try:
            self._model = WhisperModel(self.config.model_size, device="cpu", compute_type="int8")
        except Exception as exc:  # pragma: no cover
            with self._lock:
                self._status = "error"
                self._last_error = f"Failed to load Whisper model: {exc}"
                self._running = False
            raise

    def _run_capture_loop(self) -> None:
        block_size = int(self.config.sample_rate * 0.5)
        chunk_target = int(self.config.sample_rate * self.config.chunk_seconds)
        buffered: list[np.ndarray] = []
        samples = 0

        def callback(indata, frames, stream_time, status) -> None:
            _ = frames, stream_time
            if status:
                with self._lock:
                    self._status = f"audio warning: {status}"
            self._audio_queue.put(indata.copy().reshape(-1))

        with self._lock:
            self._status = "listening"

        try:
            with sd.InputStream(
                samplerate=self.config.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=block_size,
                callback=callback,
            ):
                while not self._stop_event.is_set():
                    try:
                        frame = self._audio_queue.get(timeout=0.2)
                    except queue.Empty:
                        continue

                    buffered.append(frame)
                    samples += len(frame)
                    if samples < chunk_target:
                        continue

                    chunk = np.concatenate(buffered)
                    buffered = []
                    samples = 0
                    self._transcribe_chunk(chunk)
        except Exception as exc:
            with self._lock:
                self._status = "error"
                self._last_error = f"Live mic failed: {exc}"
                self._running = False
            return

        with self._lock:
            self._running = False
            if self._status != "error":
                self._status = "stopped"

    def _transcribe_chunk(self, chunk: np.ndarray) -> None:
        if float(np.mean(np.abs(chunk))) < self.config.energy_threshold:
            return
        if self._model is None:
            return

        try:
            segments, _ = self._model.transcribe(
                chunk,
                task=self.config.task,
                language=self.config.language or None,
                beam_size=1,
                vad_filter=True,
            )
        except Exception as exc:
            with self._lock:
                self._status = "error"
                self._last_error = f"Transcription failed: {exc}"
                self._running = False
            self._stop_event.set()
            return

        texts: list[str] = []
        confidences: list[float] = []
        for seg in segments:
            text = seg.text.strip()
            if not text:
                continue
            texts.append(text)
            no_speech = float(getattr(seg, "no_speech_prob", 0.2))
            confidences.append(max(0.05, min(0.99, 1.0 - no_speech)))

        if not texts:
            return

        transcript_text = " ".join(texts)
        confidence = sum(confidences) / len(confidences) if confidences else 0.8

        try:
            self.runtime.run(
                self.app.ingest_transcript_line(
                    timestamp=time.time(),
                    speaker=self.config.speaker,
                    text=transcript_text,
                    confidence=confidence,
                )
            )
        except Exception as exc:
            with self._lock:
                self._status = "error"
                self._last_error = f"Failed to ingest transcript: {exc}"
                self._running = False
            self._stop_event.set()
            return

        with self._lock:
            self._last_transcript = transcript_text
            stamped = f"[{time.strftime('%H:%M:%S')}] {self.config.speaker}: {transcript_text}"
            self._recent_transcripts.append(stamped)
            self._status = "listening"
