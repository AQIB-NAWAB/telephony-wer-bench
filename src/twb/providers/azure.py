"""Azure AI Speech streaming. Protocol-tested with mocks; not live-benchmarked yet.

Needs ``pip install azure-cognitiveservices-speech`` and the env vars
AZURE_SPEECH_KEY and AZURE_SPEECH_REGION. Audio goes out as 16-bit PCM.
"""

from __future__ import annotations

import contextlib
import queue
import threading

import numpy as np

from .base import MissingDependency, Provider, RawEvent, Session, now, require_env


class _Session(Session):
    def __init__(self, sdk, key: str, region: str, sample_rate: int, language: str = "en-US") -> None:
        if sample_rate <= 0:
            raise ValueError(f"azure: invalid sample_rate {sample_rate}")
        self.events: queue.SimpleQueue[RawEvent] = queue.SimpleQueue()
        self.done = threading.Event()
        self.error: str | None = None
        self._closed = False
        cfg = sdk.SpeechConfig(subscription=key, region=region)
        cfg.speech_recognition_language = language
        fmt = sdk.audio.AudioStreamFormat(samples_per_second=sample_rate, bits_per_sample=16, channels=1)
        self.stream = sdk.audio.PushAudioInputStream(stream_format=fmt)
        audio = sdk.audio.AudioConfig(stream=self.stream)
        self.rec = sdk.SpeechRecognizer(speech_config=cfg, audio_config=audio)

        def on_recognizing(e) -> None:
            text = getattr(getattr(e, "result", None), "text", "")
            if text and text.strip():
                self.events.put(RawEvent("partial", text, now()))

        def on_recognized(e) -> None:
            text = getattr(getattr(e, "result", None), "text", "")
            if text and text.strip():
                self.events.put(RawEvent("final", text, now()))

        def on_canceled(e) -> None:
            err_reason = getattr(getattr(sdk, "CancellationReason", None), "Error", None)
            if err_reason is not None and getattr(e, "reason", None) == err_reason:
                details = getattr(e, "error_details", "") or str(e.reason)
                self.error = f"Azure Speech canceled: {details}"
            self.done.set()

        self.rec.recognizing.connect(on_recognizing)
        self.rec.recognized.connect(on_recognized)
        self.rec.session_stopped.connect(lambda _e: self.done.set())
        self.rec.canceled.connect(on_canceled)
        self.rec.start_continuous_recognition_async().get()

    def send(self, pcm) -> None:
        if self.error:
            raise RuntimeError(self.error)
        if not self._closed:
            self.stream.write(np.asarray(pcm, dtype="<i2").tobytes())

    def poll(self) -> list[RawEvent]:
        out = []
        while True:
            try:
                out.append(self.events.get_nowait())
            except queue.Empty:
                return out

    def finish(self) -> list[RawEvent]:
        try:
            if not self._closed:
                self.stream.close()
            self.done.wait(20)
            out = self.poll()
        finally:
            self.close()
        if self.error:
            raise RuntimeError(self.error)
        return out

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):
            self.stream.close()
        with contextlib.suppress(Exception):
            self.rec.stop_continuous_recognition_async().get()


class AzureProvider(Provider):
    name = "azure"
    tested = False
    description = "Azure AI Speech streaming (protocol-tested with mocks; not live-benchmarked yet)."

    def __init__(self, language: str = "en-US") -> None:
        try:
            import azure.cognitiveservices.speech as sdk
        except ImportError as exc:
            raise MissingDependency("pip install azure-cognitiveservices-speech") from exc
        self.sdk = sdk
        self.key = require_env("AZURE_SPEECH_KEY", "azure")
        self.region = require_env("AZURE_SPEECH_REGION", "azure")
        self.language = language

    def open(self, sample_rate: int, reference: str | None = None):
        return _Session(self.sdk, self.key, self.region, sample_rate, self.language)
