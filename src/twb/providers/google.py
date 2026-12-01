"""Google Cloud Speech-to-Text v1 streaming. Protocol-tested with mocks; not live-benchmarked yet.

Needs ``pip install google-cloud-speech`` and Application Default Credentials
(GOOGLE_APPLICATION_CREDENTIALS). Audio goes out as LINEAR16 at the test set's rate.
"""

from __future__ import annotations

import queue
import threading

import numpy as np

from .base import MissingDependency, Provider, RawEvent, Session, now


class _Session(Session):
    def __init__(self, client, speech, sample_rate: int, model: str, language_code: str = "en-US") -> None:
        if sample_rate <= 0:
            raise ValueError(f"google: invalid sample_rate {sample_rate}")
        self.speech = speech
        self.audio_q: queue.Queue[bytes | None] = queue.Queue()
        self.events: queue.SimpleQueue[RawEvent] = queue.SimpleQueue()
        self.error: str | None = None
        self._closed = False
        config = speech.StreamingRecognitionConfig(
            config=speech.RecognitionConfig(
                encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
                sample_rate_hertz=sample_rate,
                language_code=language_code,
                model=model,
            ),
            interim_results=True,
        )

        def requests():
            while (chunk := self.audio_q.get()) is not None:
                yield speech.StreamingRecognizeRequest(audio_content=chunk)

        def run():
            try:
                for resp in client.streaming_recognize(config, requests()):
                    for r in resp.results:
                        if r.alternatives:
                            text = r.alternatives[0].transcript
                            if text and text.strip():
                                kind = "final" if r.is_final else "partial"
                                self.events.put(RawEvent(kind, text, now()))
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def send(self, pcm) -> None:
        if self.error:
            raise RuntimeError(self.error)
        if not self._closed:
            self.audio_q.put(np.asarray(pcm, dtype="<i2").tobytes())

    def poll(self) -> list[RawEvent]:
        out = []
        while True:
            try:
                out.append(self.events.get_nowait())
            except queue.Empty:
                return out

    def finish(self) -> list[RawEvent]:
        if not self._closed:
            self._closed = True
            self.audio_q.put(None)
        self.thread.join(timeout=20)
        out = self.poll()
        if self.error:
            raise RuntimeError(self.error)
        return out

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.audio_q.put(None)
        if self.thread.is_alive() and threading.current_thread() is not self.thread:
            self.thread.join(timeout=1.0)


class GoogleProvider(Provider):
    name = "google"
    tested = False
    description = "Google Cloud Speech-to-Text v1 streaming (protocol-tested with mocks; not live-benchmarked yet)."

    def __init__(self, model: str = "telephony", language_code: str = "en-US") -> None:
        try:
            from google.cloud import speech
        except ImportError as exc:
            raise MissingDependency("pip install google-cloud-speech") from exc
        self.speech = speech
        self.client = speech.SpeechClient()
        self.model = model
        self.language_code = language_code
        self.name = f"google-{model}"

    def open(self, sample_rate: int, reference: str | None = None):
        return _Session(self.client, self.speech, sample_rate, self.model, self.language_code)
