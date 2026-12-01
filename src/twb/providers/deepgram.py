"""Deepgram live streaming (WebSocket). Protocol-tested with mocks; not live-benchmarked yet.

Set DEEPGRAM_API_KEY. Audio goes out as little-endian linear16 PCM at the test set's sample rate.
https://developers.deepgram.com/reference/speech-to-text/listen-streaming
"""

from __future__ import annotations

import json
from urllib.parse import urlencode

import numpy as np

from ._ws import WebSocketSession
from .base import Provider, require_env


class _Session(WebSocketSession):
    def __init__(
        self,
        key: str,
        sample_rate: int,
        model: str,
        endpointing_ms: int,
        language: str = "en",
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"deepgram: invalid sample_rate {sample_rate}")
        params = urlencode(
            {
                "encoding": "linear16",
                "sample_rate": sample_rate,
                "channels": 1,
                "model": model,
                "language": language,
                "interim_results": "true",
                "endpointing": endpointing_ms,
                "punctuate": "false",
            }
        )
        self.url = f"wss://api.deepgram.com/v1/listen?{params}"
        super().__init__({"Authorization": f"Token {key}"})

    def encode(self, pcm) -> bytes:
        return np.asarray(pcm, dtype="<i2").tobytes()

    def parse_error(self, message: dict) -> str | None:
        if message.get("type") == "Error" or "err_code" in message or "err_msg" in message:
            code = message.get("err_code") or message.get("type") or "Error"
            detail = message.get("err_msg") or message.get("description") or message.get("message") or str(message)
            return f"Deepgram {code}: {detail}"
        return None

    def parse(self, message: dict) -> list[tuple[str, str]]:
        if message.get("type") != "Results":
            return []
        channel = message.get("channel")
        if not isinstance(channel, dict):
            return []
        alts = channel.get("alternatives") or []
        text = alts[0].get("transcript", "") if alts and isinstance(alts[0], dict) else ""
        if not text.strip():
            return []
        return [("final" if message.get("is_final") else "partial", text)]

    def end_messages(self) -> list[str]:
        return [
            json.dumps({"type": "Finalize"}),
            json.dumps({"type": "CloseStream"}),
        ]

    def is_last(self, message: dict) -> bool:
        return message.get("type") == "Metadata"


class DeepgramProvider(Provider):
    name = "deepgram"
    tested = False
    description = "Deepgram live streaming API (protocol-tested with mocks; not live-benchmarked yet)."

    def __init__(self, model: str = "nova-3", endpointing_ms: int = 300, language: str = "en") -> None:
        self.key = require_env("DEEPGRAM_API_KEY", "deepgram")
        self.model = model
        self.endpointing_ms = endpointing_ms
        self.language = language
        self.name = f"deepgram-{model}"

    def open(self, sample_rate: int, reference: str | None = None):
        return _Session(self.key, sample_rate, self.model, self.endpointing_ms, self.language)
