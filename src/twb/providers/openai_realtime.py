"""OpenAI Realtime transcription session. Protocol-tested with mocks; not live-benchmarked yet.

Set OPENAI_API_KEY. 8 kHz audio is sent as G.711 mu-law (``audio/pcmu``), the
format a phone line already uses. 16 kHz audio is statefully resampled to
24 kHz PCM so 20 ms chunks have no boundary clicks.
The session has no server VAD, so the buffer is committed when the stream ends,
which means this adapter reports no mid-stream finals.
https://developers.openai.com/api/docs/guides/realtime-transcription
"""

from __future__ import annotations

import base64
import json

import numpy as np

from ..codecs import mulaw_encode
from ..streamresample import to_model_rate
from ._ws import WebSocketSession
from .base import Provider, require_env


class _Session(WebSocketSession):
    url = "wss://api.openai.com/v1/realtime?intent=transcription"

    def __init__(self, key: str, sample_rate: int, model: str) -> None:
        if sample_rate <= 0:
            raise ValueError(f"openai-realtime: invalid sample_rate {sample_rate}")
        self.sample_rate = sample_rate
        self.model = model
        self.acc = ""
        self._frames_sent = 0
        self._convert = None if sample_rate == 8000 else to_model_rate(sample_rate, 24000)
        super().__init__({"Authorization": f"Bearer {key}"})

    def on_open(self) -> None:
        fmt = {"type": "audio/pcmu"} if self.sample_rate == 8000 else {"type": "audio/pcm", "rate": 24000}
        self.ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "type": "transcription",
                        "audio": {
                            "input": {
                                "format": fmt,
                                "transcription": {"model": self.model},
                                "turn_detection": None,
                            }
                        },
                    },
                }
            )
        )

    def encode(self, pcm) -> str:
        self._frames_sent += 1
        arr = np.asarray(pcm, dtype=np.int16)
        if self.sample_rate == 8000:
            raw = mulaw_encode(arr).tobytes()
        else:
            assert self._convert is not None
            raw = np.asarray(self._convert(arr), dtype="<i2").tobytes()
        return json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(raw).decode("ascii")})

    def parse_error(self, message: dict) -> str | None:
        t = message.get("type")
        if t in ("error", "conversation.item.input_audio_transcription.failed"):
            err = message.get("error")
            if isinstance(err, dict):
                code = err.get("code") or err.get("type") or t
                msg = err.get("message") or str(err)
                return f"OpenAI Realtime {code}: {msg}"
            return f"OpenAI Realtime {t}: {err or message}"
        return None

    def parse(self, message: dict) -> list[tuple[str, str]]:
        t = message.get("type")
        if t == "conversation.item.input_audio_transcription.delta":
            delta = message.get("delta", "")
            if not delta:
                return []
            self.acc += delta
            return [("partial", self.acc)]
        if t == "conversation.item.input_audio_transcription.completed":
            self.acc = ""
            text = message.get("transcript", "")
            return [("final", text)] if text.strip() else []
        return []

    def end_messages(self) -> list[str]:
        if self._frames_sent == 0:
            return []
        return [json.dumps({"type": "input_audio_buffer.commit"})]

    def is_last(self, message: dict) -> bool:
        return message.get("type") == "conversation.item.input_audio_transcription.completed"


class OpenAIRealtimeProvider(Provider):
    name = "openai-realtime"
    tested = False
    description = "OpenAI Realtime transcription (protocol-tested with mocks; not live-benchmarked yet)."

    def __init__(self, model: str = "gpt-4o-mini-transcribe") -> None:
        self.key = require_env("OPENAI_API_KEY", "openai-realtime")
        self.model = model
        self.name = f"openai-{model}"

    def open(self, sample_rate: int, reference: str | None = None):
        return _Session(self.key, sample_rate, self.model)
