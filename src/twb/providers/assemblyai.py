"""AssemblyAI streaming v3 (WebSocket). Protocol-tested with mocks; not live-benchmarked yet.

Set ASSEMBLYAI_API_KEY. Audio goes out as pcm_s16le buffered into chunks of at
least 50 ms (default 100 ms), matching AssemblyAI's 50–1000 ms frame contract.
https://www.assemblyai.com/docs/api-reference/streaming-api/streaming-api
"""

from __future__ import annotations

import json
from urllib.parse import urlencode

import numpy as np

from ._ws import WebSocketSession
from .base import Provider, require_env


class _Session(WebSocketSession):
    def __init__(self, key: str, sample_rate: int, speech_model: str, chunk_ms: int = 100) -> None:
        if sample_rate <= 0:
            raise ValueError(f"assemblyai: invalid sample_rate {sample_rate}")
        if not 50 <= chunk_ms <= 1000:
            raise ValueError("assemblyai: chunk_ms must be between 50 and 1000")
        self.sample_rate = sample_rate
        self.min_chunk_bytes = (sample_rate * 50 // 1000) * 2
        self.target_chunk_bytes = (sample_rate * chunk_ms // 1000) * 2
        self._buf = bytearray()
        self._finalized_turns: set[int] = set()
        params = urlencode(
            {
                "sample_rate": sample_rate,
                "encoding": "pcm_s16le",
                "speech_model": speech_model,
            }
        )
        self.url = f"wss://streaming.assemblyai.com/v3/ws?{params}"
        super().__init__({"Authorization": key})

    def encode(self, pcm) -> bytes | None:
        self._buf.extend(np.asarray(pcm, dtype="<i2").tobytes())
        if len(self._buf) < self.target_chunk_bytes:
            return None
        chunk = bytes(self._buf[: self.target_chunk_bytes])
        del self._buf[: self.target_chunk_bytes]
        return chunk

    def parse_error(self, message: dict) -> str | None:
        if message.get("type") == "Error" or "error" in message:
            return f"AssemblyAI error: {message.get('error') or message.get('message') or message}"
        return None

    def parse(self, message: dict) -> list[tuple[str, str]]:
        if message.get("type") != "Turn":
            return []
        transcript = (message.get("transcript") or "").strip()
        if not transcript:
            words = message.get("words") or []
            transcript = " ".join(w.get("text", "") for w in words if isinstance(w, dict)).strip()
        if not transcript:
            return []
        if message.get("end_of_turn"):
            turn_order = message.get("turn_order")
            if turn_order is not None:
                if turn_order in self._finalized_turns:
                    return []
                self._finalized_turns.add(turn_order)
            return [("final", transcript)]
        return [("partial", transcript)]

    def end_messages(self) -> list[bytes | str]:
        msgs: list[bytes | str] = []
        if self._buf:
            if len(self._buf) < self.min_chunk_bytes:
                self._buf.extend(b"\x00" * (self.min_chunk_bytes - len(self._buf)))
            msgs.append(bytes(self._buf))
            self._buf.clear()
        msgs.append(json.dumps({"type": "Terminate"}))
        return msgs

    def is_last(self, message: dict) -> bool:
        return message.get("type") == "Termination"


class AssemblyAIProvider(Provider):
    name = "assemblyai"
    tested = False
    description = "AssemblyAI streaming v3 (protocol-tested with mocks; not live-benchmarked yet)."

    def __init__(self, speech_model: str = "universal-streaming-english", chunk_ms: int = 100) -> None:
        self.key = require_env("ASSEMBLYAI_API_KEY", "assemblyai")
        self.speech_model = speech_model
        self.chunk_ms = chunk_ms
        self.name = f"assemblyai-{speech_model}"

    def open(self, sample_rate: int, reference: str | None = None):
        return _Session(self.key, sample_rate, self.speech_model, self.chunk_ms)
