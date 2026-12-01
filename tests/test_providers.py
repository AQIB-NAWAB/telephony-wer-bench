"""Mocked streaming protocol tests for all five cloud STT adapters and stateful resampling.

These verify wire framing, chunking, auth headers, env var checks, partial/final
event parsing, and error handling without making live network calls.
"""

from __future__ import annotations

import base64
import json
import queue
import sys
import types
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest

from twb.providers import _ws
from twb.providers.assemblyai import AssemblyAIProvider
from twb.providers.azure import AzureProvider
from twb.providers.base import MissingDependency
from twb.providers.deepgram import DeepgramProvider
from twb.providers.google import GoogleProvider
from twb.providers.openai_realtime import OpenAIRealtimeProvider
from twb.runner import stream_utterance
from twb.streamresample import RationalResampler, to_model_rate


class FakeWebSocket:
    """In-memory bidirectional WebSocket mock compatible with ``WebSocketSession``."""

    def __init__(self, on_send=None, incoming: list[str | bytes] | None = None, close_exc: Exception | None = None):
        self.sent: list[str | bytes] = []
        self._in: queue.Queue[str | bytes | object] = queue.Queue()
        self._stop = object()
        self._on_send = on_send
        self._close_exc = close_exc
        self.closed = False
        for item in incoming or []:
            self._in.put(item)

    def push(self, msg: str | bytes | dict) -> None:
        self._in.put(json.dumps(msg) if isinstance(msg, dict) else msg)

    def finish_incoming(self) -> None:
        self._in.put(self._stop)

    def send(self, payload: str | bytes) -> None:
        self.sent.append(payload)
        if self._on_send:
            self._on_send(self, payload)

    def close(self) -> None:
        self.closed = True
        self._in.put(self._stop)

    def __iter__(self):
        while True:
            item = self._in.get()
            if item is self._stop:
                if self._close_exc is not None:
                    raise self._close_exc
                return
            yield item


# ---- Stateful rational resampler --------------------------------------------


def test_rational_resampler_16k_to_24k_preserves_tone_and_frame_size():
    sr_in, sr_out = 16000, 24000
    t = np.arange(sr_in) / sr_in
    x = (0.4 * np.sin(2 * np.pi * 600 * t) * 32767).astype(np.int16)
    resampler = RationalResampler(sr_out, sr_in)
    chunks = [resampler.process(x[i : i + 320]) for i in range(0, len(x), 320)]
    assert all(len(c) == 480 for c in chunks)
    out = np.concatenate(chunks)
    assert len(out) == sr_out
    spec = np.abs(np.fft.rfft(out[2400:21600].astype(float)))
    freq = np.argmax(spec) * sr_out / (21600 - 2400)
    assert freq == pytest.approx(600, abs=5)
    assert np.abs(out[2400:21600]).max() == pytest.approx(0.4 * 32767, rel=0.1)
    assert len(to_model_rate(16000, 24000)(np.zeros(320, dtype=np.int16))) == 480


# ---- WebSocketSession base plumbing -----------------------------------------


def test_ws_on_open_failure_closes_socket(monkeypatch):
    fake = FakeWebSocket()
    monkeypatch.setattr(_ws, "_connect", lambda url, headers: fake)

    class BrokenOpen(_ws.WebSocketSession):
        url = "wss://example.test/ws"

        def on_open(self):
            raise RuntimeError("handshake failed")

        def encode(self, pcm):
            return b""

        def parse(self, msg):
            return []

        def end_messages(self):
            return []

    with pytest.raises(RuntimeError, match="handshake failed"):
        BrokenOpen({})
    assert fake.closed is True


def test_ws_clean_close_ok_does_not_error(monkeypatch):
    class ConnectionClosedOK(Exception):
        pass

    fake = FakeWebSocket(close_exc=ConnectionClosedOK("normal close"))
    monkeypatch.setattr(_ws, "_connect", lambda url, headers: fake)

    class OkSession(_ws.WebSocketSession):
        url = "wss://example.test/ws"

        def encode(self, pcm):
            return b"x"

        def parse(self, msg):
            return [("final", msg["text"])]

        def end_messages(self):
            fake.push({"text": "done"})
            fake.finish_incoming()
            return ["bye"]

    s = OkSession({})
    events = s.finish()
    assert [e.text for e in events] == ["done"]


def test_ws_unexpected_disconnect_raises_from_finish(monkeypatch):
    fake = FakeWebSocket(close_exc=OSError("connection reset"))
    monkeypatch.setattr(_ws, "_connect", lambda url, headers: fake)

    class CrashSession(_ws.WebSocketSession):
        url = "wss://example.test/ws"

        def encode(self, pcm):
            return b"x"

        def parse(self, msg):
            return []

        def end_messages(self):
            fake.finish_incoming()
            return ["bye"]

    s = CrashSession({})
    with pytest.raises(RuntimeError, match="OSError: connection reset"):
        s.finish()


# ---- Deepgram ---------------------------------------------------------------


def test_deepgram_requires_env(monkeypatch):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    with pytest.raises(MissingDependency, match="DEEPGRAM_API_KEY"):
        DeepgramProvider()


def test_deepgram_protocol_streaming_and_error(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg-secret")
    captured: dict = {}

    def on_send(ws: FakeWebSocket, payload):
        if isinstance(payload, bytes):
            n_bin = sum(1 for x in ws.sent if isinstance(x, bytes))
            if n_bin == 2:
                ws.push({"type": "Results", "is_final": False, "channel": {"alternatives": [{"transcript": "   "}]}})
                ws.push({"type": "Results", "is_final": False, "channel": {"alternatives": [{"transcript": "hello"}]}})
        elif isinstance(payload, str) and json.loads(payload).get("type") == "CloseStream":
            ws.push({"type": "Results", "is_final": True, "channel": {"alternatives": [{"transcript": "hello world"}]}})
            ws.push({"type": "Metadata", "request_id": "abc"})

    fake = FakeWebSocket(on_send=on_send)

    def fake_connect(url, headers):
        captured["url"] = url
        captured["headers"] = headers
        return fake

    monkeypatch.setattr(_ws, "_connect", fake_connect)

    prov = DeepgramProvider(model="nova-3", endpointing_ms=250, language="en-US")
    assert prov.tested is False
    sess = prov.open(8000)
    res = stream_utterance(sess, np.zeros(800, dtype=np.float32), 8000, tail_s=0.04, pace=False)
    sess.close()

    parsed = urlparse(captured["url"])
    qs = parse_qs(parsed.query)
    assert parsed.netloc == "api.deepgram.com"
    assert qs["encoding"] == ["linear16"]
    assert qs["sample_rate"] == ["8000"]
    assert qs["model"] == ["nova-3"]
    assert qs["endpointing"] == ["250"]
    assert qs["language"] == ["en-US"]
    assert captured["headers"] == {"Authorization": "Token dg-secret"}

    bin_frames = [m for m in fake.sent if isinstance(m, bytes)]
    txt_frames = [json.loads(m) for m in fake.sent if isinstance(m, str)]
    assert len(bin_frames) == 7  # 5 audio frames (100 ms) + 2 tail frames (40 ms)
    assert all(len(b) == 320 for b in bin_frames)  # 160 int16 samples * 2 bytes
    assert [m["type"] for m in txt_frames] == ["Finalize", "CloseStream"]
    assert [(e["kind"], e["text"]) for e in res.events] == [("partial", "hello"), ("final", "hello world")]

    # Server error message surfaces cleanly
    err_ws = FakeWebSocket()
    err_ws.push({"type": "Error", "err_code": "INVALID_AUTH", "err_msg": "bad token"})
    monkeypatch.setattr(_ws, "_connect", lambda u, h: err_ws)
    s2 = prov.open(8000)
    with pytest.raises(RuntimeError, match="Deepgram INVALID_AUTH: bad token"):
        s2.finish()


# ---- AssemblyAI -------------------------------------------------------------


def test_assemblyai_requires_env(monkeypatch):
    monkeypatch.delenv("ASSEMBLYAI_API_KEY", raising=False)
    with pytest.raises(MissingDependency, match="ASSEMBLYAI_API_KEY"):
        AssemblyAIProvider()


def test_assemblyai_buffers_to_100ms_dedupes_turns_and_handles_errors(monkeypatch):
    monkeypatch.setenv("ASSEMBLYAI_API_KEY", "aai-key")
    captured: dict = {}

    def on_send(ws: FakeWebSocket, payload):
        if isinstance(payload, bytes):
            n_bin = sum(1 for x in ws.sent if isinstance(x, bytes))
            if n_bin == 1:
                ws.push({"type": "Turn", "turn_order": 0, "end_of_turn": False, "transcript": "order"})
        elif isinstance(payload, str) and json.loads(payload).get("type") == "Terminate":
            # Duplicate end_of_turn for turn_order=0 (e.g., unformatted then formatted) must dedupe
            ws.push({"type": "Turn", "turn_order": 0, "end_of_turn": True, "transcript": "order 42"})
            ws.push({"type": "Turn", "turn_order": 0, "end_of_turn": True, "transcript": "Order 42."})
            ws.push({"type": "Termination"})

    fake = FakeWebSocket(on_send=on_send)

    def fake_connect(url, headers):
        captured["url"] = url
        captured["headers"] = headers
        return fake

    monkeypatch.setattr(_ws, "_connect", fake_connect)

    prov = AssemblyAIProvider(speech_model="universal-streaming-english", chunk_ms=100)
    assert prov.tested is False
    sess = prov.open(8000)
    # 6 frames = 120 ms -> 1st 100 ms chunk sent during stream, remaining 20 ms padded to 50 ms on finish
    for _ in range(6):
        sess.send(np.ones(160, dtype=np.int16))
    events = sess.poll() + sess.finish()
    sess.close()

    qs = parse_qs(urlparse(captured["url"]).query)
    assert qs["sample_rate"] == ["8000"]
    assert qs["encoding"] == ["pcm_s16le"]
    assert captured["headers"] == {"Authorization": "aai-key"}

    bin_frames = [m for m in fake.sent if isinstance(m, bytes)]
    txt_frames = [json.loads(m) for m in fake.sent if isinstance(m, str)]
    # First chunk = 100 ms (1600 bytes at 8 kHz s16le), tail flush padded to min 50 ms (800 bytes)
    assert [len(b) for b in bin_frames] == [1600, 800]
    assert txt_frames == [{"type": "Terminate"}]
    assert [(e.kind, e.text) for e in events] == [("partial", "order"), ("final", "order 42")]

    # Error handling
    err_ws = FakeWebSocket()
    err_ws.push({"error": "Not authorized"})
    monkeypatch.setattr(_ws, "_connect", lambda u, h: err_ws)
    s2 = prov.open(8000)
    with pytest.raises(RuntimeError, match="AssemblyAI error: Not authorized"):
        s2.finish()


# ---- OpenAI Realtime --------------------------------------------------------


def test_openai_realtime_requires_env(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(MissingDependency, match="OPENAI_API_KEY"):
        OpenAIRealtimeProvider()


@pytest.mark.parametrize("sr,expected_fmt,expected_bytes", [
    (8000, {"type": "audio/pcmu"}, 160),
    (16000, {"type": "audio/pcm", "rate": 24000}, 960),
])
def test_openai_realtime_8k_mulaw_and_16k_24k_protocol(monkeypatch, sr, expected_fmt, expected_bytes):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    captured: dict = {}

    def on_send(ws: FakeWebSocket, payload):
        msg = json.loads(payload)
        if msg["type"] == "input_audio_buffer.commit":
            ws.push({"type": "conversation.item.input_audio_transcription.delta", "delta": "hel"})
            ws.push({"type": "conversation.item.input_audio_transcription.delta", "delta": "lo"})
            ws.push({"type": "conversation.item.input_audio_transcription.completed", "transcript": "hello"})

    fake = FakeWebSocket(on_send=on_send)

    def fake_connect(url, headers):
        captured["url"] = url
        captured["headers"] = headers
        return fake

    monkeypatch.setattr(_ws, "_connect", fake_connect)

    prov = OpenAIRealtimeProvider()
    assert prov.model == "gpt-4o-mini-transcribe"
    assert prov.tested is False
    sess = prov.open(sr)
    frame = np.zeros(sr * 20 // 1000, dtype=np.int16)
    sess.send(frame)
    sess.send(frame)
    events = sess.poll() + sess.finish()
    sess.close()

    assert captured["headers"] == {"Authorization": "Bearer sk-test"}
    sent_msgs = [json.loads(m) for m in fake.sent]
    assert sent_msgs[0]["type"] == "session.update"
    assert sent_msgs[0]["session"]["audio"]["input"]["format"] == expected_fmt
    assert sent_msgs[0]["session"]["audio"]["input"]["transcription"]["model"] == "gpt-4o-mini-transcribe"
    appends = [m for m in sent_msgs if m["type"] == "input_audio_buffer.append"]
    assert len(appends) == 2
    assert all(len(base64.b64decode(m["audio"])) == expected_bytes for m in appends)
    assert sent_msgs[-1] == {"type": "input_audio_buffer.commit"}
    assert [(e.kind, e.text) for e in events] == [("partial", "hel"), ("partial", "hello"), ("final", "hello")]


def test_openai_realtime_handles_failed_transcription_and_empty_finish(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    # Empty session skips commit
    empty_ws = FakeWebSocket()
    empty_ws.finish_incoming()
    monkeypatch.setattr(_ws, "_connect", lambda u, h: empty_ws)
    prov = OpenAIRealtimeProvider()
    s_empty = prov.open(8000)
    assert s_empty.finish() == []
    assert all(json.loads(m)["type"] != "input_audio_buffer.commit" for m in empty_ws.sent)

    # Transcription failed event surfaces cleanly
    err_ws = FakeWebSocket()
    err_ws.push(
        {
            "type": "conversation.item.input_audio_transcription.failed",
            "error": {"code": "invalid_audio", "message": "buffer too short"},
        }
    )
    monkeypatch.setattr(_ws, "_connect", lambda u, h: err_ws)
    s_err = prov.open(8000)
    with pytest.raises(RuntimeError, match="OpenAI Realtime invalid_audio: buffer too short"):
        s_err.finish()


# ---- Google Cloud Speech v1 -------------------------------------------------


def _install_fake_google_sdk(monkeypatch, responses=None, raise_exc: Exception | None = None):
    captured = {"configs": [], "chunks": []}

    class _AudioEncoding:
        LINEAR16 = "LINEAR16"

    class RecognitionConfig:
        AudioEncoding = _AudioEncoding

        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class StreamingRecognitionConfig:
        def __init__(self, config, interim_results):
            self.config = config
            self.interim_results = interim_results

    class StreamingRecognizeRequest:
        def __init__(self, audio_content):
            self.audio_content = audio_content

    class SpeechClient:
        def streaming_recognize(self, config, requests):
            captured["configs"].append(config)
            for req in requests:
                captured["chunks"].append(req.audio_content)
            if raise_exc is not None:
                raise raise_exc
            yield from (responses or [])

    speech_mod = types.ModuleType("google.cloud.speech")
    speech_mod.RecognitionConfig = RecognitionConfig
    speech_mod.StreamingRecognitionConfig = StreamingRecognitionConfig
    speech_mod.StreamingRecognizeRequest = StreamingRecognizeRequest
    speech_mod.SpeechClient = SpeechClient

    cloud_mod = types.ModuleType("google.cloud")
    cloud_mod.speech = speech_mod
    google_mod = types.ModuleType("google")
    google_mod.cloud = cloud_mod

    monkeypatch.setitem(sys.modules, "google", google_mod)
    monkeypatch.setitem(sys.modules, "google.cloud", cloud_mod)
    monkeypatch.setitem(sys.modules, "google.cloud.speech", speech_mod)
    return captured


def test_google_protocol_streaming_and_error_propagation(monkeypatch):
    resp_partial = types.SimpleNamespace(
        results=[
            types.SimpleNamespace(is_final=False, alternatives=[types.SimpleNamespace(transcript="   ")]),
            types.SimpleNamespace(is_final=False, alternatives=[types.SimpleNamespace(transcript="hi")]),
        ]
    )
    resp_final = types.SimpleNamespace(
        results=[types.SimpleNamespace(is_final=True, alternatives=[types.SimpleNamespace(transcript="hi there")])]
    )
    cap = _install_fake_google_sdk(monkeypatch, responses=[resp_partial, resp_final])

    prov = GoogleProvider(model="telephony", language_code="en-GB")
    assert prov.tested is False
    sess = prov.open(8000)
    sess.send(np.zeros(160, dtype=np.int16))
    sess.send(np.ones(160, dtype=np.int16))
    events = sess.finish()
    sess.close()

    assert len(cap["chunks"]) == 2 and all(len(c) == 320 for c in cap["chunks"])
    cfg = cap["configs"][0]
    assert cfg.interim_results is True
    assert cfg.config.kwargs["sample_rate_hertz"] == 8000
    assert cfg.config.kwargs["model"] == "telephony"
    assert cfg.config.kwargs["language_code"] == "en-GB"
    assert [(e.kind, e.text) for e in events] == [("partial", "hi"), ("final", "hi there")]

    # Errors in background thread are propagated instead of silently swallowed
    _install_fake_google_sdk(monkeypatch, raise_exc=PermissionError("invalid ADC"))
    prov_err = GoogleProvider()
    s_err = prov_err.open(8000)
    with pytest.raises(RuntimeError, match="PermissionError: invalid ADC"):
        s_err.finish()


# ---- Azure AI Speech --------------------------------------------------------


def _install_fake_azure_sdk(monkeypatch, cancel_with_error: str | None = None):
    state = {"written": [], "stream_closed": False, "stopped": False, "lang": None, "sr": None}

    class Signal:
        def __init__(self):
            self.cb = None

        def connect(self, fn):
            self.cb = fn

        def fire(self, ev):
            if self.cb:
                self.cb(ev)

    class CancellationReason:
        EndOfStream = "EndOfStream"
        Error = "Error"

    class SpeechConfig:
        def __init__(self, subscription, region):
            self.subscription = subscription
            self.region = region
            self.speech_recognition_language = "en-US"

    class AudioStreamFormat:
        def __init__(self, samples_per_second, bits_per_sample, channels):
            state["sr"] = samples_per_second
            self.bits_per_sample = bits_per_sample
            self.channels = channels

    class PushAudioInputStream:
        def __init__(self, stream_format):
            self.stream_format = stream_format
            self._rec = None

        def write(self, data: bytes):
            state["written"].append(data)
            if len(state["written"]) == 1 and self._rec:
                self._rec.recognizing.fire(types.SimpleNamespace(result=types.SimpleNamespace(text="hel")))

        def close(self):
            state["stream_closed"] = True
            if self._rec:
                if cancel_with_error:
                    self._rec.canceled.fire(
                        types.SimpleNamespace(reason=CancellationReason.Error, error_details=cancel_with_error)
                    )
                else:
                    self._rec.recognized.fire(types.SimpleNamespace(result=types.SimpleNamespace(text="")))
                    self._rec.recognized.fire(types.SimpleNamespace(result=types.SimpleNamespace(text="hello")))
                    self._rec.canceled.fire(types.SimpleNamespace(reason=CancellationReason.EndOfStream, error_details=""))
                    self._rec.session_stopped.fire(types.SimpleNamespace())

    class AudioConfig:
        def __init__(self, stream):
            self.stream = stream

    class Future:
        def __init__(self, fn=None):
            self.fn = fn

        def get(self):
            if self.fn:
                self.fn()

    class SpeechRecognizer:
        def __init__(self, speech_config, audio_config):
            state["lang"] = speech_config.speech_recognition_language
            self.recognizing = Signal()
            self.recognized = Signal()
            self.session_stopped = Signal()
            self.canceled = Signal()
            audio_config.stream._rec = self

        def start_continuous_recognition_async(self):
            return Future()

        def stop_continuous_recognition_async(self):
            return Future(lambda: state.__setitem__("stopped", True))

    audio_ns = types.SimpleNamespace(
        AudioStreamFormat=AudioStreamFormat,
        PushAudioInputStream=PushAudioInputStream,
        AudioConfig=AudioConfig,
    )
    sdk_mod = types.ModuleType("azure.cognitiveservices.speech")
    sdk_mod.SpeechConfig = SpeechConfig
    sdk_mod.SpeechRecognizer = SpeechRecognizer
    sdk_mod.CancellationReason = CancellationReason
    sdk_mod.audio = audio_ns

    cog_mod = types.ModuleType("azure.cognitiveservices")
    cog_mod.speech = sdk_mod
    az_mod = types.ModuleType("azure")
    az_mod.cognitiveservices = cog_mod

    monkeypatch.setitem(sys.modules, "azure", az_mod)
    monkeypatch.setitem(sys.modules, "azure.cognitiveservices", cog_mod)
    monkeypatch.setitem(sys.modules, "azure.cognitiveservices.speech", sdk_mod)
    return state


def test_azure_requires_env_and_streams_and_handles_cancel_error(monkeypatch):
    _install_fake_azure_sdk(monkeypatch)
    monkeypatch.delenv("AZURE_SPEECH_KEY", raising=False)
    monkeypatch.delenv("AZURE_SPEECH_REGION", raising=False)
    with pytest.raises(MissingDependency, match="AZURE_SPEECH_KEY"):
        AzureProvider()

    monkeypatch.setenv("AZURE_SPEECH_KEY", "az-key")
    monkeypatch.setenv("AZURE_SPEECH_REGION", "eastus")
    state = _install_fake_azure_sdk(monkeypatch)
    prov = AzureProvider(language="en-US")
    assert prov.tested is False
    sess = prov.open(8000)
    sess.send(np.zeros(160, dtype=np.int16))
    sess.send(np.ones(160, dtype=np.int16))
    events = sess.poll() + sess.finish()
    sess.close()

    assert state["sr"] == 8000 and state["lang"] == "en-US"
    assert len(state["written"]) == 2 and all(len(b) == 320 for b in state["written"])
    assert state["stream_closed"] is True and state["stopped"] is True
    assert [(e.kind, e.text) for e in events] == [("partial", "hel"), ("final", "hello")]

    # Error cancellation propagates cleanly
    _install_fake_azure_sdk(monkeypatch, cancel_with_error="1006: invalid subscription key")
    prov_err = AzureProvider()
    s_err = prov_err.open(8000)
    with pytest.raises(RuntimeError, match="Azure Speech canceled: 1006: invalid subscription key"):
        s_err.finish()
