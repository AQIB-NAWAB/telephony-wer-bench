"""Stateful frame-by-frame resampling for streaming providers."""

from __future__ import annotations

from math import gcd

import numpy as np
from scipy.signal import firwin, lfilter


class Upsampler2x:
    """Zero-stuff by two and low-pass, carrying filter state across frames.

    Used to feed 8 kHz telephony audio to models trained at 16 kHz without
    edge artifacts at every 20 ms frame boundary. Adds a fixed delay of
    (taps - 1) / 2 samples at 16 kHz (about 2 ms with the default 65 taps).
    """

    def __init__(self, taps: int = 65) -> None:
        self.b = firwin(taps, 0.5, window=("kaiser", 7.0)) * 2.0
        self.zi = np.zeros(len(self.b) - 1)

    def process(self, frame: np.ndarray) -> np.ndarray:
        x = np.zeros(len(frame) * 2, dtype=np.float64)
        x[::2] = frame.astype(np.float64)
        y, self.zi = lfilter(self.b, [1.0], x, zi=self.zi)
        return np.clip(np.round(y), -32768, 32767).astype(np.int16)


class RationalResampler:
    """Stateful rational FIR resampler (``up / down``) carrying filter and decimation state.

    Avoids boundary clicks when resampling 20 ms chunks (for example 16 kHz -> 24 kHz,
    where ``up=3, down=2`` turns each 320-sample frame into 480 samples).
    """

    def __init__(self, up: int, down: int, taps: int = 65) -> None:
        if up <= 0 or down <= 0:
            raise ValueError("up and down must be positive integers")
        g = gcd(up, down)
        self.up = up // g
        self.down = down // g
        cutoff = 1.0 / max(self.up, self.down)
        self.b = firwin(taps, cutoff, window=("kaiser", 7.0)) * self.up
        self.zi = np.zeros(len(self.b) - 1)
        self.phase = 0

    def process(self, frame: np.ndarray) -> np.ndarray:
        if len(frame) == 0:
            return np.zeros(0, dtype=np.int16)
        x = np.zeros(len(frame) * self.up, dtype=np.float64)
        x[:: self.up] = frame.astype(np.float64)
        y, self.zi = lfilter(self.b, [1.0], x, zi=self.zi)
        out = y[self.phase :: self.down]
        self.phase = (self.phase - len(y)) % self.down
        return np.clip(np.round(out), -32768, 32767).astype(np.int16)


def to_model_rate(sample_rate: int, model_rate: int = 16000):
    """Return a stateful function mapping an int16 frame from ``sample_rate`` to ``model_rate``."""
    if sample_rate <= 0 or model_rate <= 0:
        raise ValueError(f"sample rates must be positive: {sample_rate} -> {model_rate}")
    if sample_rate == model_rate:
        return lambda f: np.asarray(f, dtype=np.int16)
    if sample_rate * 2 == model_rate:
        return Upsampler2x().process
    return RationalResampler(model_rate, sample_rate).process
