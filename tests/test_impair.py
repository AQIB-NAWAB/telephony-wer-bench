import numpy as np
import pytest

from twb import impair
from twb.audio import rms


def test_loss_mask_rate_and_seed():
    a = impair.loss_mask(20000, 0.1, np.random.default_rng(3))
    b = impair.loss_mask(20000, 0.1, np.random.default_rng(3))
    assert (a == b).all()
    assert abs(a.mean() - 0.1) < 0.01


def test_loss_mask_zero_and_bad_values():
    assert not impair.loss_mask(100, 0.0, np.random.default_rng(0)).any()
    with pytest.raises(ValueError):
        impair.loss_mask(10, 1.0, np.random.default_rng(0))


def test_burst_losses_cluster():
    rng = np.random.default_rng(5)
    iid = impair.loss_mask(50000, 0.1, rng)
    burst = impair.loss_mask(50000, 0.1, np.random.default_rng(5), burst=0.7)
    assert abs(burst.mean() - 0.1) < 0.02

    def mean_run(m):
        runs, cur = [], 0
        for v in m:
            if v:
                cur += 1
            elif cur:
                runs.append(cur)
                cur = 0
        return np.mean(runs)

    assert mean_run(burst) > mean_run(iid) * 1.5


def test_plc_none_zeroes_lost_packets():
    frames = np.ones((5, 160), dtype=np.float32)
    lost = np.array([False, True, False, False, False])
    out = impair.apply_plc(frames, lost, "none")
    assert (out[1] == 0).all() and (out[0] == 1).all()


def test_plc_repeat_fades_to_silence():
    frames = np.arange(1, 8, dtype=np.float32)[:, None] * np.ones((1, 4), dtype=np.float32)
    lost = np.array([False, True, True, True, True, False, False])
    out = impair.apply_plc(frames, lost, "repeat")
    # last good packet is 1.0, gains 0.75, 0.5, 0.25 then silence
    assert out[1, 0] == pytest.approx(0.75)
    assert out[2, 0] == pytest.approx(0.5)
    assert out[3, 0] == pytest.approx(0.25)
    assert out[4, 0] == 0.0
    assert out[5, 0] == 6.0


def test_plc_unknown_mode():
    with pytest.raises(ValueError):
        impair.apply_plc(np.zeros((2, 4)), np.array([True, False]), "magic")


def test_packet_loss_keeps_length_and_reports_rate(speechish):
    audio, sr = speechish
    out, realised = impair.packet_loss(audio, 16000, 0.2, np.random.default_rng(1))
    assert len(out) == len(audio)
    assert 0.0 < realised < 0.5


def test_jitter_late_packets_are_lost():
    rng = np.random.default_rng(0)
    none = impair.jitter_loss_mask(5000, 0.0, 60, rng)
    assert not none.any()
    tight = impair.jitter_loss_mask(5000, 40, 20, np.random.default_rng(0)).mean()
    roomy = impair.jitter_loss_mask(5000, 40, 120, np.random.default_rng(0)).mean()
    assert tight > roomy


@pytest.mark.parametrize("kind", ["white", "pink", "brown"])
def test_noise_has_unit_rms(kind):
    n = impair.noise_signal(kind, 16000, 16000, np.random.default_rng(0))
    assert len(n) == 16000
    assert rms(n) == pytest.approx(1.0, rel=1e-3)


def test_pink_noise_has_more_low_frequency_energy():
    n = impair.noise_signal("pink", 32000, 16000, np.random.default_rng(0))
    spec = np.abs(np.fft.rfft(n)) ** 2
    low, high = spec[10:200].mean(), spec[10000:15000].mean()
    assert low > high * 5


@pytest.mark.parametrize("snr", [0, 10, 20])
def test_add_noise_hits_target_snr(speechish, snr):
    audio, sr = speechish
    noise = impair.noise_signal("white", len(audio), sr, np.random.default_rng(2))
    mixed = impair.add_noise(audio, sr, noise, snr)
    added = mixed - audio
    measured = 20 * np.log10(impair.active_level(audio, sr) / rms(added))
    assert measured == pytest.approx(snr, abs=0.1)


def test_babble_signal_unit_rms():
    rng = np.random.default_rng(0)
    clips = [rng.standard_normal(8000).astype(np.float32) for _ in range(3)]
    b = impair.babble_signal(clips, 20000, rng)
    assert len(b) == 20000 and rms(b) == pytest.approx(1.0, rel=1e-3)


def test_gilbert_elliott_exact_markov_statistics():
    p_gb, p_bg = 0.03, 0.30
    n = 200_000
    m1 = impair.gilbert_elliott_mask(n, p_gb, p_bg, np.random.default_rng(42))
    m2 = impair.gilbert_elliott_mask(n, p_gb, p_bg, np.random.default_rng(42))
    assert np.array_equal(m1, m2)

    # Exact stationary loss rate: pi_B = p_gb / (p_gb + p_bg)
    expected_rate = p_gb / (p_gb + p_bg)
    assert abs(m1.mean() - expected_rate) < 0.006

    # Exact mean burst length: E[L_bad] = 1 / p_bg
    runs, cur = [], 0
    for v in m1:
        if v:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    assert np.mean(runs) == pytest.approx(1.0 / p_bg, rel=0.06)

    # Exact lag-1 autocorrelation: rho_1 = 1 - p_gb - p_bg
    x = m1.astype(np.float64)
    rho1 = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    assert rho1 == pytest.approx(1.0 - p_gb - p_bg, abs=0.02)


def test_gilbert_elliott_edge_cases_and_validation(speechish):
    assert not impair.gilbert_elliott_mask(100, 0.0, 0.3, np.random.default_rng(0)).any()
    assert len(impair.gilbert_elliott_mask(0, 0.1, 0.5, np.random.default_rng(0))) == 0

    with pytest.raises(ValueError):
        impair.gilbert_elliott_mask(10, 0.1, 0.0, np.random.default_rng(0))
    with pytest.raises(ValueError):
        impair.gilbert_elliott_mask(10, -0.1, 0.5, np.random.default_rng(0))
    with pytest.raises(ValueError):
        impair.gilbert_elliott_mask(10, 0.1, 1.5, np.random.default_rng(0))

    # Full 4-parameter Gilbert-Elliott emission probabilities
    m = impair.gilbert_elliott_mask(
        100_000, 0.05, 0.20, np.random.default_rng(7), p_loss_good=0.01, p_loss_bad=0.8
    )
    pi_b = 0.05 / 0.25
    expected = (1 - pi_b) * 0.01 + pi_b * 0.8
    assert abs(m.mean() - expected) < 0.01

    audio, sr = speechish
    out, realised = impair.gilbert_elliott_loss(audio, sr, 0.1, 0.3, np.random.default_rng(11))
    assert len(out) == len(audio) and out.dtype == np.float32
    assert 0.0 <= realised <= 1.0


def test_acoustic_echo_delay_and_attenuation():
    sr = 16000
    imp = np.zeros(sr, dtype=np.float32)
    imp[100] = 0.5
    out = impair.acoustic_echo(imp, sr, delay_ms=50.0, attenuation_db=6.0)
    assert len(out) == len(imp) and out.dtype == np.float32
    delay = int(round(50.0 * sr / 1000.0))  # 800 samples
    assert out[100] == pytest.approx(0.5, abs=1e-6)
    expected_echo = 0.5 * 10 ** (-6.0 / 20.0)
    assert out[100 + delay] == pytest.approx(expected_echo, rel=1e-5)
    # Everywhere else stays zero
    mask = np.ones(len(out), dtype=bool)
    mask[[100, 100 + delay]] = False
    assert np.all(out[mask] == 0.0)

    # Zero delay is a no-op
    noop = impair.acoustic_echo(imp, sr, delay_ms=0.0, attenuation_db=12.0)
    assert np.array_equal(noop, imp)

    with pytest.raises(ValueError):
        impair.acoustic_echo(imp, sr, delay_ms=-1.0)
    with pytest.raises(ValueError):
        impair.acoustic_echo(imp, sr, delay_ms=20.0, attenuation_db=-3.0)


def test_soft_clip_reduces_crest_factor_and_adds_odd_harmonics():
    sr = 16000
    t = np.arange(sr) / sr
    sine = (0.4 * np.sin(2 * np.pi * 400 * t)).astype(np.float32)

    noop = impair.soft_clip(sine, 0.0)
    assert np.array_equal(noop, sine)

    mild = impair.soft_clip(sine, 6.0)
    heavy = impair.soft_clip(sine, 18.0)

    # Peak preserved, odd symmetry preserved, determinism
    assert float(np.max(np.abs(mild))) == pytest.approx(0.4, rel=1e-5)
    assert float(np.max(np.abs(heavy))) == pytest.approx(0.4, rel=1e-5)
    assert np.allclose(impair.soft_clip(-sine, 12.0), -impair.soft_clip(sine, 12.0), atol=1e-6)
    assert np.array_equal(heavy, impair.soft_clip(sine, 18.0))

    # Crest factor (peak / rms) strictly decreases with clip_db
    cf_clean = np.max(np.abs(sine)) / rms(sine)
    cf_mild = np.max(np.abs(mild)) / rms(mild)
    cf_heavy = np.max(np.abs(heavy)) / rms(heavy)
    assert cf_clean > cf_mild > cf_heavy

    # 3rd harmonic (1200 Hz) energy grows with clipping
    spec_clean = np.abs(np.fft.rfft(sine))
    spec_mild = np.abs(np.fft.rfft(mild))
    spec_heavy = np.abs(np.fft.rfft(heavy))
    assert spec_heavy[1200] > spec_mild[1200] > spec_clean[1200] * 100

    # Silent signal stays silent
    zeros = np.zeros(100, dtype=np.float32)
    assert np.array_equal(impair.soft_clip(zeros, 12.0), zeros)

    with pytest.raises(ValueError):
        impair.soft_clip(sine, -1.0)
