# Conditions

A condition is a named chain of impairments applied to clean source audio. Conditions live in a YAML file, see `examples/conditions.yaml` (the four headline conditions in the README) and `examples/conditions-extended.yaml` (fifteen conditions including Gilbert-Elliott burst loss, echo, clipping, and combined mobile stress).

```yaml
conditions:
  - name: mulaw-8k-ge-burst
    sample_rate: 8000
    codec: mulaw
    burst_loss_p_good_to_bad: 0.03
    burst_loss_p_bad_to_good: 0.30
```

## Order of operations

```
clean audio (16 kHz)
  -> noise at the source rate        (noise is in the room)
  -> acoustic echo / sidetone        (slapback reflection at caller handset/room)
  -> soft microphone clipping        (preamp/ADC tanh overdrive)
  -> resample to the condition rate  (polyphase low-pass, 8 kHz for telephony)
  -> codec round trip                (mulaw, alaw, or Opus narrowband)
  -> jitter buffer misses            (late packets become loss)
  -> packet loss / Gilbert-Elliott   (20 ms packets, independent or 2-state Markov)
  -> concealment (PLC)
  -> WAV file in the manifest
```

Every random step uses a generator seeded from `sha256(base_seed | utterance id | condition name)`, so a run with the same `--seed` produces the same audio byte for byte. The seed for each file is in the manifest.

## Fields

| Field | Values | Meaning |
| --- | --- | --- |
| `name` | text | Unique name, used for folders and report rows |
| `sample_rate` | 8000, 16000 | Output sample rate |
| `codec` | `none`, `mulaw`, `alaw`, `opus` | Needs `sample_rate: 8000` when not `none` |
| `opus_bitrate` | bits per second | Default 12000. Opus runs through ffmpeg `libopus` in VoIP mode with an 8 kHz cutoff and 20 ms frames |
| `loss` | 0 to under 1 | Average share of 20 ms packets lost |
| `loss_burst` | 0 to under 1 | Legacy burst parameter for `loss`: chance a lost packet is followed by another while keeping average loss near `loss` |
| `burst_loss_p_good_to_bad` | 0 to 1 | Explicit Gilbert-Elliott transition probability `p = P(Bad | Good)` for correlated VoIP/cellular drop bursts |
| `burst_loss_p_bad_to_good` | 0 to 1 | Explicit Gilbert-Elliott recovery probability `r = P(Good | Bad)`; must be `> 0` when `burst_loss_p_good_to_bad > 0` |
| `plc` | `repeat`, `none` | `repeat`: repeat the last good packet with gain 0.75, 0.5, 0.25, then silence. `none`: insert silence |
| `jitter_ms` | 0 or more | Each packet gets a delay drawn from the absolute value of a normal distribution with this standard deviation |
| `jitter_buffer_ms` | default 60 | A packet delayed more than this misses its playout slot and counts as lost |
| `echo_delay_ms` | 0 or more | Single-tap acoustic echo / sidetone slapback delay in ms (`0` disables) |
| `echo_attenuation_db` | 0 or more | Echo attenuation in dB (default 12 dB -> amplitude ratio `10^(-12/20) ≈ 0.251`) |
| `clip_db` | 0 or more | Soft microphone clipping overdrive in dB via peak-normalized `tanh` (`0` disables) |
| `noise` | `{type, snr_db}` | `type`: `white`, `pink`, `brown`, `babble`. `babble` mixes four other utterances from the source set |

## What the numbers mean

- **SNR** is measured against the active speech level (the louder frames, down to 40 dB below the peak), not the average over silence. 10 dB SNR is noisy and 20 dB is a quiet office.
- **Gilbert-Elliott 2-state Markov burst loss**: initialized from the exact stationary distribution `pi_B = p / (p + r)` so there is no startup bias. Stationary packet loss rate is `p / (p + r)`, mean burst length is `1 / r` packets (20 ms each), and lag-1 autocorrelation is `1 - p - r`. For example, `p = 0.03, r = 0.30` yields 9.1% average loss with ~67 ms mean bursts.
- **Acoustic echo / sidetone slapback**: adds `10^(-echo_attenuation_db / 20) * x[n - D]` where `D = round(echo_delay_ms * sr / 1000)`, preserving signal length.
- **Soft microphone clipping**: drives `u = x / peak` through `peak * tanh(drive * u) / tanh(drive)` with `drive = 10^(clip_db / 20)`. Peak level is preserved while crest factor drops and odd-order clipping harmonics grow monotonically with `clip_db`.
- **Realised loss** is stored in the manifest per file. With 40 utterances, the average for `loss: 0.05` was 5.2% and for `jitter_ms: 40` with a 60 ms buffer 13.4% (a normal variable with standard deviation 40 ms exceeds 60 ms about 13% of the time).
- The resample is a clean low-pass at 4 kHz. A real handset and trunk also add frequency-dependent band-pass shaping, which this does not model.
- G.711 is applied to int16 PCM at 8 kHz exactly as in the standard coder.

## Adding your own condition

Add an entry to a YAML file and pass it to `twb prepare --conditions`. Validation errors, such as a codec with a 16 kHz rate, noise without an SNR, or `burst_loss_p_good_to_bad > 0` without `burst_loss_p_bad_to_good > 0`, are raised before any audio is written.
