"""Tests for mlx_audio.dsp module."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest


def test_dsp_import_isolation():
    """Verify dsp.py doesn't import TTS/STT modules.

    Runs in subprocess to avoid interference with other tests.
    """
    code = """
import sys
from mlx_audio.dsp import stft
assert "mlx_audio.tts" not in sys.modules, "TTS was imported"
assert "mlx_audio.stt" not in sys.modules, "STT was imported"
print("OK")
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"Import isolation failed: {result.stderr}"


def test_dsp_backward_compat():
    """Verify backward compatible imports from utils.py still work."""
    from mlx_audio.utils import hanning, istft, mel_filters, stft

    assert callable(stft)
    assert callable(istft)
    assert callable(mel_filters)
    assert callable(hanning)


def test_dsp_all_exports():
    """Verify __all__ exports work correctly."""
    from mlx_audio import dsp

    expected = [
        "hanning",
        "hamming",
        "blackman",
        "bartlett",
        "STR_TO_WINDOW_FN",
        "stft",
        "istft",
        "mel_filters",
        "integrated_loudness",
        "normalize_loudness",
        "normalize_peak",
    ]

    for name in expected:
        assert hasattr(dsp, name), f"Missing export: {name}"


@pytest.mark.parametrize("length", [1, 3, 7, 8, 9, 32])
def test_stft_reflect_matches_numpy(length):
    import mlx.core as mx

    from mlx_audio.dsp import stft

    samples = np.arange(1, length + 1, dtype=np.float32)
    padded = np.pad(samples, 8, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, 16)[::4]
    actual = stft(mx.array(samples), n_fft=16, hop_length=4, window=mx.ones(16))
    np.testing.assert_allclose(np.array(actual), np.fft.rfft(frames), atol=1e-5)


@pytest.mark.parametrize(
    "length, center", [(1, True), (3, True), (1600, True), (1600, False)]
)
def test_stft_mono_row_and_column_match_flat_audio(length, center):
    import mlx.core as mx

    from mlx_audio.dsp import stft

    samples = mx.arange(length, dtype=mx.float32)
    expected = stft(samples, n_fft=400, hop_length=160, center=center)
    stereo = mx.stack([samples, -samples], axis=1)
    for waveform in (
        samples[:, None],
        samples[None, :],
        stereo[:, :1],
        stereo[:, :1].T,
    ):
        actual = stft(waveform, n_fft=400, hop_length=160, center=center)
        assert actual.shape == expected.shape
        np.testing.assert_array_equal(np.array(actual), np.array(expected))


@pytest.mark.parametrize("shape", [(2, 1600), (1600, 2), (2, 3, 4)])
def test_stft_rejects_non_mono_input(shape):
    import mlx.core as mx

    from mlx_audio.dsp import stft

    with pytest.raises(ValueError, match="mono"):
        stft(mx.zeros(shape), n_fft=400, hop_length=160)


@pytest.mark.parametrize("shape", [(0,), (1, 0), (0, 1)])
def test_stft_rejects_empty_reflect_input(shape):
    import mlx.core as mx

    from mlx_audio.dsp import stft

    with pytest.raises(ValueError, match="empty"):
        stft(mx.zeros(shape))


def test_istft_cache_can_constrain_inverse_frames_to_window_envelope():
    import mlx.core as mx

    from mlx_audio.dsp import ISTFTCache, hanning

    rng = np.random.default_rng(0)
    real = mx.array(rng.normal(size=(2, 9, 8)).astype(np.float32) * 8.0)
    imag = mx.array(rng.normal(size=(2, 9, 8)).astype(np.float32) * 8.0)
    window = hanning(16, periodic=True).astype(mx.float32)
    cache = ISTFTCache()

    unconstrained = cache.istft(
        real,
        imag,
        n_fft=16,
        hop_length=4,
        win_length=16,
        window=window,
        center=False,
    )
    constrained = cache.istft(
        real,
        imag,
        n_fft=16,
        hop_length=4,
        win_length=16,
        window=window,
        center=False,
        constrain_value_range=True,
    )
    mx.eval(unconstrained, constrained)

    assert float(mx.max(mx.abs(unconstrained - constrained))) > 0.1
    assert float(mx.max(mx.abs(constrained))) <= 1.0 + 1e-6


def test_lfilter_fir_and_iir():
    """Verify the local lfilter recurrence for FIR and IIR filters."""
    from mlx_audio.dsp import lfilter

    x = np.array([1.0, 2.0, 4.0], dtype=np.float32)
    fir = lfilter([1.0, -0.5], [1.0], x)
    np.testing.assert_allclose(fir, [1.0, 1.5, 3.0])

    impulse = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    iir = lfilter([1.0], [1.0, -0.5], impulse)
    np.testing.assert_allclose(iir, [1.0, 0.5, 0.25, 0.125])


def test_utils_lazy_imports():
    """Verify utils.py uses lazy imports for TTS/STT/STS.

    Runs in subprocess to avoid interference with other tests.
    """
    code = """
import sys
from mlx_audio.utils import stft
assert "mlx_audio.tts.utils" not in sys.modules, "TTS utils was imported"
assert "mlx_audio.stt.utils" not in sys.modules, "STT utils was imported"
assert "mlx_audio.sts.utils" not in sys.modules, "STS utils was imported"
print("OK")
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"Lazy import failed: {result.stderr}"


def _sine(peak_dbfs, seconds, rate, freq=997.0):
    n = int(seconds * rate)
    return 10.0 ** (peak_dbfs / 20.0) * np.sin(2 * np.pi * freq * np.arange(n) / rate)


def test_k_weighting_matches_bs1770_coefficients():
    """The two K-weighting stages must equal the coefficients ITU-R BS.1770
    tabulates for 48 kHz in Table 1 (spherical head) and Table 2 (RLB)."""
    from mlx_audio.dsp import (
        _K_WEIGHT_HIGHPASS_FREQ,
        _K_WEIGHT_HIGHPASS_Q,
        _K_WEIGHT_SHELF_FREQ,
        _K_WEIGHT_SHELF_GAIN_DB,
        _K_WEIGHT_SHELF_Q,
        _biquad_coefficients,
    )

    shelf_b, shelf_a = _biquad_coefficients(
        _K_WEIGHT_SHELF_GAIN_DB,
        _K_WEIGHT_SHELF_Q,
        _K_WEIGHT_SHELF_FREQ,
        48000,
        "high_shelf",
    )
    np.testing.assert_allclose(
        shelf_b, [1.53512485958697, -2.69169618940638, 1.19839281085285], atol=1e-12
    )
    np.testing.assert_allclose(
        shelf_a, [1.0, -1.69065929318241, 0.73248077421585], atol=1e-12
    )

    pass_b, pass_a = _biquad_coefficients(
        0.0, _K_WEIGHT_HIGHPASS_Q, _K_WEIGHT_HIGHPASS_FREQ, 48000, "high_pass"
    )
    np.testing.assert_allclose(pass_b, [1.0, -2.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(
        pass_a, [1.0, -1.99004745483398, 0.99007225036621], atol=1e-12
    )

    # BS.1770 Note 1: the -0.691 constant cancels the K-weighting gain at 997 Hz,
    # so that gain has to be 0.691 dB.
    z = np.exp(-2j * np.pi * 997.0 / 48000)

    def gain_db(b, a):
        num = b[0] + b[1] * z + b[2] * z**2
        den = a[0] + a[1] * z + a[2] * z**2
        return 20.0 * np.log10(np.abs(num / den))

    total = gain_db(shelf_b, shelf_a) + gain_db(pass_b, pass_a)
    assert total == pytest.approx(0.691, abs=1e-3)


def test_integrated_loudness_matches_bs1770_997hz_anchor():
    """BS.1770: a 0 dB FS 997 Hz sine on one channel reads -3.01 LKFS, and the
    scale is 1 LKFS per dB."""
    from mlx_audio.dsp import integrated_loudness

    for peak_dbfs in (0.0, -20.0, -40.0):
        measured = integrated_loudness(_sine(peak_dbfs, 2.0, 48000), 48000)
        assert measured == pytest.approx(peak_dbfs - 3.01, abs=0.01)


def test_integrated_loudness_block_hop_11025hz():
    """At 44.1 kHz / 4 the 400 ms block is 4410 samples and the hop is
    round(1102.5) = 1102, so block starts are exact integer multiples of the
    hop (uniform spacing, no drift), and the 997 Hz anchor still holds."""
    from mlx_audio.dsp import integrated_loudness

    rate = 11025
    assert int(round(0.4 * rate)) == 4410
    assert int(round(0.4 * 0.25 * rate)) == 1102

    # -23 dB FS 997 Hz reads -23 - 3.01 LKFS; the K-weighting is redesigned
    # per rate from the analogue prototypes, which costs < 0.05 dB (48 kHz
    # reads -26.010, 44.1 kHz -26.007).
    measured = integrated_loudness(_sine(-23.0, 2.0, rate), rate)
    assert measured == pytest.approx(-23.0 - 3.01, abs=0.05)


def test_integrated_loudness_ignores_incomplete_final_block():
    """BS.1770: "Incomplete gating blocks at the end of the measurement interval
    are not used", so trailing samples that do not complete a block cannot move
    the reading and a steady tone measures the same at any length."""
    from mlx_audio.dsp import integrated_loudness

    rate = 24000
    tone = _sine(-23.0, 0.5, rate)
    reference = integrated_loudness(tone, rate)
    hop = int(0.4 * 0.25 * rate)
    for extra in (1, hop // 2, hop - 1):
        padded = np.concatenate([tone, _sine(-23.0, 0.5, rate)[:extra]])
        assert integrated_loudness(padded, rate) == pytest.approx(reference, abs=1e-12)

    readings = [
        integrated_loudness(_sine(-23.0, duration, rate), rate)
        for duration in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
    ]
    assert max(readings) - min(readings) < 0.01


def test_integrated_loudness_gates_quiet_passages():
    """The two-stage -70 LKFS / -10 LU gating keeps a loud programme's reading
    from being dragged down by quiet passages around it."""
    from mlx_audio.dsp import integrated_loudness

    rate = 24000
    loud = _sine(-23.0, 8.0, rate)

    # -60 dBFS sits above the -70 LKFS absolute threshold, so it is the relative
    # threshold that has to exclude it.
    quiet = _sine(-60.0, 2.0, rate)
    assert integrated_loudness(
        np.concatenate([quiet, loud, quiet]), rate
    ) == pytest.approx(integrated_loudness(loud, rate), abs=0.25)

    # Below the absolute threshold, pushing a passage even further down cannot
    # change the result at all.
    readings = [
        integrated_loudness(
            np.concatenate([_sine(peak, 2.0, rate), loud, _sine(peak, 2.0, rate)]),
            rate,
        )
        for peak in (-100.0, -140.0)
    ]
    assert readings[0] == pytest.approx(readings[1], abs=1e-7)


def test_normalize_loudness_reaches_target():
    """Normalizing to a target LUFS has to actually land on that target."""
    from mlx_audio.dsp import integrated_loudness, normalize_loudness

    rng = np.random.default_rng(0)
    mono = (rng.standard_normal(24000) * 0.02).astype(np.float64)

    measured = integrated_loudness(mono, 24000)
    normalized = normalize_loudness(mono, measured, -18.0)

    assert integrated_loudness(normalized, 24000) == pytest.approx(-18.0, abs=1e-9)
    np.testing.assert_allclose(
        normalized, mono * 10.0 ** ((-18.0 - measured) / 20.0), rtol=1e-12
    )


def test_normalize_peak_matches_reference_values():
    """Verify peak normalization matches fixed reference outputs."""
    from mlx_audio.dsp import normalize_peak

    data = np.linspace(-0.5, 0.5, 32, dtype=np.float64)
    normalized = normalize_peak(data, -1.0)

    assert np.max(np.abs(normalized)) == pytest.approx(0.8912509381337456, abs=1e-12)
    np.testing.assert_allclose(
        normalized[:5],
        np.array(
            [
                -0.8912509381337456,
                -0.8337508776089878,
                -0.77625081708423,
                -0.7187507565594722,
                -0.6612506960347144,
            ]
        ),
        atol=1e-12,
        rtol=0.0,
    )


def test_resample_rejects_energy_above_target_nyquist():
    """A tone just above the new Nyquist must be band-limited away, not aliased
    back into the signal. The previous Kaiser(5.0) default left a large residual
    in the top bins here (#24)."""
    from mlx_audio.utils import resample_audio

    orig, target = 24000, 16000
    t = np.arange(2 * orig) / orig
    tone = np.sin(2 * np.pi * 8200.0 * t).astype(np.float32)  # 200 Hz above Nyquist
    out = np.asarray(resample_audio(tone, orig, target))
    rms = float(np.sqrt(np.mean(out[400:-400] ** 2)))
    assert rms < 0.01  # sharp filter -> ~0; the old default left ~0.26


def test_resample_preserves_passband():
    """In-band tones pass with ~unit gain, including near the Nyquist edge where
    the old filter drooped (full-scale sine RMS == 1/sqrt(2) ~= 0.7071)."""
    from mlx_audio.utils import resample_audio

    orig, target = 24000, 16000
    t = np.arange(2 * orig) / orig
    for freq in (1000.0, 7000.0):
        tone = np.sin(2 * np.pi * freq * t).astype(np.float32)
        out = np.asarray(resample_audio(tone, orig, target))
        rms = float(np.sqrt(np.mean(out[400:-400] ** 2)))
        assert 0.70 < rms < 0.72


def test_resample_length_and_type():
    """Output length tracks the rate ratio and the return type matches input."""
    import mlx.core as mx

    from mlx_audio.utils import resample_audio

    x = np.zeros(24000, dtype=np.float32)
    out = resample_audio(x, 24000, 16000)
    assert isinstance(out, np.ndarray)
    assert abs(len(out) - 16000) <= 1

    out_mx = resample_audio(mx.array(x), 24000, 16000)
    assert isinstance(out_mx, mx.array)


def test_resample_noop_when_rates_equal():
    from mlx_audio.utils import resample_audio

    x = np.linspace(-1.0, 1.0, 100, dtype=np.float32)
    out = resample_audio(x, 16000, 16000)
    np.testing.assert_array_equal(np.asarray(out), x)


@pytest.mark.parametrize("orig", [24000, 44100, 48000])
@pytest.mark.parametrize("known_length", [True, False])
def test_chunked_resample_matches_whole_buffer(orig, known_length):
    from mlx_audio.resample import resample_audio_chunks
    from mlx_audio.utils import resample_audio

    target = 16000
    rng = np.random.default_rng(orig)
    audio = rng.normal(0.0, 0.1, size=(2 * orig + 137, 2)).astype(np.float32)
    chunk_sizes = (137, 997, 4096, 53, 1201)

    def chunks():
        start = 0
        chunk_index = 0
        while start < len(audio):
            end = start + chunk_sizes[chunk_index % len(chunk_sizes)]
            yield audio[start:end]
            start = end
            chunk_index += 1

    expected = resample_audio(audio, orig, target, axis=0)
    actual = resample_audio_chunks(
        chunks(),
        orig,
        target,
        len(audio) if known_length else None,
        chunk_duration_seconds=0.025,
    )

    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("orig", [8000, 16000, 44100])
@pytest.mark.parametrize("known_length", [True, False])
def test_chunked_resample_stops_at_max_output_frames(orig, known_length):
    from mlx_audio.resample import resample_audio_chunks
    from mlx_audio.utils import resample_audio

    target = 16000
    rng = np.random.default_rng(orig)
    audio = rng.normal(0.0, 0.1, size=(10 * orig, 2)).astype(np.float32)
    consumed = 0

    def chunks():
        nonlocal consumed
        for start in range(0, len(audio), orig // 10):
            consumed += 1
            yield audio[start : start + orig // 10]

    expected = resample_audio(audio, orig, target, axis=0)[:target]
    actual = resample_audio_chunks(
        chunks(),
        orig,
        target,
        len(audio) if known_length else None,
        max_output_frames=target,
    )

    np.testing.assert_array_equal(actual, expected)
    if orig == target:
        assert consumed == 10
    else:
        assert consumed <= 20


def test_integrated_loudness_validation_matches_previous_behavior():
    """Verify the public helper keeps the old validation semantics."""
    from mlx_audio.dsp import integrated_loudness

    with pytest.raises(ValueError, match="Data must be floating point."):
        integrated_loudness(np.arange(10, dtype=np.int16), 24000)

    with pytest.raises(
        ValueError, match="Audio must have length greater than the block size."
    ):
        integrated_loudness(np.zeros(100, dtype=np.float64), 24000)


@pytest.mark.parametrize("name", ["hann", "hamming", "blackman", "bartlett"])
def test_stft_named_window_is_periodic(name):
    """A window given by name must be the periodic (DFT-even) one, as torch.stft
    with torch.<name>_window and librosa.stft use, and as istft builds."""
    import mlx.core as mx

    from mlx_audio.dsp import stft

    n_fft, hop = 16, 4
    rng = np.random.default_rng(0)
    x = rng.standard_normal(64).astype(np.float32)

    reference_window = {
        "hann": np.hanning,
        "hamming": np.hamming,
        "blackman": np.blackman,
        "bartlett": np.bartlett,
    }[name](n_fft + 1)[:-1]
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    expected = np.fft.rfft(frames * reference_window, axis=-1)

    actual = np.asarray(
        stft(mx.array(x), n_fft=n_fft, hop_length=hop, window=name, center=False)
    )
    np.testing.assert_allclose(actual, expected, atol=1e-4)


@pytest.mark.parametrize("name", ["hann", "hanning", "hamming", "blackman", "bartlett"])
def test_single_sample_window_has_unit_gain(name):
    import mlx.core as mx

    from mlx_audio.dsp import STR_TO_WINDOW_FN, istft, stft

    for periodic in (False, True):
        window = STR_TO_WINDOW_FN[name](1, periodic=periodic)
        np.testing.assert_array_equal(np.asarray(window), [1.0])

    x = mx.ones(8)
    spec = stft(x, n_fft=8, hop_length=1, win_length=1, window=name)
    np.testing.assert_allclose(np.abs(np.asarray(spec)), 1.0, atol=1e-6)

    recon = istft(spec.T, hop_length=1, win_length=1, window=name, normalized=True)
    np.testing.assert_allclose(np.asarray(recon), np.asarray(x), atol=1e-6)


@pytest.mark.parametrize("precise", [False, True])
def test_mel_filters_can_be_reused_across_threads(precise):
    import mlx.core as mx

    from mlx_audio.dsp import mel_filters

    def filters():
        return mel_filters(
            16000, 400, 80, norm="slaney", mel_scale=None, precise=precise
        )

    def populate_cache():
        device = mx.cpu if precise else mx.default_device()
        with mx.stream(mx.new_stream(device)):
            return filters()

    mel_filters.cache_clear()
    with ThreadPoolExecutor(max_workers=1) as worker:
        first = worker.submit(populate_cache).result()

    # The worker has exited before the first use of the cached filterbank.
    cached = filters()
    assert cached is first
    assert np.isfinite(np.asarray(cached)).all()


def test_log_mel_spectrogram_uses_periodic_hann_window():
    """log_mel_spectrogram must build its Hann window with periodic=True (the
    DFT-even window), matching openai-whisper's torch.hann_window(N_FFT) and
    Hugging Face transformers' WhisperFeatureExtractor."""
    import mlx.core as mx

    from mlx_audio.dsp import hanning, mel_filters, stft
    from mlx_audio.stt.models.whisper.audio import (
        HOP_LENGTH,
        N_FFT,
        SAMPLE_RATE,
        log_mel_spectrogram,
    )

    rng = np.random.default_rng(0)
    audio = rng.standard_normal(SAMPLE_RATE).astype(np.float32) * 0.1

    actual = np.asarray(log_mel_spectrogram(audio))

    def _reference(periodic):
        audio_mx = mx.array(audio)
        window = hanning(N_FFT, periodic=periodic)
        freqs = stft(audio_mx, window=window, n_fft=N_FFT, hop_length=HOP_LENGTH)
        magnitudes = freqs[:-1, :].abs().square()
        filters = mel_filters(SAMPLE_RATE, N_FFT, 80, norm="slaney", mel_scale=None)
        mel_spec = magnitudes @ filters.T
        log_spec = mx.maximum(mel_spec, 1e-10).log10()
        log_spec = mx.maximum(log_spec, log_spec.max() - 8.0)
        return np.asarray((log_spec + 4.0) / 4.0)

    np.testing.assert_allclose(actual, _reference(periodic=True), atol=1e-6)
    assert not np.allclose(actual, _reference(periodic=False), atol=1e-3)


# torchaudio 2.8.0 in float64: functional.resample(x.double(), orig, target) of the
# broadband signal below. In float32, torchaudio's own kernel drifts by up to 2e-5
# at 499 -> 500. 24000 -> 44100 checks the chunk boundaries at 65536 and 131072.
_SINC_EXPECTED = {
    (499, 500, 499): {
        0: [-0.3124536, -0.005088031, 0.3010581, -0.388916]
        + [-0.09231661, 0.2225614, -0.4652202, -0.180068],
        246: [-0.281015, 0.3780479, 0.006857441, -0.3535656]
        + [0.2936403, -0.06919065, -0.4379988, 0.2211303],
        492: [0.1187831, 0.4067028, -0.2859417, 0.0339388]
        + [0.3272217, -0.3622061, -0.05447907, 0.2518446],
    },
    (24000, 44100, 100000): {
        65532: [0.4391935, 0.2545428, -0.1737369, -0.3737972]
        + [-0.1240276, 0.2692448, 0.3231706, -0.03371502],
        131068: [0.01149851, -0.3420646, -0.2822477, 0.1125591]
        + [0.3575754, 0.1522769, -0.2758373, -0.4551273],
        183742: [-0.2695291, -0.4862789, -0.3004324, -0.05346608]
        + [0.09502418, 0.303336, 0.4518884, 0.2868194],
    },
    (44099, 44100, 44099): {
        0: [-0.3124536, -0.003734352, 0.2995632, -0.3916828]
        + [-0.08586589, 0.2176543, -0.4685035, -0.1740571],
        22050: [0.06835812, -0.2961382, 0.3518103, -0.01260425]
        + [-0.3783772, 0.2816107, -0.1278659, -0.3787352],
        44092: [-0.00242004, 0.3037639, -0.3899877, -0.08303412]
        + [0.2216083, -0.4687993, -0.1667318, 0.1435289],
    },
}


def _broadband(length):
    n = np.arange(length, dtype=np.int64)
    return (((20077 * n + 12345) % 65536 - 32768) // 2 / 32768).astype(np.float32)


@pytest.mark.parametrize("orig,target,length", list(_SINC_EXPECTED))
def test_sinc_resample_matches_torchaudio(orig, target, length):
    import mlx.core as mx

    from mlx_audio.resample import sinc_resample

    out = np.array(sinc_resample(mx.array(_broadband(length)), orig, target))

    assert out.shape == (-(-length * target // orig),)
    for start, values in _SINC_EXPECTED[orig, target, length].items():
        np.testing.assert_allclose(out[start : start + 8], values, atol=1e-6)


def test_sinc_resample_memory_follows_the_signal():
    import mlx.core as mx

    from mlx_audio.resample import sinc_resample

    x = mx.array(_broadband(44099))
    mx.eval(x)
    mx.reset_peak_memory()
    before = mx.get_active_memory()
    mx.eval(sinc_resample(x, 44099, 44100))
    # torchaudio's dense kernel for 44099 -> 44100 alone takes 7.8 GB.
    assert mx.get_peak_memory() - before < 32 * 1024 * 1024


def test_normalize_loudness_silence_stays_finite():
    """-inf LUFS input (silence) must not turn into an inf gain * 0 = NaN."""
    from mlx_audio.dsp import integrated_loudness, normalize_loudness

    silence = np.zeros(24000, dtype=np.float64)
    measured = integrated_loudness(silence, 24000)
    assert not np.isfinite(measured)

    normalized = normalize_loudness(silence, measured, -18.0)
    assert np.isfinite(normalized).all()
    np.testing.assert_array_equal(normalized, silence)


def test_normalize_loudness_nan_input_loudness_stays_finite():
    from mlx_audio.dsp import normalize_loudness

    data = np.linspace(-0.5, 0.5, 32, dtype=np.float64)
    normalized = normalize_loudness(data, float("nan"), -18.0)
    assert np.isfinite(normalized).all()
    np.testing.assert_array_equal(normalized, data)


def test_normalize_peak_silence_stays_finite():
    """A zero peak divides by zero and yields NaN without a guard."""
    from mlx_audio.dsp import normalize_peak

    silence = np.zeros(128, dtype=np.float64)
    normalized = normalize_peak(silence, -1.0)
    assert np.isfinite(normalized).all()
    np.testing.assert_array_equal(normalized, silence)


def test_normalize_peak_empty_input():
    from mlx_audio.dsp import normalize_peak

    empty = np.zeros(0, dtype=np.float64)
    normalized = normalize_peak(empty, -1.0)
    assert normalized.size == 0


def test_normalize_loudness_empty_input():
    from mlx_audio.dsp import normalize_loudness

    empty = np.zeros(0, dtype=np.float64)
    normalized = normalize_loudness(empty, -30.0, -18.0)
    assert normalized.size == 0


@pytest.mark.parametrize(
    "num_samples, window_size, window_shift, expected",
    [
        (
            10,
            6,
            2,
            [
                [1, 0, 0, 1, 2, 3],
                [0, 1, 2, 3, 4, 5],
                [2, 3, 4, 5, 6, 7],
                [4, 5, 6, 7, 8, 9],
                [6, 7, 8, 9, 9, 8],
            ],
        ),
        (3, 8, 2, [[2, 1, 0, 0, 1, 2, 2, 1], [0, 0, 1, 2, 2, 1, 0, 0]]),
        (10, 2, 4, [[1, 2], [5, 6], [9, 9]]),
    ],
)
def test_strided_kaldi_reflects_edges_like_kaldi(
    num_samples, window_size, window_shift, expected
):
    import mlx.core as mx

    from mlx_audio.dsp import _get_strided_kaldi

    frames = _get_strided_kaldi(
        mx.arange(num_samples), window_size, window_shift, snip_edges=False
    )
    np.testing.assert_array_equal(np.array(frames), expected)


def _kaldi_fbank_reference(x, sample_rate, win, hop, num_mels, snip_edges):
    n = len(x)
    if snip_edges:
        starts = np.arange(1 + (n - win) // hop) * hop
    else:
        starts = np.arange((n + hop // 2) // hop) * hop + hop // 2 - win // 2
    idx = (starts[:, None] + np.arange(win)) % (2 * n)
    frames = x[np.where(idx < n, idx, 2 * n - 1 - idx)].astype(np.float64)
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1].copy()
    frames[:, 0] *= 1 - 0.97
    frames *= np.hamming(win)

    n_fft = 1 << (win - 1).bit_length()
    power = np.abs(np.fft.rfft(frames, n=n_fft)) ** 2

    def mel(f):
        return 1127.0 * np.log1p(f / 700.0)

    low, high = mel(20.0), mel(sample_rate / 2)
    delta = (high - low) / (num_mels + 1)
    left = low + np.arange(num_mels)[:, None] * delta
    center, right = left + delta, left + 2 * delta
    bins = mel(sample_rate / n_fft * np.arange(n_fft // 2))
    banks = np.maximum(
        0.0,
        np.minimum((bins - left) / (center - left), (right - bins) / (right - center)),
    )
    energies = power[:, : n_fft // 2] @ banks.T
    return np.log(np.maximum(energies, np.finfo(np.float32).eps))


@pytest.mark.parametrize("snip_edges", [True, False])
@pytest.mark.parametrize(
    "sample_rate, win, hop, num_mels", [(16000, 400, 160, 80), (48000, 1920, 384, 60)]
)
def test_compute_fbank_kaldi_matches_kaldi_hamming(
    sample_rate, win, hop, num_mels, snip_edges
):
    import mlx.core as mx

    from mlx_audio.dsp import compute_fbank_kaldi

    x = np.random.default_rng(0).standard_normal(sample_rate // 2).astype(np.float32)
    expected = _kaldi_fbank_reference(x, sample_rate, win, hop, num_mels, snip_edges)
    # The GPU mel projection can use TF32 products. Keep the strict CPU check.
    devices = [mx.cpu, mx.gpu] if mx.metal.is_available() else [mx.cpu]
    for device in devices:
        with mx.stream(device):
            fbank = compute_fbank_kaldi(
                mx.array(x),
                sample_rate=sample_rate,
                win_len=win,
                win_inc=hop,
                num_mels=num_mels,
                dither=0.0,
                snip_edges=snip_edges,
            )
            atol = 2e-3 if device == mx.gpu else 1e-3
            np.testing.assert_allclose(np.array(fbank), expected, atol=atol, rtol=0)


def test_compute_fbank_kaldi_uses_exact_sample_counts():
    import mlx.core as mx

    from mlx_audio.dsp import compute_fbank_kaldi

    num_samples = 441000
    x = np.random.default_rng(0).standard_normal(num_samples).astype(np.float32)
    fbank = compute_fbank_kaldi(
        mx.array(x), sample_rate=44100, win_len=1536, win_inc=384, dither=0.0
    )
    assert fbank.shape == (1 + (num_samples - 1536) // 384, 60)


@pytest.mark.parametrize("win_length,expected_odd", [(4, 3), (6, 5), (8, 7)])
@pytest.mark.parametrize("mode", ["edge", "constant"])
def test_compute_deltas_kaldi_even_win_length(win_length, expected_odd, mode):
    """Even win_length uses n = (win_length - 1) // 2 and kernel width 2 * n + 1."""
    import mlx.core as mx

    from mlx_audio.dsp import compute_deltas_kaldi

    rng = np.random.default_rng(11)
    specgram = mx.array(rng.standard_normal((2, 6, 12)).astype(np.float32))
    actual = compute_deltas_kaldi(specgram, win_length=win_length, mode=mode)
    expected = compute_deltas_kaldi(specgram, win_length=expected_odd, mode=mode)
    assert actual.shape == specgram.shape
    np.testing.assert_allclose(np.array(actual), np.array(expected), atol=1e-6, rtol=0)


@pytest.mark.parametrize("shape", [(4, 0), (0, 8), (2, 4, 0)])
@pytest.mark.parametrize("mode", ["edge", "constant"])
def test_compute_deltas_kaldi_empty_input(shape, mode):
    """Empty spectrograms preserve shape and dtype instead of raising on reshape."""
    import mlx.core as mx

    from mlx_audio.dsp import compute_deltas_kaldi

    specgram = mx.zeros(shape, dtype=mx.float32)
    actual = compute_deltas_kaldi(specgram, win_length=5, mode=mode)
    assert actual.shape == shape
    assert actual.dtype == specgram.dtype


@pytest.mark.parametrize(
    "shape,win_length", [((3, 1), 5), ((2, 3, 4), 8), ((3, 33), 21), ((60, 496), 5)]
)
@pytest.mark.parametrize("mode", ["edge", "constant"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_compute_deltas_kaldi_matches_reference(shape, win_length, mode, dtype):
    import mlx.core as mx

    from mlx_audio.dsp import compute_deltas_kaldi

    frames = np.random.default_rng(42).standard_normal(
        (*shape[:-2], shape[-1], shape[-2])
    )
    spec = frames.astype(dtype).swapaxes(-1, -2)
    radius = (win_length - 1) // 2
    padding = [(0, 0)] * (spec.ndim - 1) + [(radius, radius)]
    padded = np.pad(spec.astype(np.float64), padding, mode=mode)
    expected = np.zeros(shape, dtype=np.float64)
    for i in range(1, radius + 1):
        left = padded[..., radius - i : radius - i + shape[-1]]
        right = padded[..., radius + i : radius + i + shape[-1]]
        expected += i * (right - left)
    expected /= 2 * sum(i * i for i in range(1, radius + 1))

    actual = compute_deltas_kaldi(
        mx.array(frames.astype(dtype)).swapaxes(-1, -2), win_length, mode
    )
    assert actual.shape == shape
    assert actual.dtype == mx.array(spec).dtype
    np.testing.assert_allclose(
        np.array(actual), expected, atol=2e-3 if dtype == np.float16 else 1e-6, rtol=0
    )


def test_compute_deltas_kaldi_vmap():
    import mlx.core as mx

    from mlx_audio.dsp import compute_deltas_kaldi

    spec = mx.arange(48, dtype=mx.float32).reshape(2, 3, 8)
    actual = mx.vmap(compute_deltas_kaldi)(spec)
    np.testing.assert_allclose(np.array(actual), np.array(compute_deltas_kaldi(spec)))
