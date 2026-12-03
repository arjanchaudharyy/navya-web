"""Unit tests for the numpy reference front end (box/navya_fe.py)."""
import math
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

import navya_fe as fe


def tone(freq: float, sr: int, seconds: float, amp: float = 0.5) -> npt.NDArray[np.float64]:
    t = np.arange(int(sr * seconds)) / sr
    return amp * np.sin(2 * np.pi * freq * t)


# --- mel scale and filterbank ---------------------------------------------------------------------
def test_mel_scale_is_linear_below_1khz_and_log_above() -> None:
    assert fe._hz_to_mel(200.0) == pytest.approx(3.0)
    assert fe._hz_to_mel(1000.0) == pytest.approx(15.0)
    # 6.4 times 1 kHz is 27 mel steps above 1 kHz in the slaney scale
    assert fe._hz_to_mel(6400.0) == pytest.approx(15.0 + 27.0)


@pytest.mark.parametrize("hz", [0.0, 50.0, 440.0, 999.0, 1000.0, 3000.0, 8000.0])
def test_mel_round_trip(hz: float) -> None:
    assert fe._mel_to_hz(fe._hz_to_mel(hz)) == pytest.approx(hz, abs=1e-9)


def test_mel_filterbank_shape_and_triangles() -> None:
    fb = fe.mel_filterbank()
    assert fb.shape == (fe.N_MELS, fe.N_FFT // 2 + 1)
    assert fb.dtype == np.float32
    assert (fb >= 0).all()
    assert (fb.sum(axis=1) > 0).all(), "every mel filter must cover at least one FFT bin"
    peaks = fb.argmax(axis=1)
    assert (np.diff(peaks) >= 0).all(), "filter centres must rise with the mel index"
    # slaney norm: each triangle has area 2 / (f_hi - f_lo) * (f_hi - f_lo) / 2 = 1 in Hz units
    hz_per_bin = (fe.SR / 2) / (fe.N_FFT // 2)
    areas = fb.sum(axis=1) * hz_per_bin
    # narrow low filters cover few bins, so their discrete area is rougher
    assert areas == pytest.approx(np.ones(fe.N_MELS), rel=0.12)
    assert areas[40:] == pytest.approx(np.ones(fe.N_MELS - 40), rel=0.02)


def test_window_is_symmetric_hann_centred_in_fft_frame() -> None:
    w = fe.window()
    left = (fe.N_FFT - fe.WIN) // 2
    assert w.shape == (fe.N_FFT,)
    assert (w[:left] == 0).all() and (w[left + fe.WIN:] == 0).all()
    core = w[left:left + fe.WIN]
    assert core[0] == pytest.approx(0.0) and core[-1] == pytest.approx(0.0)
    np.testing.assert_allclose(core, core[::-1], atol=1e-12)
    assert core.max() == pytest.approx(1.0, abs=1e-4)


# --- features ------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", [320, 16000, 16001, 23999])
def test_feature_frame_count(n: int) -> None:
    rng = np.random.default_rng(0)
    f = fe.features(0.1 * rng.standard_normal(n))
    assert f.shape == (fe.N_MELS, 1 + n // fe.HOP)
    assert f.dtype == np.float32


def test_features_are_normalised_per_mel_bin() -> None:
    rng = np.random.default_rng(1)
    f = fe.features(0.1 * rng.standard_normal(32000)).astype(np.float64)
    np.testing.assert_allclose(f.mean(axis=1), 0.0, atol=1e-5)
    np.testing.assert_allclose(f.std(axis=1, ddof=1), 1.0, atol=1e-3)


def test_features_ignore_input_gain() -> None:
    # per-feature normalisation removes a constant gain (up to the tiny log guard)
    x = 0.5 * np.random.default_rng(2).standard_normal(fe.SR)
    np.testing.assert_allclose(fe.features(x), fe.features(2 * x), atol=5e-3)
    # but it is not blind to the signal: a different signal gives different features
    assert np.abs(fe.features(x) - fe.features(tone(440, fe.SR, 1.0) + 0.1 * x)).max() > 0.5


def test_features_are_deterministic() -> None:
    x = tone(300, fe.SR, 0.5)
    np.testing.assert_array_equal(fe.features(x), fe.features(x.copy()))


# --- resampler -----------------------------------------------------------------------------------
def test_resample_same_rate_is_identity() -> None:
    x = np.arange(10, dtype=np.float32)
    y = fe.resample(x, fe.SR)
    assert y.dtype == np.float64
    np.testing.assert_array_equal(y, x)


@pytest.mark.parametrize("sr_in", [8000, 22050, 44100, 48000])
def test_resample_length(sr_in: int) -> None:
    x = np.zeros(sr_in * 2 + 7)
    assert len(fe.resample(x, sr_in)) == math.floor(len(x) * fe.SR / sr_in)


@pytest.mark.parametrize("sr_in", [8000, 44100, 48000])
def test_resample_keeps_in_band_tone(sr_in: int) -> None:
    y = fe.resample(tone(1000, sr_in, 1.0), sr_in)
    want = tone(1000, fe.SR, 1.0)[: len(y)]
    mid = slice(2000, len(y) - 2000)  # skip the filter edges
    np.testing.assert_allclose(y[mid], want[mid], atol=0.02)


def test_resample_removes_tone_above_new_nyquist() -> None:
    y = fe.resample(tone(12000, 48000, 1.0), 48000)  # 12 kHz cannot exist at 16 kHz
    assert np.abs(y[2000:-2000]).max() < 0.01


# --- decoding ------------------------------------------------------------------------------------
def onehot(ids: list[int], vocab_plus_blank: int) -> npt.NDArray[np.float32]:
    lp = np.full((len(ids), vocab_plus_blank), -10.0, dtype=np.float32)
    lp[np.arange(len(ids)), ids] = 0.0
    return lp


def test_greedy_ctc_collapses_repeats_and_drops_blanks() -> None:
    blank = 4
    lp = onehot([1, 1, blank, 1, 2, 2, blank, blank, 3, 3], 5)
    assert fe.greedy_ctc(lp, len(lp), blank) == [1, 1, 2, 3]


def test_greedy_ctc_stops_at_length() -> None:
    blank = 4
    lp = onehot([1, 2, 3, 0], 5)
    assert fe.greedy_ctc(lp, 2, blank) == [1, 2]


def test_detok_joins_pieces_and_drops_unk() -> None:
    vocab = ["<unk>", "▁नमस्", "ते", "▁संसार", "▁"]
    assert fe.detok([1, 2, 0, 3], vocab) == "नमस्ते संसार"
    assert fe.detok([4, 4, 1, 4], vocab) == "नमस्"
    assert fe.detok([], vocab) == ""


class FakeSession:
    """Stands in for onnxruntime.InferenceSession: emits token (call index) once per chunk."""

    def __init__(self, vocab_size: int) -> None:
        self.calls: list[int] = []
        self.v = vocab_size

    def run(self, _outputs: Any, feeds: dict[str, Any]) -> tuple[npt.NDArray[np.float32], npt.NDArray[Any]]:
        f = feeds["audio_signal"]
        assert f.dtype == np.float32 and f.shape[1] == fe.N_MELS
        assert feeds["length"].tolist() == [f.shape[2]]
        self.calls.append(f.shape[2])
        t_out = f.shape[2] // 8 + 1
        lp = np.full((1, t_out, self.v + 1), -10.0, dtype=np.float32)
        lp[0, :, self.v] = 0.0  # blank everywhere
        lp[0, 0, len(self.calls)] = 1.0  # one token per chunk
        return lp, np.array([t_out])


def test_transcribe_chunks_at_60_seconds_and_skips_tiny_tail() -> None:
    vocab = ["<unk>", "▁a", "▁b", "▁c", "▁d"]
    sess = FakeSession(len(vocab))
    n = 2 * fe.CHUNK_S * fe.SR + fe.HOP  # two full chunks plus a tail shorter than 2 hops
    text, ids = fe.transcribe(sess, np.zeros(n), vocab)
    assert len(sess.calls) == 2
    assert sess.calls[0] == 1 + fe.CHUNK_S * fe.SR // fe.HOP
    assert ids == [1, 2]
    assert text == "a b"


def test_transcribe_empty_audio() -> None:
    sess = FakeSession(3)
    assert fe.transcribe(sess, np.zeros(0), ["<unk>", "a", "b"]) == ("", [])
    assert sess.calls == []
