"""Reference numpy front end for Navya: resampling, NeMo-matching log-mel features, greedy CTC decode.

The JavaScript front end (site/navya.js) is a line-by-line port of this file.

NeMo AudioToMelSpectrogramPreprocessor (inference mode) does, in order:
  1. pre-emphasis   y[0] = x[0], y[t] = x[t] - 0.97 x[t-1]
  2. torch.stft     n_fft 512, hop 160, win 400 symmetric hann zero-padded (centred) to 512,
                    center=True with reflect padding of n_fft//2 on both sides
  3. power          |X|^2
  4. mel            librosa slaney filterbank (80 x 257), fmin 0, fmax 8000
  5. log            log(mel + 2^-24)
  6. per_feature    (x - mean_t) / (std_t(unbiased) + 1e-5), over the valid frames
Frames = 1 + len // hop. No dither at inference.
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np
import numpy.typing as npt

SR = 16000
N_FFT = 512
WIN = 400
HOP = 160
N_MELS = 80
PREEMPH = 0.97
LOG_GUARD = 2.0 ** -24
STD_EPS = 1e-5


# --- mel filterbank (librosa.filters.mel, htk=False, norm="slaney") -----------------------------
def _hz_to_mel(f: float) -> float:
    f_sp = 200.0 / 3
    min_log_hz, min_log_mel, logstep = 1000.0, 1000.0 / f_sp, math.log(6.4) / 27.0
    return f / f_sp if f < min_log_hz else min_log_mel + math.log(f / min_log_hz) / logstep


def _mel_to_hz(m: float) -> float:
    f_sp = 200.0 / 3
    min_log_hz, min_log_mel, logstep = 1000.0, 1000.0 / f_sp, math.log(6.4) / 27.0
    return f_sp * m if m < min_log_mel else min_log_hz * math.exp(logstep * (m - min_log_mel))


def mel_filterbank(sr: int = SR, n_fft: int = N_FFT, n_mels: int = N_MELS, fmin: float = 0.0,
                   fmax: Optional[float] = None) -> npt.NDArray[np.float32]:
    fmax = fmax or sr / 2
    n_bins = n_fft // 2 + 1
    fft_freqs = np.linspace(0, sr / 2, n_bins)
    lo, hi = _hz_to_mel(fmin), _hz_to_mel(fmax)
    mel_f = np.array([_mel_to_hz(lo + (hi - lo) * i / (n_mels + 1)) for i in range(n_mels + 2)])
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fft_freqs[None, :]
    w = np.zeros((n_mels, n_bins))
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        w[i] = np.maximum(0, np.minimum(lower, upper))
    w *= (2.0 / (mel_f[2:n_mels + 2] - mel_f[:n_mels]))[:, None]
    return w.astype(np.float32)


def window() -> npt.NDArray[np.float64]:
    # torch.hann_window(400, periodic=False), zero-padded centred to n_fft
    n = np.arange(WIN)
    w = 0.5 - 0.5 * np.cos(2 * np.pi * n / (WIN - 1))
    out = np.zeros(N_FFT)
    left = (N_FFT - WIN) // 2
    out[left:left + WIN] = w
    return out


_FB: Optional[npt.NDArray[np.float64]] = None
_WIN: Optional[npt.NDArray[np.float64]] = None


def features(audio: npt.ArrayLike) -> npt.NDArray[np.float32]:
    """audio: float array at 16 kHz in [-1, 1]. Returns float32 [80, T]."""
    global _FB, _WIN
    if _FB is None or _WIN is None:
        _FB, _WIN = mel_filterbank().astype(np.float64), window()
    x = np.asarray(audio, dtype=np.float64)
    x = np.concatenate([x[:1], x[1:] - PREEMPH * x[:-1]])
    pad = N_FFT // 2
    xp = np.pad(x, (pad, pad), mode="reflect")
    n_frames = 1 + len(x) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = xp[idx] * _WIN[None, :]
    spec = np.fft.rfft(frames, n=N_FFT, axis=1)
    power = spec.real ** 2 + spec.imag ** 2  # [T, 257]
    mel = np.log(power @ _FB.T + LOG_GUARD).T  # [80, T]
    mean = mel.mean(axis=1, keepdims=True)
    std = mel.std(axis=1, ddof=1, keepdims=True) + STD_EPS
    return ((mel - mean) / std).astype(np.float32)


# --- resampler (same algorithm as the browser) ---------------------------------------------------
def resample(x: npt.ArrayLike, sr_in: float, sr_out: float = SR, zeros: int = 16) -> npt.NDArray[np.float64]:
    """Windowed-sinc resampler, arbitrary ratio, computed in float64. Mirrors resample() in navya.js."""
    x = np.asarray(x, dtype=np.float64)
    if sr_in == sr_out:
        return x
    ratio = sr_out / sr_in
    fc = min(1.0, ratio) * 0.95  # cutoff, relative to input Nyquist
    half = math.ceil(zeros / fc)  # half filter width in input samples
    n_out = int(math.floor(len(x) * ratio))
    out = np.empty(n_out)
    step = 4096
    for s in range(0, n_out, step):
        n = np.arange(s, min(s + step, n_out))
        t = n / ratio
        base = np.floor(t).astype(np.int64)
        k = base[:, None] + np.arange(-half + 1, half + 1)[None, :]
        d = t[:, None] - k
        u = d * fc
        h = fc * np.sinc(u) * (0.5 + 0.5 * np.cos(np.pi * np.clip(d / half, -1, 1)))
        valid = (k >= 0) & (k < len(x))
        xv = np.where(valid, x[np.clip(k, 0, len(x) - 1)], 0.0)
        out[n] = (xv * h).sum(axis=1)
    return out


# --- decoding ------------------------------------------------------------------------------------
def greedy_ctc(logprobs: npt.NDArray[Any], length: int, blank: int) -> list[int]:
    ids = logprobs[:length].argmax(-1)
    out: list[int] = []
    prev = -1
    for i in ids:
        i = int(i)
        if i != prev and i != blank:
            out.append(i)
        prev = i
    return out


def detok(ids: Sequence[int], vocab: Sequence[str]) -> str:
    # same as the browser: join pieces, U+2581 -> space; <unk> dropped
    s = "".join(vocab[i] for i in ids if vocab[i] != "<unk>")
    return " ".join(s.replace("▁", " ").split())


CHUNK_S = 60


def transcribe(session: Any, audio16k: npt.NDArray[Any], vocab: Sequence[str]) -> tuple[str, list[int]]:
    """Chunk at 60 s (the exported positional table covers 64 s), run ONNX, greedy decode."""
    blank = len(vocab)
    ids: list[int] = []
    n = CHUNK_S * SR
    for s in range(0, max(len(audio16k), 1), n):
        seg = audio16k[s:s + n]
        if len(seg) < HOP * 2:
            continue
        f = features(seg)[None]
        lp, ln = session.run(None, {"audio_signal": f, "length": np.array([f.shape[2]], dtype=np.int64)})
        ids += greedy_ctc(lp[0], int(ln[0]), blank)
    return detok(ids, vocab), ids
