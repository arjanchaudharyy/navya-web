#!/usr/bin/env python3
"""Write small synthetic WAV clips and their numpy reference features for test/features_check.mjs.

The real test clips (NepTel audio) are not in the repo. These clips need only numpy and the standard
library, so CI can compare the JS front end with box/navya_fe.py without any download.

    python test/make_synth_clips.py <out_dir>
    NAVYA_CLIPS=<out_dir> node test/features_check.mjs
"""
import os
import sys
import wave

import numpy as np
import numpy.typing as npt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "box"))
import navya_fe  # noqa: E402

# (name, sample rate, channels, seconds)
CLIPS = [("tone16k.wav", 16000, 1, 1.5), ("chirp44k.wav", 44100, 1, 2.0),
         ("noise8k.wav", 8000, 1, 1.0), ("stereo48k.wav", 48000, 2, 1.2)]


def signal(sr: int, channels: int, seconds: float, seed: int) -> npt.NDArray[np.int16]:
    """Speech-like test signal: a few tones, a chirp and noise, as int16 [n, channels]."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * seconds)) / sr
    chans = []
    for c in range(channels):
        x = 0.3 * np.sin(2 * np.pi * (220 + 110 * c) * t) + 0.2 * np.sin(2 * np.pi * (300 + 900 * t) * t)
        x += 0.05 * rng.standard_normal(len(t))
        chans.append(x * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)))  # syllable-rate envelope
    return np.round(np.clip(np.stack(chans, 1), -1, 1) * 32767).astype(np.int16)


def write_clip(path: str, pcm: npt.NDArray[np.int16], sr: int) -> None:
    with wave.open(path, "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.astype("<i2").tobytes())


def main(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for i, (name, sr, channels, seconds) in enumerate(CLIPS):
        pcm = signal(sr, channels, seconds, seed=i)
        write_clip(os.path.join(out_dir, name), pcm, sr)
        x = (pcm.astype(np.float32) / 32768).mean(1)  # same decode as parseWav in site/navya.js
        f = navya_fe.features(navya_fe.resample(x, sr))
        f.tofile(os.path.join(out_dir, f"ref_features_{name}.f32"))
        print(name, sr, "Hz", channels, "ch ->", f.shape[1], "frames")


if __name__ == "__main__":
    main(sys.argv[1])
