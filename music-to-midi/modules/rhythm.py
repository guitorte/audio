"""Beats, metre and downbeat of a song, for the workbench's export and package.

``remi`` used to assume 4/4 with the first detected beat as beat 1. Here the beat tracker's
output gets a metre and a downbeat: the user's, or a guess from the audio that says how sure it is.

A rhythm is a small JSON-friendly dict (``rhythm.json`` in the project)::

    beats          detected beats, seconds
    bpm            tracked pulse (beats per minute)
    meter          "4/4", "3/4", "2/4", "6/8" or "12/8"
    per_bar        tracked beats per bar
    subdiv         16th notes per tracked beat
    first          index in ``beats`` of the first downbeat (0 .. per_bar - 1)
    quarter_bpm    the pulse in quarter notes, for MIDI tempo
    confidence     "usuário", "alta" or "baixa" for metre and downbeat
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SR = 22050
HOP = 512
METERS = {"4/4": (4, 4), "3/4": (3, 4), "2/4": (2, 4), "6/8": (6, 8), "12/8": (12, 8)}
EIGHTH_PULSE_BPM = 115   # in 6/8 and 12/8, a faster tracked pulse is the eighth note, not the dotted quarter


def layout(meter: str, bpm: float) -> tuple[int, int, float]:
    """(tracked beats per bar, 16ths per tracked beat, quarter-note BPM) for a metre."""
    if meter not in METERS:
        raise ValueError(f"compasso desconhecido: {meter!r}; use um de {list(METERS)}")
    num, den = METERS[meter]
    if den == 4:
        return num, 4, bpm
    if bpm > EIGHTH_PULSE_BPM:
        return num, 2, bpm / 2
    return num // 3, 6, bpm * 1.5


def track_beats(mono: np.ndarray, sr: int, bpm: float | None = None, hint: float | None = None):
    """(tempo, beat times). ``bpm`` is the user's and binds the tracker; ``hint`` only guides it."""
    import librosa
    kw = {"start_bpm": bpm, "tightness": 400} if bpm else {"start_bpm": hint} if hint else {}
    tempo, beats = librosa.beat.beat_track(y=mono, sr=sr, hop_length=HOP, units="time", **kw)
    beats = np.asarray(beats, dtype=float)
    if len(beats) > 2:
        tempo = 60 * (len(beats) - 1) / float(beats[-1] - beats[0])   # the median gap is rounded to frames
    return float(np.atleast_1d(tempo)[0]), beats


def lead_in(beats: np.ndarray) -> tuple[np.ndarray, int]:
    """Carry the pulse back to the start of the song; returns the beats and how many were added.

    The tracker drops the first beats of a quiet or voice-only intro, and every note there would share one position.
    """
    step = float(np.median(np.diff(beats[:9])))
    k = int((beats[0] + 0.1 * step) // step)
    return np.r_[np.maximum(0, beats[0] - step * np.arange(k, 0, -1)), beats], k


def accents(beats: np.ndarray, low: np.ndarray, harmony: np.ndarray, sr: int) -> np.ndarray:
    """How strong each beat sounds as a downbeat: bass attack + chord change (each z-scored).

    Chords and bass notes tend to change on beat 1, which says more than loudness (a snare on 2
    and 4 is often the loudest hit).
    """
    import librosa
    from scipy.signal import butter, sosfiltfilt
    lows = sosfiltfilt(butter(4, 200, "lowpass", fs=sr, output="sos"), low)
    rms = librosa.feature.rms(y=lows, frame_length=2048, hop_length=HOP)[0]
    jump = np.maximum(0, np.diff(librosa.amplitude_to_db(rms, ref=np.max, top_db=50), prepend=-50))
    chroma = librosa.feature.chroma_cqt(y=harmony, sr=sr, hop_length=HOP)
    f = np.clip(np.round(beats * sr / HOP).astype(int), 0, chroma.shape[1] - 1)
    bass, change = np.zeros(len(f)), np.zeros(len(f))
    for i in range(1, len(f) - 1):
        bass[i] = jump[max(0, f[i] - 3):f[i] + 4].sum()
        a, b = chroma[:, f[i - 1]:f[i]].mean(1), chroma[:, f[i]:f[i + 1]].mean(1)
        change[i] = 1 - float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    return z(np.nan_to_num(bass)) + 1.5 * z(np.nan_to_num(change))


def _contrast(acc: np.ndarray, n: int) -> np.ndarray:
    """For each phase of an ``n``-beat bar: how far its beats stand above the others, in standard errors."""
    idx = np.arange(len(acc)) % n
    out = []
    for k in range(n):
        a, b = acc[idx == k], acc[idx != k]
        out.append((a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b) + 1e-9))
    return np.array(out)


def guess(acc: np.ndarray, meter: str | None = None) -> tuple[str, int, str]:
    """(metre, downbeat phase, "alta"/"baixa"). Only 3/4 and 4/4 are guessed: 6/8 vs 3/4 is a matter of notation.

    The threshold comes from the same test on shuffled accents, so a song with no clear bars gives "baixa".
    """
    if len(acc) < 24:
        return meter or "4/4", 0, "baixa"
    rng = np.random.default_rng(0)

    def best(n):
        c = _contrast(acc, n)
        null = np.percentile([_contrast(rng.permutation(acc), n).max() for _ in range(200)], 99)
        return int(c.argmax()), float(c.max() / null), float(np.sort(c)[-1] - np.sort(c)[-2])

    if meter:
        k, s, gap = best(meter_beats(meter))
        return meter, k, "alta" if s > 1.3 and gap > 1.5 else "baixa"
    three, four = best(3), best(4)
    m, (k, s, gap), other = ("3/4", three, four) if three[1] > four[1] else ("4/4", four, three)
    sure = s > 1.3 and s > 1.4 * other[1]
    if not sure:   # 4/4 is by far the likelier default
        return "4/4", four[0] if four[1] > 1 else 0, "baixa"
    return m, k, "alta" if gap > 1.5 else "baixa"


def meter_beats(meter: str, bpm: float = 100.0) -> int:
    return layout(meter, bpm)[0]


def analyze(mix: Path, low: list[Path] = (), harmony: list[Path] = (), meter: str = "auto", downbeat: str | int = "auto",
            bpm: float | None = None, hint: float | None = None) -> dict:
    """The song's rhythm. ``low``/``harmony``: stems for bass+drums and for chords (default: the mix).

    ``downbeat``: "auto" or 1, 2, 3...: which of the detected beats is the first "one".
    """
    import librosa
    load = lambda paths: sum(_fit(librosa.load(str(q), sr=SR, mono=True)[0], len(y)) for q in paths)
    y, _ = librosa.load(str(mix), sr=SR, mono=True)
    tempo, beats = track_beats(y, SR, bpm, hint)
    if len(beats) < 2:
        raise RuntimeError("não achei batidas nesta música; informe o BPM")
    acc = accents(beats, load(low) if low else y, load(harmony) if harmony else y, SR)
    fixed = None if meter == "auto" else meter
    if fixed and layout(fixed, tempo)[0] != meter_beats(fixed):   # 6/8 or 12/8 tracked in eighths
        n = layout(fixed, tempo)[0]
        m, first, sure = fixed, int(_contrast(acc, n).argmax()) if len(acc) >= 4 * n else 0, "baixa"
    else:
        m, first, sure = guess(acc, fixed)
    per_bar, subdiv, quarter = layout(m, tempo)
    beats, added = lead_in(beats)
    first = (first + added) % per_bar
    if downbeat != "auto":
        first, sure = (int(downbeat) - 1) % per_bar, "usuário"
    return {"beats": [round(float(t), 4) for t in beats], "bpm": round(tempo, 2), "meter": m, "per_bar": per_bar,
            "subdiv": subdiv, "first": int(first), "quarter_bpm": round(quarter, 2),
            "confidence": sure if fixed or sure != "usuário" else "usuário (compasso automático)"}


def _fit(a: np.ndarray, n: int) -> np.ndarray:
    return a[:n] if len(a) >= n else np.pad(a, (0, n - len(a)))


def click_preview(mix: Path, r: dict, out: Path, start: float = 0.0, length: float = 30.0) -> Path:
    """The song with a click on every beat; the "one" is higher and louder."""
    import librosa
    import soundfile as sf
    y, sr = librosa.load(str(mix), sr=44100, mono=True, offset=start, duration=length)
    y = 0.5 * y / (np.abs(y).max() + 1e-9)
    t = np.arange(int(0.04 * sr)) / sr
    for i, b in enumerate(r["beats"]):
        o = int((b - start) * sr)
        if o < 0 or o + len(t) > len(y):
            continue
        one = (i - r["first"]) % r["per_bar"] == 0
        y[o:o + len(t)] += np.sin(2 * np.pi * (2000 if one else 1200) * t) * np.exp(-t / 0.008) * (0.45 if one else 0.2)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), y, sr)
    return out


def groove(r: dict, n: int, sr: int) -> np.ndarray:
    """A light drum part of ``n`` samples on the detected beats: kick on the "one", brushed hit on the others."""
    rng = np.random.default_rng(0)
    t = np.arange(int(0.18 * sr)) / sr
    kick = 0.9 * np.sin(2 * np.pi * (48 * t + 60 * 0.03 * (1 - np.exp(-t / 0.03)))) * np.exp(-t / 0.055)
    brush = np.diff(rng.normal(size=len(t)), prepend=0) * np.exp(-t / 0.03) * 0.3
    out = np.zeros(n + len(t))
    for i, b in enumerate(r["beats"]):
        o = int(b * sr)
        if 0 <= o < n:
            one = (i - r["first"]) % r["per_bar"] == 0
            out[o:o + len(t)] += kick + 0.5 * brush if one else brush
    return out[:n]
