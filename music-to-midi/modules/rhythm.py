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


def refine(beats: np.ndarray, y: np.ndarray, sr: int) -> np.ndarray:
    """Put the beats on the attacks: librosa's land some 30-40 ms late.

    A song with a machine-steady pulse (Suno, drum machines) gets an exactly even grid, which also removes
    the tracker's frame-by-frame wobble; otherwise every beat just moves by the same amount.
    """
    hop = 64
    n = len(y) // hop
    level = 10 * np.log10(np.add.reduceat(y[:n * hop] ** 2, np.arange(0, n * hop, hop)) + 1e-7)
    w = 4                                                   # ~12 ms before and after
    cs = np.cumsum(np.r_[0, level])
    mean = lambda i: (cs[i + w] - cs[i]) / w
    i = np.arange(w, n - w)
    rise = np.r_[np.zeros(w), np.maximum(0, mean(i) - mean(i - w)), np.zeros(w)]
    at = lambda t: rise[np.clip(np.round(t * sr / hop).astype(int), 0, n - 1)].mean()
    shifts = np.arange(-0.08, 0.0401, 0.002)
    k = np.arange(len(beats))
    step, start = np.polyfit(k, beats, 1)
    if np.percentile(np.abs(beats - start - step * k), 90) < 0.12 * step and np.diff(beats).max() < 1.5 * step:
        span = np.linspace(-0.06, 0.06, 41) / len(beats)    # the two ends may still be off by a little
        _, d, s = max((at(start + d + (step + s) * k), d, s) for d in shifts for s in span)
        return np.maximum(0, start + d + (step + s) * k)
    d = max(shifts, key=lambda d: at(beats + d))
    return np.maximum(0, beats + d)


def backbeat(beats: np.ndarray, snares) -> tuple[int, int] | None:
    """(period, phase) in beats when the snare keeps to one beat in 2 or in 4: "2 and 4", or a doubled pulse."""
    s = np.asarray(sorted(snares), dtype=float)
    if len(s) < 12 or len(beats) < 16:
        return None
    pos = np.interp(s, beats, np.arange(len(beats)))
    near = np.round(pos)[np.abs(pos - np.round(pos)) < 0.25].astype(int)
    if len(near) < 0.7 * len(s):
        return None
    for period in (4, 2):
        h = np.bincount(near % period, minlength=period)
        if h.max() >= 0.8 * h.sum():
            return period, int(h.argmax())
    return None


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
    f = np.maximum.accumulate(f)
    for i in range(1, len(f) - 1):
        bass[i] = jump[max(0, f[i] - 3):f[i] + 4].sum()
        a = chroma[:, f[max(0, i - 2)]:f[i] + 1].mean(1)                      # two beats each side: arpeggios
        b = chroma[:, f[i]:f[min(len(f) - 1, i + 2)] + 1].mean(1)             # aren't chord changes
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


def guess(acc: np.ndarray, meter: str | None = None, snare: int | None = None) -> tuple[str, int, str]:
    """(metre, downbeat phase, "alta"/"baixa"). Only 3/4 and 4/4 are guessed: 6/8 vs 3/4 is a matter of notation.

    The threshold comes from the same test on shuffled accents, so a song with no clear bars gives "baixa".
    ``snare``: 0 or 1, the beats (mod 2) that carry the backbeat. It settles 4/4 and leaves two places for the "one".
    """
    if snare is not None and meter in (None, "4/4") and len(acc) >= 24:
        c = _contrast(acc, 4)
        a, b = [k for k in range(4) if k % 2 != snare]
        k = a if c[a] >= c[b] else b
        return "4/4", k, "alta" if abs(c[a] - c[b]) > 2 and c[k] > 0 else "baixa"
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
            bpm: float | None = None, hint: float | None = None, drums: Path | None = None, snares=()) -> dict:
    """The song's rhythm. ``low``/``harmony``: stems for bass+drums and for chords (default: the mix).

    ``drums``: the stem whose attacks place the beats. ``snares``: snare times from the drum transcription;
    they tell a doubled pulse (172 for 86) and keep the "one" off the backbeat.

    ``downbeat``: "auto" or 1, 2, 3...: which of the detected beats is the first "one".
    """
    import librosa
    load = lambda paths: sum(_fit(librosa.load(str(q), sr=SR, mono=True)[0], len(y)) for q in paths)
    y, _ = librosa.load(str(mix), sr=SR, mono=True)
    tempo, beats = track_beats(y, SR, bpm, hint)
    if len(beats) < 2:
        raise RuntimeError("não achei batidas nesta música; informe o BPM")
    beats = refine(beats, load([drums]) if drums else y, SR)
    snare = None
    back = backbeat(beats, snares) if meter in ("auto", "4/4") else None
    if back and back[0] == 4 and not bpm and tempo >= 140:   # one snare in 4 beats this fast: it's half the pulse
        beats, tempo, snare = beats[back[1] % 2::2], tempo / 2, back[1] // 2
    elif back and back[0] == 2:
        snare = back[1]
    tempo = 60 * (len(beats) - 1) / float(beats[-1] - beats[0])
    acc = accents(beats, load(low) if low else y, load(harmony) if harmony else y, SR)
    fixed = None if meter == "auto" else meter
    if fixed and layout(fixed, tempo)[0] != meter_beats(fixed):   # 6/8 or 12/8 tracked in eighths
        n = layout(fixed, tempo)[0]
        m, first, sure = fixed, int(_contrast(acc, n).argmax()) if len(acc) >= 4 * n else 0, "baixa"
    else:
        m, first, sure = guess(acc, fixed, snare)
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
