"""Vocal melody: GAME's note boundaries + our own pitch, velocity, slides and doubts ("fusão").

GAME splits repeated syllables well, but rounds each pitch without looking at the key and writes flat
velocities. Here pYIN measures the pitch again: each note is moved to the semitone that fits the voice
and the song's scale, gets a velocity from the vocal's level, and a pitch-bend curve for the expressive
version. Notes where the measurements disagree are flagged, not hidden.

Same algorithm as ``tools/voz_midi.py --game`` in guitorte/music-lab (approved by ear, Dec 2026): keep
the two in step.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

SR, HOP = 22050, 220          # ~10 ms frames
DT = HOP / SR
SWITCH, SILENCE = 5.0, 3.0    # cost of changing note / entering or leaving silence
SIGMA, CAP = 0.45, 4.0        # pitch tolerance (semitones) and the most one frame can cost
MIN_NOTE = 0.07               # s
DIP_DB, DIP_WIN = 5.0, 0.12   # level dip that separates syllables on one pitch
ATTACK = 3.8                  # mean spectral jump (dB) that counts as a consonant
SHORT = 0.15                  # s; shorter than this with no attack of its own is a slide, not a note
SYLLABLE = 0.14               # s; shortest syllable when splitting a repeated note
OFF_KEY = 0.8                 # extra cost per frame of notes outside the scale
MAJOR = (0, 2, 4, 5, 7, 9, 11)


# ---------------------------------------------------------------- measurements

def measure(audio: Path, crepe: bool = True) -> dict:
    """pYIN pitch, vocal level and consonant attacks; plus CREPE's pitch when torchcrepe is installed."""
    import librosa
    import soundfile as sf
    from scipy.signal import butter, find_peaks, sosfiltfilt
    z, fs = sf.read(str(audio), always_2d=True)
    x = librosa.resample(z.mean(1), orig_sr=fs, target_sr=SR)
    f, voiced, _ = librosa.pyin(x, fmin=80, fmax=900, sr=SR, frame_length=2048, hop_length=HOP, resolution=0.1)
    pitch = librosa.hz_to_midi(np.where(voiced, f, np.nan))
    band = sosfiltfilt(butter(2, [200, 4000], "bandpass", fs=SR, output="sos"), x)
    level = librosa.feature.rms(y=band, frame_length=1024, hop_length=HOP)[0][:len(pitch)]
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=x, sr=SR, n_fft=1024, hop_length=HOP, n_mels=60,
                                                             fmin=200, fmax=8000), top_db=60)
    flux = np.r_[0, 0, np.maximum(0, mel[:, 3:] - mel[:, :-3]).mean(0)]
    peaks, _ = find_peaks(flux, height=ATTACK, distance=8, prominence=1.5)
    out = {"pitch": pitch, "level": 20 * np.log10(level + 1e-6), "attacks": peaks[peaks < len(pitch)]}
    if crepe:
        second = _crepe(z.mean(1), fs, len(pitch))
        if second is not None:
            out["crepe"] = second
    return out


def _crepe(mono: np.ndarray, fs: int, n: int) -> np.ndarray | None:
    try:
        import librosa
        import torch
        import torchcrepe
    except ImportError:
        print("   (sem torchcrepe: a fusão sai sem a segunda medida de altura)")
        return None
    try:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        x = librosa.resample(mono, orig_sr=fs, target_sr=16000).astype(np.float32)
        f = torchcrepe.predict(torch.tensor(x)[None], 16000, 160, 80, 900, "full", batch_size=512,
                               decoder=torchcrepe.decode.viterbi, device=dev)[0].cpu().numpy()
    except Exception as e:  # noqa: BLE001  the second opinion is optional
        print(f"   (o CREPE falhou, {type(e).__name__}; sigo sem a segunda medida)")
        return None
    return librosa.hz_to_midi(np.interp(np.arange(n) * DT, np.arange(len(f)) * 0.01, f))


def save_measures(m: dict, path: Path) -> Path:
    """~100 KB per song: 10 ms frames, float16 level, float32 pitch."""
    np.savez_compressed(str(path), dt=DT, attacks=m["attacks"].astype(np.int32), level=m["level"].astype(np.float16),
                        **{k: m[k].astype(np.float32) for k in ("pitch", "crepe") if k in m})
    return path


def load_measures(path: Path) -> dict:
    with np.load(str(path)) as z:
        return {k: z[k].astype(float) if k != "attacks" else z[k].astype(int) for k in z.files if k != "dt"}


# ---------------------------------------------------------------- note decisions

def tuning(pitch) -> float:
    """The voice's overall offset from A440, in semitones."""
    return float(np.angle(np.nanmean(np.exp(2j * np.pi * pitch))) / 2 / np.pi)


def scale_of(path: np.ndarray) -> set[int]:
    """The 7 pitch classes (a major scale and its relatives) that cover the most sung time."""
    h = np.bincount(path[path >= 0] % 12, minlength=12)
    k = max(range(12), key=lambda k: h[(k + np.array(MAJOR)) % 12].sum())
    return {(k + g) % 12 for g in MAJOR}


def viterbi(pitch, level, scale=None) -> np.ndarray:
    """One state per semitone + silence. The note per frame (-1 = silence)."""
    lo, hi = int(np.nanmin(pitch)) - 1, int(np.nanmax(pitch)) + 2
    P = np.arange(lo, hi + 1)
    n = len(P)
    extra = np.array([OFF_KEY if scale and p % 12 not in scale else 0.0 for p in P])
    heard = level > np.percentile(level, 95) - 35
    cost = np.empty((len(pitch), n + 1))
    for t, v in enumerate(pitch):
        if np.isnan(v) or not heard[t]:
            cost[t, :n] = 1.0 if heard[t] else 2.5
            cost[t, n] = 0.3 if heard[t] else 0.0
        else:
            cost[t, :n] = np.minimum(0.5 * ((v - P) / SIGMA) ** 2, CAP) + extra
            cost[t, n] = 2.0
    D = cost[0].copy()
    back = np.zeros((len(pitch), n + 1), int)
    for t in range(1, len(pitch)):
        j = int(np.argmin(D[:n]))
        new, src = np.empty(n + 1), np.arange(n + 1)
        opts = np.stack([D[:n], np.full(n, D[j] + SWITCH), np.full(n, D[n] + SILENCE)])
        k = opts.argmin(0)
        new[:n] = opts.min(0)
        src[:n] = np.where(k == 0, np.arange(n), np.where(k == 1, j, n))
        if D[j] + SILENCE < D[n]:
            new[n], src[n] = D[j] + SILENCE, j
        else:
            new[n] = D[n]
        D = new + cost[t]
        back[t] = src
    s = np.empty(len(pitch), int)
    s[-1] = D.argmin()
    for t in range(len(pitch) - 1, 0, -1):
        s[t - 1] = back[t, s[t]]
    return np.where(s == n, -1, s + lo)


def _dips(level, a, b):
    from scipy.ndimage import uniform_filter1d
    w = int(DIP_WIN / DT)
    d = uniform_filter1d(level, 3)
    return [t for t in range(a + 3, b - 3)
            if d[t] <= d[max(a, t - 5):min(b, t + 6)].min()
            and min(d[max(a, t - w):t].max(), d[t + 1:min(b, t + w)].max()) - d[t] >= DIP_DB]


def _syllables(level, attacks, a, b):
    """Split a stretch on one pitch: at attacks first, at level dips where there is no attack."""
    g = int(SYLLABLE / DT)
    cuts = []
    for t in [*attacks[(attacks > a) & (attacks < b)], *_dips(level, a, b)]:
        if min(t - a, b - t, *[abs(t - c) for c in cuts]) >= g:
            cuts.append(int(t))
    edges = [a, *sorted(cuts), b]
    return list(zip(edges[:-1], edges[1:]))


def _join_slides(segs, attacks):
    """A short piece joined to its neighbour with no consonant between them is a slide: part of that note."""
    has = lambda t: len(attacks) and np.abs(attacks - t).min() <= 5
    k = 0
    while k < len(segs):
        i, j, p = segs[k]
        near = []
        if (j - i) * DT < SHORT:
            if k + 1 < len(segs) and segs[k + 1][0] - j <= 3 and not has(j):
                near.append(k + 1)
            if k and i - segs[k - 1][1] <= 3 and not has(i):
                near.append(k - 1)
            near = [v for v in near if abs(segs[v][2] - p) <= 3]
        if near:
            v = max(near, key=lambda v: segs[v][1] - segs[v][0])
            segs[v] = (min(i, segs[v][0]), max(j, segs[v][1]), segs[v][2])
            segs.pop(k)
            k = max(k - 1, 0)
        else:
            k += 1
    return segs


def _fuse(game, pitch, tune, ours, attacks, scale):
    """GAME's cuts + the clear pitch changes only we saw; each pitch decided by our measurement."""
    segs = []
    for a, b, p in game:
        p = int(round(p))
        i, j = max(0, int(round(a / DT))), min(len(pitch), int(round(b / DT)))
        if j - i < 3:
            continue
        g = int(SYLLABLE / DT)
        cuts = [y[0] for x, y in zip(ours[:-1], ours[1:])
                if x[2] != y[2] and y[0] - x[1] <= 3 and i + g <= y[0] <= j - g]
        edges = [i, *cuts, j]
        segs += [(x, y, p) for x, y in zip(edges[:-1], edges[1:])]
    out, theirs = [], []
    for i, j, p in _join_slides(segs, attacks):
        k = min(3, (j - i) // 5)
        v = pitch[i + k:j - k]
        v = v[~np.isnan(v)] - tune
        q = p
        if len(v) >= 4:
            P = np.arange(int(np.median(v)) - 2, int(np.median(v)) + 4)
            c = [np.minimum(0.5 * ((v - x) / SIGMA) ** 2, CAP).mean() + (0 if x % 12 in scale else OFF_KEY) for x in P]
            q = int(P[int(np.argmin(c))])
            if q % 12 not in scale and p % 12 in scale and abs(p - q) == 1:
                q = p   # tie-break in GAME's favour
        out.append((i, j, q))
        theirs.append(p)
    return out, theirs


def _fix_octaves(pitch, second, game):
    """pYIN takes a loud 2nd harmonic for the note: where GAME and CREPE agree an octave away, follow them."""
    out = pitch.copy()
    for a, b, p in game:
        s = slice(max(0, int(round(a / DT))), max(0, int(round(b / DT))))
        gap = out[s] - second[s]
        wrong = (np.abs(np.abs(gap) - 12) < 1) & (np.abs(second[s] - p) < 1.5)
        out[s] = np.where(wrong, out[s] - 12 * np.sign(gap), out[s])
    return out


def fuse(measures: dict, game: list[tuple[float, float, float]]) -> tuple[list[dict], dict]:
    """``game``: (onset s, offset s, MIDI pitch, decimals allowed). Returns the notes and {tuning, scale}."""
    import librosa
    pitch, level, attacks, second = measures["pitch"], measures["level"], measures["attacks"], measures.get("crepe")
    if not game or np.isfinite(pitch).sum() < 50:
        raise RuntimeError("voz insuficiente para a fusão")
    if second is not None:
        pitch = measures["pitch"] = _fix_octaves(pitch, second, game)   # the caller draws the bends from it
    name = lambda p: librosa.midi_to_note(int(p), unicode=False)
    tune = tuning(pitch)
    scale = scale_of(viterbi(pitch - tune, level))
    path = viterbi(pitch - tune, level, scale)
    edges = np.r_[0, np.flatnonzero(np.diff(path)) + 1, len(path)]
    ours = _join_slides([(i, j, int(path[a])) for a, b in zip(edges[:-1], edges[1:]) if path[a] >= 0
                         for i, j in _syllables(level, attacks, a, b)], attacks)
    segs, theirs = _fuse(game, pitch, tune, ours, attacks, scale)
    loud = [np.percentile(level[i:j], 90) for i, j, _ in segs]
    ref = np.percentile(loud, [5, 95])
    notes = []
    for (i, j, p), lv, g in zip(segs, loud, theirs):
        v = pitch[i:j]
        v = v[~np.isnan(v)] - tune
        if (j - i) * DT < MIN_NOTE or len(v) < 4:
            continue
        near = v[np.abs(v - p) < 1]
        sung = float(np.median(near if len(near) >= 4 else v))
        why = []
        if (j - i) * DT < 0.10:
            why.append("muito curta")
        if p % 12 not in scale:
            why.append("fora do tom")
        if g != p:
            why.append(f"GAME ouviu {name(g)}")
        if abs(sung - p) > 0.35:
            why.append("entre dois semitons")
        if len(v) < 0.5 * (j - i):
            why.append("altura mal definida")
        if second is not None:
            o = second[i:j] - tune
            o = o[~np.isnan(o)]
            if len(o) < 3 or abs(np.median(o) - np.median(v)) > 0.5:
                why.append("medidores discordam")
        notes.append(dict(start=i * DT, end=j * DT, midi=p, name=name(p), cents=round(100 * (sung - p)),
                          velocity=int(np.clip(np.interp(lv, ref, [50, 115]) if ref[1] > ref[0] else 85, 30, 120)),
                          doubt="; ".join(why), i=i, j=j))
    return notes, {"tuning_cents": round(100 * tune), "scale": [librosa.midi_to_note(p, octave=False, unicode=False)
                                                                for p in sorted(scale)]}


# ---------------------------------------------------------------- files

def to_midi(notes: list[dict], pitch, tune_cents: float, bends: bool, program: int = 80, tempo: float = 120.0):
    """PrettyMIDI of the notes; ``bends`` adds slides and vibrato (±2 semitones, back to 0 after each note)."""
    import pretty_midi
    from scipy.ndimage import median_filter
    pm = pretty_midi.PrettyMIDI(resolution=960, initial_tempo=tempo)
    inst = pretty_midi.Instrument(program=program, name="vocals")
    for n, k_next in zip(notes, [*notes[1:], None]):
        inst.notes.append(pretty_midi.Note(n["velocity"], n["midi"], n["start"], n["end"]))
        if bends:
            c = pitch[n["i"]:n["j"]] - tune_cents / 100 - n["midi"]
            ok = ~np.isnan(c)
            c = np.interp(np.arange(len(c)), np.flatnonzero(ok), c[ok])
            c = np.clip(median_filter(c, 3, mode="nearest"), -2, 2)
            for k in range(0, len(c), 2):
                inst.pitch_bends.append(pretty_midi.PitchBend(int(np.clip(c[k] / 2 * 8192, -8192, 8191)),
                                                              n["start"] + k * DT))
            if k_next is None or k_next["start"] - n["end"] > DT / 2:   # else the next note's own bend takes over
                inst.pitch_bends.append(pretty_midi.PitchBend(0, n["end"]))
    pm.instruments.append(inst)
    return pm


def write_csv(notes: list[dict], path: Path) -> Path:
    with open(path, "w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(["inicio_s", "fim_s", "nota", "midi", "cents", "forca", "duvida"])
        for n in notes:
            w.writerow([f"{n['start']:.3f}", f"{n['end']:.3f}", n["name"], n["midi"], n["cents"], n["velocity"], n["doubt"]])
    return path


def read_game(mid: Path, detail: Path | None = None) -> list[tuple[float, float, float]]:
    """GAME's notes: from its decimals file when there is one, else from the (rounded) MIDI."""
    if detail and detail.exists():
        with open(detail, encoding="utf-8") as h:
            return [(float(r["inicio_s"]), float(r["fim_s"]), float(r["altura"])) for r in csv.DictReader(h)
                    if r["voz"] == "1"]
    import pretty_midi
    return sorted((n.start, n.end, float(n.pitch)) for i in pretty_midi.PrettyMIDI(str(mid)).instruments for n in i.notes)
