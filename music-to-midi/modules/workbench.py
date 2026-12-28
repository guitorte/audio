"""Song Workbench: one song, one project folder, checklists to separate, transcribe, export and package.

Used by ``notebooks/Song_Workbench_v1.1.ipynb``. It joins what used to take two or
three notebooks per song: the Vocal Lab's vocal models, the bake-off's
instrument separators and transcribers, and ``remi``'s MIDI-TEXT v2.

Project folder (on Drive, next to the songs)::

    <songs folder>/workbench/<song>/
        project.json                       which MIDI is current for each part, separation settings
        stems/vocals.flac                  vocal model on the mix
        stems/instrumental.flac            mix - vocals (exact residual: the two sum to the song)
        stems/lead.flac, backing.flac      karaoke model on the vocal (backing = vocals - lead)
        stems/<vocal>_dry.flac             de-reverbed vocal, then _dry_clean after denoise
        stems/instruments__<sep>__from-<instrumental|mix>/{bass,guitar,piano,drums,other}.flac
        midi/<part>__<engine>__<source>.mid
        midi/vocals__game-*.csv            GAME's pitches with decimals (its MIDI rounds them)
        midi/vocals__f0__<source>.npz      measured pitch (pYIN, CREPE), level and consonant attacks
        midi/vocals__fusion-*.{mid,csv}    GAME's cuts + measured pitch and velocity; doubtful notes flagged
        rhythm.json                        beats, metre and downbeat
        letra.txt                          lyrics
        export/<song>.mid, <song>_instrumental.mid, <song>.remi.txt, ..., <song>__<part>.remi.txt

Every step skips what is already on Drive (unless ``overwrite``), so a part is
never separated or transcribed twice, even in a new Colab session. A step that
needs a missing stem makes it first. Separations are kept at true level, like
the bake-off's: the input goes in at 0.5 peak with audio-separator's
normalisation off, and the stems are scaled back.

``slim`` is the only step that gives up quality: it keeps the chosen stems lossless and turns the others
into MP3, after everything else, to free Drive space. Every step reads an MP3 stem like any other.

The package for Claude (``pack``) is a zip on the Colab disk, not on Drive: it only holds copies.

``zip_project`` zips the whole project folder the same way, for the browser to download.

The whole song is always processed, so the MIDIs line up with the song's audio
(the bake-off works on excerpts, which the assembly can't place in the song).
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import subprocess
import time
import traceback
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import bakeoff as B
from . import remi as R
from . import rhythm as H
from . import voice as V

U = B.U

WORK = Path("/content/workbench_work") if Path("/content").exists() else \
    Path(__file__).resolve().parent.parent / "_work" / "workbench"

# Menu label -> audio-separator model file (the Vocal Lab's choices).
VOCAL_MODELS = {
    "Mel-RoFormer Big Beta 5e (unwa)": "melband_roformer_big_beta5e.ckpt",
    "BS-RoFormer (viperx)": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
}
LEAD_MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
DEREVERB_MODELS = {
    "Mel-RoFormer (anvuew)": "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
    "Mel-RoFormer (anvuew), menos agressivo": "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
    "UVR DeEcho-DeReverb (antigo)": "UVR-DeEcho-DeReverb.pth",
}
DENOISE_MODELS = {
    "Mel-RoFormer (aufr33)": "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt",
    "Mel-RoFormer (aufr33), agressivo": "denoise_mel_band_roformer_aufr33_aggr_sdr_27.9768.ckpt",
}
# The stem each cleanup model calls its "kept" output.
DRY_NAMES = {"noreverb", "no reverb", "dry", "no echo"}
CLEAN_NAMES = {"dry", "no noise", "clean"}
INSTRUMENT_MODELS = {"BS-RoFormer SW": "bs_roformer_sw", "htdemucs_6s": "htdemucs_6s"}

PARTS = ("vocals", "bass", "guitar", "piano", "drums", "other")
INSTRUMENTS = PARTS[1:]
PT = {"vocals": "voz", "bass": "baixo", "guitar": "guitarra", "piano": "piano", "drums": "bateria",
      "other": "outros"}

# Quick picks. The notebook's dropdowns list exactly these labels.
SEPARATE_PRESETS = {
    "voz + instrumental + instrumentos": ("vocal", "instruments"),
    "voz + instrumental": ("vocal",),
    "só instrumentos": ("instruments",),
    "marcar abaixo": None,
}
TRANSCRIBE_PRESETS = {
    "todas": PARTS,
    "todas menos a voz": INSTRUMENTS,
    **{f"só {PT[p]}": (p,) for p in PARTS},
    "marcar abaixo": None,
}
# What stays lossless when freeing Drive space (``slim``); the rest becomes MP3.
KEEP_PRESETS = {
    "só a voz": ("vocals",),
    "só o instrumental": ("instrumental",),
    **{f"só {PT[p]}": (p,) for p in INSTRUMENTS},
    "voz + baixo": ("vocals", "bass"),
    "voz + guitarra": ("vocals", "guitar"),
    "nada (tudo em MP3)": (),
    "marcar abaixo": None,
}
VOCAL_SOURCES = ("a mais limpa", "voz principal (lead)", "voz inteira")
DRUM_ENGINES = {"ADT_STR": "adt_str", "ADTOF": "adtof"}


def choose(preset: str, presets: dict, boxes: dict[str, bool]) -> list[str]:
    """What a quick pick means: its fixed list, or the ticked boxes when the pick is "marcar abaixo"."""
    if preset not in presets:
        raise ValueError(f"opção desconhecida: {preset!r}")
    fixed = presets[preset]
    return list(fixed) if fixed is not None else [k for k, on in boxes.items() if on]


# --------------------------------------------------------------------------- project

@dataclass
class Project:
    song: Path       # the source audio; never written
    name: str
    root: Path       # <songs folder>/workbench/<name>
    state: dict = field(default_factory=dict)

    @property
    def stems(self) -> Path:
        return self.root / "stems"

    @property
    def midi(self) -> Path:
        return self.root / "midi"

    @property
    def export(self) -> Path:
        return self.root / "export"

    @property
    def work(self) -> Path:
        return WORK / self.name

    @property
    def mix(self) -> Path:
        """The song as 44.1 kHz stereo float WAV, on the Colab disk (decoded again in a new session)."""
        p = self.work / "mix.wav"
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            U.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", self.song, "-vn", "-ac", "2", "-ar",
                   "44100", "-c:a", "pcm_f32le", p])
        return p

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "project.json").write_text(json.dumps(self.state, ensure_ascii=False, indent=2))


def open_project(song: Path, folder: Path) -> Project:
    """Open (or create) the project for ``song`` in ``<folder>/workbench/<song>/``."""
    song = Path(song)
    name = U.safe_stem(song)
    root = Path(folder) / "workbench" / name
    saved = root / "project.json"
    state = json.loads(saved.read_text()) if saved.exists() else {}
    state.setdefault("midi", {})
    state["song"] = str(song)
    p = Project(song, name, root, state)
    for d in (p.stems, p.midi, p.export):
        d.mkdir(parents=True, exist_ok=True)
    p.save()
    print(f"🎵 {song.name}\n📁 projeto: {root}")
    status(p)
    return p


LOSSLESS = (".flac", ".wav")
STEM_EXTS = (*LOSSLESS, ".mp3")


def find(base: Path) -> Path | None:
    """``base`` saved as FLAC, WAV or (after ``slim``) MP3, whichever exists, lossless first."""
    for ext in STEM_EXTS:
        if base.with_suffix(ext).exists():
            return base.with_suffix(ext)
    return None


def _rel(p: Project, path: Path) -> str:
    return path.relative_to(p.root).as_posix()


def _in_mp3(*paths: Path) -> str:
    """Note for a "já separado" line when what's there is no longer lossless."""
    return " (em MP3; REFAZER separa de novo, sem perda)" if any(x.suffix == ".mp3" for x in paths) else ""


def _source(p: Project, path: Path) -> Path:
    """``path``, with a warning when a separation is about to start from an MP3 stem."""
    if path.suffix == ".mp3":
        print(f"   ⚠️ partindo de {_rel(p, path)}, que está em MP3: o resultado herda essa perda. "
              "Para partir do original, separe a voz de novo com REFAZER.")
    return path


def _as_wav(p: Project, path: Path) -> Path:
    """An MP3 stem decoded on the Colab disk, for engines that may not read MP3; other files as they are."""
    if path.suffix != ".mp3":
        return path
    import soundfile as sf
    out = p.work / "decoded" / path.relative_to(p.stems).with_suffix(".wav")
    out.parent.mkdir(parents=True, exist_ok=True)
    y, sr = _read(path)
    sf.write(str(out), y, sr, subtype="FLOAT")
    return out


def status(p: Project) -> None:
    stems = [f for f in p.stems.rglob("*") if f.suffix in STEM_EXTS]
    print("\nStems:" + ("" if stems else " (nenhum ainda)"))
    for s in sorted(stems):
        print(f"   • {_rel(p, s)}")
    current = p.state.get("midi", {})
    print("MIDIs:" + ("" if current else " (nenhum ainda)"))
    for part in PARTS:
        if part in current:
            print(f"   • {PT[part]:9s} {current[part]}")


# --------------------------------------------------------------------------- audio io

def _read(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf
    return sf.read(str(path), always_2d=True, dtype="float32")


def _save(p: Project, arrays: dict[Path, np.ndarray], sr: int, fmt: str) -> dict[Path, Path]:
    """Write stems as 24-bit ``fmt``. If one would clip, the group gets one shared gain cut."""
    import soundfile as sf
    peak = max(float(np.abs(a).max()) for a in arrays.values())
    gain = 1.0 if peak <= 0.999 else 0.999 / peak
    if gain < 1.0:
        print(f"   (abaixados {20 * np.log10(gain):.1f} dB juntos para não clipar)")
    out = {}
    for base, a in arrays.items():
        for ext in STEM_EXTS:
            base.with_suffix(ext).unlink(missing_ok=True)
        dst = base.with_suffix(f".{fmt}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dst), a * gain, sr, subtype="PCM_24", format=fmt.upper())
        out[base] = dst
        print(f"   ↳ {_rel(p, dst)}")
    return out


def run_separator(src: Path, model_file: str, work: Path) -> tuple[dict[str, np.ndarray], int]:
    """One audio-separator model on ``src`` at true level: {stem name (lowercase): audio}.

    Replaced by a fake in tests.
    """
    import soundfile as sf
    from audio_separator.separator import Separator

    y, sr = _read(src)
    scale = 0.5 / (float(np.abs(y).max()) or 1.0)
    tmp = work / "_sep"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    scaled = tmp / "input.wav"
    sf.write(str(scaled), y * scale, sr, subtype="FLOAT")
    sep = Separator(output_dir=str(tmp), model_file_dir=str(B.MODELS), output_format="WAV",
                    normalization_threshold=1.0, log_level=30, use_autocast=B.device() == "cuda")
    sep.load_model(model_filename=model_file)
    out = {}
    for f in sep.separate(str(scaled)):
        m = B._STEM_RE.search(Path(f).name)
        stem = m.group(1).lower() if m else Path(f).stem.lower()
        s, _ = _read(tmp / Path(f).name)
        out[stem] = U.fit_length(s, len(y)) / scale
    del sep
    B.free_memory()
    shutil.rmtree(tmp, ignore_errors=True)
    return out, sr


def _timed(label: str):
    t0 = time.time()
    print(f"🚀 {label}", flush=True)
    return lambda: print(f"   ✓ {time.time() - t0:.0f}s", flush=True)


# --------------------------------------------------------------------------- separation

def separation_settings(p: Project) -> dict:
    """Settings last used to separate (so a transcription that needs a stem makes the same one)."""
    return {"vocal_model": next(iter(VOCAL_MODELS)), "instruments_model": "BS-RoFormer SW",
            "instruments_from": "instrumental", "dereverb_model": next(iter(DEREVERB_MODELS)),
            "denoise_model": next(iter(DENOISE_MODELS)), "format": "flac", **p.state.get("separation", {})}


def vocal_split(p: Project, model: str | None = None, fmt: str | None = None,
                overwrite: bool = False) -> tuple[Path, Path]:
    """vocals + instrumental (the exact residual)."""
    cfg = separation_settings(p)
    model, fmt = model or cfg["vocal_model"], fmt or cfg["format"]
    v, i = find(p.stems / "vocals"), find(p.stems / "instrumental")
    if v and i and not overwrite:
        print("⏭️ voz e instrumental já separados" + _in_mp3(v, i))
        return v, i
    done = _timed(f"voz × instrumental ({model})")
    stems, sr = run_separator(p.mix, VOCAL_MODELS[model], p.work)
    if "vocals" not in stems:
        raise RuntimeError(f"o modelo devolveu {sorted(stems)}, sem 'vocals'")
    mix, _ = _read(p.mix)
    vocals = U.fit_length(stems["vocals"], len(mix))
    out = _save(p, {p.stems / "vocals": vocals, p.stems / "instrumental": mix - vocals}, sr, fmt)
    done()
    return out[p.stems / "vocals"], out[p.stems / "instrumental"]


def lead_split(p: Project, fmt: str | None = None, overwrite: bool = False) -> tuple[Path, Path]:
    """lead + backing, from the vocal (backing = vocals - lead)."""
    fmt = fmt or separation_settings(p)["format"]
    lead, back = find(p.stems / "lead"), find(p.stems / "backing")
    if lead and back and not overwrite:
        print("⏭️ voz principal e backing já separados" + _in_mp3(lead, back))
        return lead, back
    vocals_path, _ = vocal_split(p)
    done = _timed("voz principal × backing (Mel-RoFormer Karaoke)")
    stems, sr = run_separator(_source(p, vocals_path), LEAD_MODEL, p.work)
    if "vocals" not in stems:
        raise RuntimeError(f"o modelo devolveu {sorted(stems)}, sem 'vocals'")
    vocals, _ = _read(vocals_path)
    lead_a = U.fit_length(stems["vocals"], len(vocals))
    out = _save(p, {p.stems / "lead": lead_a, p.stems / "backing": vocals - lead_a}, sr, fmt)
    done()
    return out[p.stems / "lead"], out[p.stems / "backing"]


def _cleanup(p: Project, src: Path, suffix: str, model_label: str, models: dict, keep: set[str],
             fmt: str, overwrite: bool) -> Path:
    base = src.with_suffix("")
    dst = base.parent / f"{base.name}_{suffix}"
    if find(dst) and not overwrite:
        print(f"⏭️ {dst.name} já existe" + _in_mp3(find(dst)))
        return find(dst)
    done = _timed(f"{'remover reverb' if suffix == 'dry' else 'remover ruído'} de {base.name} ({model_label})")
    stems, sr = run_separator(_source(p, src), models[model_label], p.work)
    kept = [k for k in stems if k in keep]
    if not kept:
        raise RuntimeError(f"o modelo devolveu {sorted(stems)}; nenhum é a parte limpa que eu esperava")
    out = _save(p, {dst: stems[kept[0]]}, sr, fmt)[dst]
    done()
    return out


def clean_vocal(p: Project, base: str = "vocals", dereverb: bool = True, denoise: bool = False,
                dereverb_model: str | None = None, denoise_model: str | None = None,
                fmt: str | None = None, overwrite: bool = False) -> Path:
    """De-reverb, then denoise, the vocal (``base`` = "vocals" or "lead"). Order as in the Vocal Lab."""
    cfg = separation_settings(p)
    fmt = fmt or cfg["format"]
    src = lead_split(p)[0] if base == "lead" else vocal_split(p)[0]
    if dereverb:
        src = _cleanup(p, src, "dry", dereverb_model or cfg["dereverb_model"], DEREVERB_MODELS, DRY_NAMES,
                       fmt, overwrite)
    if denoise:
        src = _cleanup(p, src, "clean", denoise_model or cfg["denoise_model"], DENOISE_MODELS, CLEAN_NAMES,
                       fmt, overwrite)
    return src


def instruments_dir(p: Project, model: str, source: str) -> Path:
    return p.stems / f"instruments__{INSTRUMENT_MODELS[model]}__from-{source}"


def instrument_split(p: Project, model: str | None = None, source: str | None = None,
                     fmt: str | None = None, overwrite: bool = False) -> dict[str, Path]:
    """bass/guitar/piano/drums/other with a 6-stem model, run on the instrumental (default) or the mix."""
    cfg = separation_settings(p)
    model, source, fmt = model or cfg["instruments_model"], source or cfg["instruments_from"], fmt or cfg["format"]
    folder = instruments_dir(p, model, source)
    have = {s: find(folder / s) for s in INSTRUMENTS}
    if all(have.values()) and not overwrite:
        print(f"⏭️ instrumentos já separados ({folder.name})" + _in_mp3(*have.values()))
        return have
    src = _source(p, vocal_split(p)[1]) if source == "instrumental" else p.mix
    done = _timed(f"instrumentos ({model}, a partir do {'instrumental' if source == 'instrumental' else 'mix'})")
    stems, sr = run_separator(src, B.SEPARATORS[INSTRUMENT_MODELS[model]], p.work)
    missing = [s for s in INSTRUMENTS if s not in stems]
    if missing:
        raise RuntimeError(f"o modelo não devolveu {missing} (devolveu {sorted(stems)})")
    out = _save(p, {folder / s: stems[s] for s in INSTRUMENTS}, sr, fmt)
    done()
    return {s: out[folder / s] for s in INSTRUMENTS}


def separate(p: Project, what: list[str], lead: bool = False, dereverb: bool = False, denoise: bool = False,
             vocal_model: str | None = None, dereverb_model: str | None = None,
             denoise_model: str | None = None, instruments_model: str | None = None,
             instruments_from: str | None = None, fmt: str = "flac", overwrite: bool = False) -> None:
    """The separation checklist. ``what`` holds "vocal" and/or "instruments"."""
    cfg = separation_settings(p)
    cfg.update({k: v for k, v in dict(vocal_model=vocal_model, dereverb_model=dereverb_model,
                                      denoise_model=denoise_model, instruments_model=instruments_model,
                                      instruments_from=instruments_from, format=fmt).items() if v})
    p.state["separation"] = cfg
    p.save()
    if not (what or lead or dereverb or denoise):
        print("Nada marcado.")
        return
    if "vocal" in what or lead or dereverb or denoise:
        vocal_split(p, overwrite=overwrite)
    if lead:
        lead_split(p, overwrite=overwrite)
    if dereverb or denoise:
        clean_vocal(p, "lead" if lead else "vocals", dereverb, denoise, overwrite=overwrite)
    if "instruments" in what:
        instrument_split(p, overwrite=overwrite)
    print()
    status(p)


# --------------------------------------------------------------------------- transcription

def _vocals_by_cleanness(p: Project, bases: tuple[str, ...] = ("lead", "vocals")) -> list[Path]:
    """Existing vocals, cleanest first (de-reverbed and denoised), the lead before the whole vocal at each stage."""
    hits = (find(p.stems / f"{base}{suffix}") for suffix in ("_dry_clean", "_clean", "_dry", "") for base in bases)
    return [h for h in hits if h]


def vocal_for(p: Project, choice: str = "a mais limpa") -> Path:
    """The vocal stem GAME transcribes. Makes the plain vocal if nothing exists yet."""
    if choice not in VOCAL_SOURCES:
        raise ValueError(f"VOZ_PARA_MIDI deve ser um de {VOCAL_SOURCES}")
    bases = {"a mais limpa": ("lead", "vocals"), "voz principal (lead)": ("lead",), "voz inteira": ("vocals",)}[choice]
    hit = next(iter(_vocals_by_cleanness(p, bases)), None)
    if hit:
        return hit
    if choice == "voz principal (lead)":
        return lead_split(p)[0]
    return vocal_split(p)[0]


def _source_tag(p: Project, stem: Path) -> str:
    parent = stem.parent.name
    if parent.startswith("instruments__"):
        return parent[len("instruments__"):]
    return stem.with_suffix("").name


def _midi_name(part: str, engine: str, stem: Path, p: Project) -> str:
    return f"{part}__{engine}__{_source_tag(p, stem)}.mid"


def transcribe(p: Project, parts: list[str], drums: str = "ADT_STR", game_size: str = "medium",
               game_language: str = "", vocal_source: str = "a mais limpa", overwrite: bool = False,
               fusion: bool = True) -> None:
    """The transcription checklist. Each part becomes the project's current MIDI for that part.

    With ``fusion`` the vocal's current MIDI is GAME refined by ``voice.fuse``; GAME's own file stays in midi/.
    """
    if not parts:
        print("Nada marcado.")
        return
    failed = []
    adt_python = None
    for part in [x for x in PARTS if x in parts]:
        try:
            if part == "vocals":
                stem = vocal_for(p, vocal_source)
                engine = f"game-{game_size}"
            else:
                stem = instrument_split(p)[part]
                engine = "basic_pitch" if part != "drums" else DRUM_ENGINES[drums]
            out = p.midi / _midi_name(part, engine, stem, p)
            if out.exists() and not overwrite:
                print(f"⏭️ {PT[part]}: {out.name} já existe")
            else:
                done = _timed(f"{PT[part]}: {engine} em {_rel(p, stem)}")
                audio = _as_wav(p, stem)
                if part == "vocals":
                    B.game(audio, out, size=game_size, language=game_language, detail=out.with_suffix(".csv"))
                elif engine == "basic_pitch":
                    B.basic_pitch(audio, part, out)
                elif engine == "adt_str":
                    try:
                        adt_python = adt_python or B.setup_adt_str()
                    except Exception as e:  # noqa: BLE001
                        print(f"   ⚠️ o ambiente do ADT_STR não montou ({type(e).__name__}); usando o ADTOF.")
                        out = p.midi / _midi_name(part, "adtof", stem, p)
                        B.adtof(audio, out)
                    else:
                        B.adt_str(audio, out, python=adt_python)
                else:
                    B.adtof(audio, out)
                done()
            p.state["midi"][part] = out.name
            if part == "vocals":
                p.state["vocal_stem"] = _rel(p, stem)
            p.save()
            if part == "vocals" and fusion:
                p.state["midi"][part] = fuse_vocal(p, stem, out, overwrite).name
                p.save()
        except Exception as e:  # noqa: BLE001  one part failing shouldn't cost the others
            failed.append(part)
            print(f"✗ {PT[part]} falhou: {type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")
    print()
    status(p)
    if failed:
        print(f"\n⚠️ Falharam: {', '.join(PT[f] for f in failed)}. O erro de cada um está acima.")


def fuse_vocal(p: Project, stem: Path, game_mid: Path, overwrite: bool = False) -> Path:
    """Refine GAME's vocal MIDI (see ``voice``). Writes the .mid and its .csv; keeps the measurements on Drive."""
    out = p.midi / game_mid.name.replace("__game-", "__fusion-")
    if out.exists() and not overwrite and out.stat().st_mtime >= game_mid.stat().st_mtime:
        print(f"⏭️ voz: {out.name} já existe")
        return out
    done = _timed("voz: fusão (cortes do GAME + altura e força medidas)")
    f0 = _f0_path(p, stem)
    if f0.exists() and not overwrite and f0.stat().st_mtime >= stem.stat().st_mtime:
        m = V.load_measures(f0)
    else:
        m = V.measure(stem)
        V.save_measures(m, f0)
    notes, info = V.fuse(m, V.read_game(game_mid, game_mid.with_suffix(".csv")))
    V.write_csv(notes, out.with_suffix(".csv"))
    V.to_midi(notes, m["pitch"], info["tuning_cents"], bends=False).write(str(out))
    p.state["vocal"] = {"stem": _rel(p, stem), "game": game_mid.name, "f0": f0.name, "notes": len(notes),
                        "doubtful": sum(bool(n["doubt"]) for n in notes), **info}
    done()
    print(f"   {len(notes)} notas, {p.state['vocal']['doubtful']} com dúvida (lista em {out.with_suffix('.csv').name})")
    return out


def _f0_path(p: Project, stem: Path) -> Path:
    return p.midi / f"vocals__f0__{_source_tag(p, stem)}.npz"


def _expressive(p: Project):
    """The current fused vocal with slides and vibrato, or None when the current vocal isn't a fusion."""
    name = p.state.get("midi", {}).get("vocals", "")
    info = p.state.get("vocal", {})
    if "__fusion-" not in name or not (p.midi / info.get("f0", "?")).exists():
        return None
    m = V.load_measures(p.midi / info["f0"])
    game = p.midi / info["game"]
    notes, fresh = V.fuse(m, V.read_game(game, game.with_suffix(".csv")))
    return V.to_midi(notes, m["pitch"], fresh["tuning_cents"], bends=True)


# --------------------------------------------------------------------------- rhythm and lyrics

def rhythm(p: Project, meter: str = "auto", downbeat: str | int = "auto", bpm: float | None = None) -> dict:
    """Set the song's beats, metre and downbeat (``rhythm.json``); the export and the package follow it."""
    chosen = {part: R.Part(part, p.midi / n, n) for part, n in p.state.get("midi", {}).items()
              if (p.midi / n).exists()}
    folder = instruments_dir(p, separation_settings(p)["instruments_model"], separation_settings(p)["instruments_from"])
    have = {s: find(folder / s) for s in INSTRUMENTS}
    snares = []
    if "drums" in chosen:
        import pretty_midi
        snares = [n.start for i in pretty_midi.PrettyMIDI(str(chosen["drums"].path)).instruments
                  for n in i.notes if n.pitch in (38, 40)]
    r = H.analyze(p.mix, drums=have["drums"], snares=snares, low=[have[s] for s in ("bass", "drums") if have[s]],
                  harmony=[have[s] for s in ("bass", "guitar", "piano", "other") if have[s]],
                  meter=meter, downbeat=downbeat, bpm=bpm or None, hint=None if bpm else R.drum_tempo_hint(chosen))
    (p.root / "rhythm.json").write_text(json.dumps(r))
    ones = r["beats"][r["first"]::r["per_bar"]]
    print(f"🥁 {r['meter']}, {r['bpm']:.1f} batidas por minuto, {len(ones)} compassos. "
          f"Primeiro \"um\" em {ones[0]:.2f} s (batida {r['first'] + 1}). Confiança: {r['confidence']}.")
    if r["confidence"] == "baixa":
        print("⚠️ Não dá para confiar nesse palpite: ouça a prévia e acerte COMPASSO e UM_NA_BATIDA se preciso.")
    return r


def saved_rhythm(p: Project) -> dict | None:
    f = p.root / "rhythm.json"
    return json.loads(f.read_text()) if f.exists() else None


def save_lyrics(p: Project, text: str = "") -> str:
    """Keep the lyrics in ``letra.txt``. Empty ``text``: what's saved, else ``<song>.txt`` next to the song."""
    f, beside = p.root / "letra.txt", p.song.with_suffix(".txt")
    if text.strip():
        f.write_text(text.strip() + "\n", encoding="utf-8")
    elif not f.exists() and beside.exists():
        f.write_text(beside.read_text(encoding="utf-8", errors="replace").strip() + "\n", encoding="utf-8")
    saved = f.read_text(encoding="utf-8") if f.exists() else ""
    print(f"📝 letra: {sum(bool(l.strip()) for l in saved.splitlines())} linhas" if saved else "📝 sem letra")
    return saved


# --------------------------------------------------------------------------- export

def tempo_mapped(pm, beats, resolution: int = 960, per_bar: int = 4, first: int = 0, ts=(4, 4), bends: bool = False):
    """A copy of ``pm`` whose tempo follows the song: one tempo per bar of ``per_bar`` detected beats.

    ``first`` is the index of the first downbeat and ``ts`` the time signature (see ``rhythm``).

    Note times (in seconds) don't move, so the MIDI still lines up with the audio from 0, but
    every bar line falls on a detected downbeat instead of drifting like a single tempo does
    (Border Line: 97-103 BPM from bar to bar, almost 1 s off by the end at a fixed 99.4).
    When the first downbeat comes a beat or more after 0, the time before it is one pickup bar,
    so the song's first bar is bar 2 in a DAW. After the last detected bar (e.g. a free-time outro) the last bar length continues.
    Pitch bends are dropped (Basic Pitch's +1/3 semitone, see ``remi.assemble``) unless ``bends``.
    Returns None when there are too few beats for a map.
    """
    import pretty_midi
    bars = [float(t) for t in np.asarray(beats, dtype=float)[first::per_bar]]
    if len(bars) < 2:
        return None
    b = ([0.0] + bars) if _has_pickup(bars, per_bar) else ([0.0] + bars[1:])
    step = b[-1] - b[-2]
    end = pm.get_end_time() + 1.0
    while b[-1] < end:
        b.append(b[-1] + step)
    out = pretty_midi.PrettyMIDI(resolution=resolution)
    out.instruments = copy.deepcopy(pm.instruments)
    if not bends:
        for inst in out.instruments:
            inst.pitch_bends = []
    out.time_signature_changes = [pretty_midi.TimeSignature(*ts, 0.0)]
    ticks = 4 * resolution * ts[0] // ts[1]
    out._tick_scales = [(k * ticks, (b[k + 1] - b[k]) / ticks) for k in range(len(b) - 1)]
    out._update_tick_to_time(len(b) * ticks)
    return out


def _has_pickup(bars, per_bar: int = 4) -> bool:
    """A pickup bar only when the first downbeat comes at least a beat after 0 (shorter: part of bar 1)."""
    return len(bars) >= 2 and bars[0] >= (bars[1] - bars[0]) / per_bar


def _extend_grid(structure: dict, end_s: float) -> None:
    """Continue the 16th grid past the last detected beat, so notes in a beatless outro get
    real bar/position numbers instead of all sharing the grid's last point."""
    grid = np.asarray(structure.get("grid", []), dtype=float)
    if len(grid) < 2 or grid[-1] >= end_s:
        return
    step = float(np.median(np.diff(grid[-16:])))
    if step <= 0:
        return
    extra = grid[-1] + step * np.arange(1, int((end_s - grid[-1]) / step) + 2)
    structure["grid"] = np.concatenate([grid, extra])


def _write_midi(pm, structure: dict, path: Path, bends: bool = False) -> Path:
    ts = structure.get("ts", R.ASSUME_TS)
    tm = tempo_mapped(pm, structure.get("beats", []), per_bar=structure.get("per_bar", ts[0]),
                      first=structure.get("first", 0), ts=ts, bends=bends)
    (tm or pm).write(str(path))
    return path


def export(p: Project, velocity_boost: float = 1.35, per_part: bool = True) -> dict[str, Path]:
    """Assemble the current MIDIs and write MIDI-TEXT v2, with structure from the song's audio.

    Writes ``<song>.mid`` + ``<song>.remi.txt``, the ``_instrumental`` pair when there is a vocal
    and something else, and with ``per_part`` a ``<song>__<part>.mid`` and ``.remi.txt`` per part.
    A fused vocal also gets ``<song>__vocals_expressivo.mid``, with slides and vibrato as pitch bends.
    Every MIDI is in tune and follows the song's tempo bar by bar (``tempo_mapped``), with the metre and
    downbeat of ``rhythm.json`` (4/4 from the first beat when the rhythm step wasn't run). Export files
    are derived, so they are always rewritten from the current MIDIs.
    """
    chosen = {}
    for part in PARTS:
        name = p.state.get("midi", {}).get(part)
        if name and (p.midi / name).exists():
            chosen[part] = R.Part(part, p.midi / name, name)
    if not chosen:
        raise RuntimeError("Nenhum MIDI transcrito ainda: rode a célula de transcrição antes.")
    print("Partes:")
    for part, c in chosen.items():
        print(f"   {PT[part]:9s} {c.source}")
    beat = saved_rhythm(p)
    ts = H.METERS[beat["meter"]] if beat else R.ASSUME_TS
    if beat is None:
        print("⚠️ Sem a célula de ritmo: supondo 4/4 a partir da primeira batida.")
    tempo = beat["quarter_bpm"] if beat else R.song_tempo(chosen)
    hint = None if tempo else R.drum_tempo_hint(chosen)
    pm = R.assemble(chosen, tempo or hint or 120.0, ts)
    structure, src = R.structure_for(pm, p.mix, p.work, hint=hint, rhythm=beat)
    if tempo is None:   # notes are in seconds: re-assembling only changes the tick grid
        tempo = round(structure["tempo"], 2) if structure["tempo"] > 0 else (hint or 120.0)
        pm = R.assemble(chosen, tempo, ts)
    if structure["tempo"] <= 0:   # no beats found (e.g. a rubato intro): the text needs a usable tempo
        structure["tempo"] = tempo
    _extend_grid(structure, pm.get_end_time())
    p.export.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    play = R.playback_mix(pm, velocity_boost)
    out["mid"] = _write_midi(play, structure, p.export / f"{p.name}.mid")
    out["remi"] = R.midi_to_remi_text(pm, structure, p.export / f"{p.name}.remi.txt")
    R.check_round_trip(pm, out["remi"])
    if "vocals" in chosen and len(chosen) > 1:
        out["instrumental_mid"] = _write_midi(R.without_vocals(play), structure,
                                              p.export / f"{p.name}_instrumental.mid")
        out["instrumental_remi"] = R.midi_to_remi_text(pm, structure, p.export / f"{p.name}_instrumental.remi.txt",
                                                       drop_vocals=True)
        R.check_round_trip(pm, out["instrumental_remi"], drop_vocals=True)
    if per_part and len(chosen) > 1:
        for inst in pm.instruments:
            if not inst.notes:   # e.g. no piano in the song: Basic Pitch found nothing to write
                print(f"   ({PT.get(inst.name, inst.name)}: nenhuma nota, sem arquivos próprios)")
                continue
            one = copy.deepcopy(pm)
            one.instruments = [copy.deepcopy(inst)]
            path = p.export / f"{p.name}__{inst.name}.remi.txt"
            R.midi_to_remi_text(one, structure, path)
            R.check_round_trip(one, path)
            out[f"remi_{inst.name}"] = path
            # The part's own notes and velocities (not the playback mix), for editing in a DAW.
            out[f"mid_{inst.name}"] = _write_midi(one, structure, p.export / f"{p.name}__{inst.name}.mid")
    expressive = _expressive(p)
    if expressive is not None:
        out["mid_expressive"] = _write_midi(expressive, structure, p.export / f"{p.name}__vocals_expressivo.mid", bends=True)
    per_bar = structure.get("per_bar", 4)
    downbeats = np.asarray(structure.get("beats", []), dtype=float)[structure.get("first", 0)::per_bar]
    if len(downbeats) >= 2:
        how = f"um tempo por compasso ({len(downbeats)} compassos detectados)"
        if _has_pickup(list(downbeats), per_bar):
            how += f"; o primeiro tempo forte ({downbeats[0]:.2f} s) cai no compasso 2 da DAW"
    else:
        how = f"{tempo:.2f} BPM fixo (poucos tempos detectados para um mapa)"
    p.state["structure"] = {"key": structure["key"], "tempo": round(float(structure["tempo"]), 2),
                            "meter": f"{ts[0]}/{ts[1]}", "chords": [[round(t, 2), c] for t, c in structure["chords"]]}
    p.save()
    print(f"\nEstrutura tirada do {src}: {structure['key']}, {ts[0]}/{ts[1]}, {structure['tempo']:.2f} BPM, "
          f"{len(structure['chords'])} acordes.\nTempo dos MIDIs: {how}.")
    print(f"📁 {p.export}")
    for path in out.values():
        print(f"   • {path.name}")
    return out


def listen_mp3(p: Project, parts: str = "voz + ritmo", kbps: int = 192) -> Path:
    """An MP3 of the MIDI over the song's rhythm, aligned with the song from 0. Kept on the Colab disk.

    ``parts``: "voz + ritmo" or "tudo + ritmo". The rhythm is the transcribed drums when there are any;
    otherwise a light kick and brush on the beats of the rhythm step. The sung melody keeps its slides
    and vibrato when the current vocal is a fusion.
    """
    import pretty_midi
    import soundfile as sf
    beat = saved_rhythm(p)
    chosen = {part: p.midi / n for part, n in p.state.get("midi", {}).items() if (p.midi / n).exists()}
    if parts == "voz + ritmo":
        chosen = {k: v for k, v in chosen.items() if k in ("vocals", "drums")}
    if not set(chosen) - {"drums"}:
        raise RuntimeError("nenhuma melodia transcrita ainda; rode a célula de transcrição")
    synth = shutil.which("fluidsynth") and Path(R.SF2).exists()
    drums = bool("drums" in chosen and synth and pretty_midi.PrettyMIDI(str(chosen["drums"])).instruments)
    if not drums and beat is None:
        raise RuntimeError("sem bateria transcrita, o ritmo vem da célula 6 (Ritmo); rode-a primeiro")
    pm = R.assemble({k: R.Part(k, v, v.name) for k, v in chosen.items() if k != "drums" or drums}, 120.0)
    voice = _expressive(p) if "vocals" in chosen else None
    if voice is not None:
        voice.instruments[0].program = R.MIX["vocals"][0]
        pm.instruments = [voice.instruments[0] if i.name == "vocals" else i for i in pm.instruments]
    wav = R.render(R.playback_mix(pm), p.work / "ouvir.wav")
    y, sr = _read(wav)
    y = U.fit_length(y, int(U.duration(p.mix) * sr)).copy()
    if not drums:
        g = H.groove(beat, len(y), sr)
        # kick and brush are short, so equal peaks still leave them well under the melody
        y += (np.abs(y).max() / (np.abs(g).max() + 1e-9) * g)[:, None]
    y *= 0.79 / (np.abs(y).max() + 1e-9)
    sf.write(str(wav), y, sr, subtype="PCM_24")
    out = p.work / f"{p.name}__midi_e_ritmo.mp3"
    U.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", wav, "-c:a", "libmp3lame", "-b:a", f"{kbps}k", out])
    wav.unlink()
    print(f"🎧 {out.name}: {out.stat().st_size / 1e6:.1f} MB; ritmo: "
          + ("bateria transcrita" if drums else f"marcação em {beat['meter']}") + " (não foi para o Drive)")
    return out


# --------------------------------------------------------------------------- package for Claude

README_PACK = """Pacote do Song Workbench ({name}).

Tudo começa no zero da música: os áudios e os MIDIs estão alinhados entre si.
ficha.json                 batidas, compasso, "um", tom, acordes por compasso, modelos usados, nível de cada stem
letra.txt                  letra, se foi informada
audio/                     cópias em MP3 mono para medir (os stems ficam no Drive)
midi/                      transcrições cruas; "atual" na ficha diz qual vale para cada parte
midi/vocals__game-*.csv    altura do GAME com decimais (o .mid arredonda)
midi/vocals__f0__*.npz     altura medida a cada ~10 ms: pitch (pYIN), crepe, level (dB), attacks (quadros), dt
midi/vocals__fusion-*.csv  notas da voz com o motivo de cada dúvida
export/                    MIDI montado, com mapa de tempo, e o texto MIDI-TEXT v2
"""


def _level_db(path: Path) -> float:
    y, _ = _read(path)
    return round(float(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-9)), 1)


def _mp3(srcs: list[Path], dst: Path, kbps: int) -> Path:
    """Mono MP3 of one stem, or of the sum of several (scaled down together if it would clip)."""
    import soundfile as sf
    total, sr = None, 44100
    for s in srcs:
        y, sr = _read(s)
        y = y.mean(1)
        total = y if total is None else total + U.fit_length(y[:, None], len(total))[:, 0]
    total = total * min(1.0, 0.99 / (float(np.abs(total).max()) + 1e-9))
    tmp = dst.with_suffix(".wav")
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(tmp), total, sr, subtype="PCM_24")
    U.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", tmp, "-c:a", "libmp3lame", "-b:a", f"{kbps}k", dst])
    tmp.unlink()
    return dst


def pack(p: Project, kbps: int = 128) -> Path:
    """Zip what a Claude session needs into one small file on the Colab disk. Nothing is written to Drive."""
    box = p.work / "pacote"
    shutil.rmtree(box, ignore_errors=True)
    box.mkdir(parents=True)
    current = {k: v for k, v in p.state.get("midi", {}).items() if (p.midi / v).exists()}
    missing = []
    vocal = p.root / p.state["vocal_stem"] if p.state.get("vocal_stem") else None
    if not (vocal and vocal.exists()):
        vocal = next((f for f in (find(p.stems / n) for n in ("lead_dry", "vocals_dry", "lead", "vocals")) if f), None)
    cfg = separation_settings(p)
    folder = instruments_dir(p, cfg["instruments_model"], cfg["instruments_from"])
    groups = {"voz": [vocal], "bateria": [find(folder / "drums")], "baixo": [find(folder / "bass")],
              "harmonia": [find(folder / s) for s in ("guitar", "piano", "other")]}
    levels = {}
    for label, files in groups.items():
        files = [f for f in files if f]
        if not files:
            missing.append(f"stem de {label}")
            continue
        levels.update({f.stem: _level_db(f) for f in files})
        _mp3(files, box / "audio" / f"{label}.mp3", kbps)
    if len(levels) == 0:
        _mp3([p.mix], box / "audio" / "mix.mp3", kbps)
    (box / "midi").mkdir()
    keep = set(current.values())
    info = p.state.get("vocal", {})
    keep |= {info[k] for k in ("game", "f0") if k in info}
    for name in sorted(keep):
        for f in {p.midi / name, (p.midi / name).with_suffix(".csv")}:
            if f.exists():
                shutil.copy2(f, box / "midi" / f.name)
    if not current:
        missing.append("transcrições")
    elif "vocals" in current and not list((box / "midi").glob("vocals__game-*.csv")):
        missing.append("decimais do GAME (transcreva a voz de novo com REFAZER)")
    (box / "export").mkdir()
    for name in (f"{p.name}.mid", f"{p.name}.remi.txt", f"{p.name}__vocals_expressivo.mid"):
        if (p.export / name).exists():
            shutil.copy2(p.export / name, box / "export" / name)
    if not (p.export / f"{p.name}.mid").exists():
        missing.append("exportação")
    if (p.root / "letra.txt").exists():
        shutil.copy2(p.root / "letra.txt", box / "letra.txt")
    else:
        missing.append("letra")
    beat = saved_rhythm(p)
    if beat is None:
        missing.append("ritmo (célula 6)")
    mix, sr = _read(p.mix)
    card = {"musica": p.song.name, "duracao_s": round(len(mix) / sr, 3), "ritmo": beat, "estrutura": p.state.get("structure"),
            "voz": info or None, "atual": current, "separacao": cfg, "nivel_rms_db": levels, "faltando": missing}
    (box / "ficha.json").write_text(json.dumps(card, ensure_ascii=False, indent=1), encoding="utf-8")
    (box / "LEIA-ME.txt").write_text(README_PACK.format(name=p.name), encoding="utf-8")
    out = p.work / f"{p.name}__pacote.zip"
    out.unlink(missing_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(box.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(box))
    shutil.rmtree(box)
    print(f"📦 {out.name}: {out.stat().st_size / 1e6:.1f} MB (só no disco do Colab, nada foi para o Drive)")
    if missing:
        print("   Faltou: " + ", ".join(missing) + ".")
    return out


def zip_project(p: Project) -> Path:
    """Zip everything in the project folder as it is on Drive. The zip stays on the Colab disk."""
    files = [f for f in sorted(p.root.rglob("*")) if f.is_file() and f.suffix != ".parte"]
    size = sum(f.stat().st_size for f in files)
    out = p.work / f"{p.name}__projeto.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    free = shutil.disk_usage(out.parent).free
    if free < size * 1.05:
        raise RuntimeError(f"o projeto tem {size / 1e6:.0f} MB e só há {free / 1e6:.0f} MB livres no disco do Colab")
    done = _timed(f"zipando {len(files)} arquivos ({size / 1e6:.0f} MB)")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:   # FLAC and MP3 are already compressed: deflating them only takes time
            z.write(f, Path(p.name) / f.relative_to(p.root),
                    compress_type=zipfile.ZIP_STORED if f.suffix in (".flac", ".mp3") else None)
    done()
    print(f"📦 {out.name}: {out.stat().st_size / 1e6:.0f} MB (só no disco do Colab, nada foi para o Drive)")
    return out


def space(p: Project) -> dict[str, float]:
    """MB on Drive per kind of file, so it's clear what takes the room. Deletes nothing."""
    size = lambda fs: sum(f.stat().st_size for f in fs if f.is_file()) / 1e6
    out = {f"stems/{f.relative_to(p.stems).as_posix()}": size([f]) for f in sorted(p.stems.rglob("*")) if f.is_file()}
    out["midi/"], out["export/"] = size(p.midi.rglob("*")), size(p.export.rglob("*"))
    out["ficha, ritmo e letra"] = size(p.root.glob("*"))
    print(f"💾 No Drive: {sum(out.values()):.1f} MB")
    for k, v in sorted(out.items(), key=lambda kv: -kv[1]):
        print(f"   {v:7.2f} MB  {k}")
    return out


# --------------------------------------------------------------------------- free Drive space

_VOCAL_STEM = re.compile(r"(vocals|lead|backing)(_dry)?(_clean)?")
_PREVIEWED: set = set()   # plans already shown in this session; only those can be applied


def _part_of(p: Project, f: Path) -> str | None:
    """"vocals", "instrumental" or an instrument; None for a file the Workbench didn't make."""
    if f.parent.name.startswith("instruments__") and f.stem in INSTRUMENTS:
        return f.stem
    if f.parent == p.stems and f.stem == "instrumental":
        return "instrumental"
    return "vocals" if f.parent == p.stems and _VOCAL_STEM.fullmatch(f.stem) else None


def all_projects(folder: Path) -> list[Project]:
    """Every Workbench project in ``folder`` (the ``workbench`` folder), without decoding any song."""
    out = []
    for f in sorted(Path(folder).glob("*/project.json")):
        state = json.loads(f.read_text())
        out.append(Project(Path(state.get("song", f.parent.name)), f.parent.name, f.parent, state))
    return out


def slim_plan(p: Project, keep: list[str], kbps: int = 192, fmt: str = "como está") -> tuple[list[dict], list[str]]:
    """What ``slim`` would do to each stem: ``[{src, dst, part, before, after}]`` (dst == src: untouched) + warnings.

    Of the vocals, only the cleanest lossless one is kept; an instrument is kept in every ``instruments__`` folder.
    """
    import soundfile as sf
    voice = _vocals_by_cleanness(p)
    lossless_voice = next((f for f in voice if f.suffix in LOSSLESS), None)
    rows, notes = [], []
    for f in sorted(p.stems.rglob("*")):
        part = _part_of(p, f) if f.suffix in STEM_EXTS else None
        if part is None or (f.suffix == ".mp3" and find(f.with_suffix("")) != f):
            continue   # not ours, or an MP3 left beside its lossless original by an interrupted run
        wanted = part in keep and (part != "vocals" or f == lossless_voice)
        size = f.stat().st_size
        dst, after = f, size
        if f.suffix == ".mp3":
            if part in keep and part != "vocals":
                notes.append(f"{_rel(p, f)} já está em MP3; para ter sem perda, separe de novo com REFAZER.")
        elif not wanted:
            mp3 = sf.info(str(f)).duration * kbps * 125
            if mp3 < size:   # a near-silent stem (no piano in the song) is already smaller as FLAC
                dst, after = f.with_suffix(".mp3"), mp3
        elif fmt in ("flac", "wav") and f.suffix != f".{fmt}":
            i = sf.info(str(f))
            raw = i.frames * i.channels * 3
            dst, after = f.with_suffix(f".{fmt}"), raw if fmt == "wav" else raw * 0.6
        rows.append(dict(src=f, dst=dst, part=part, before=size, after=after))
    if "vocals" in keep and voice and voice[0].suffix == ".mp3":
        notes.append(f"a voz mais limpa ({_rel(p, voice[0])}) já está em MP3; para ter sem perda, separe de novo com REFAZER.")
    missing = [k for k in keep if not any(r["part"] == k for r in rows)]
    if rows and missing:
        notes.append("não há stem de " + ", ".join(PT.get(m, m) for m in missing) + " neste projeto.")
    return rows, notes


def _check_copy(src: Path, new: Path, lossy: bool) -> None:
    """Raise unless ``new`` is the same audio as ``src``, aligned from 0: the original is deleted right after."""
    a, sr = _read(src)
    b, sr2 = _read(new)
    if sr != sr2 or a.shape != b.shape:
        raise RuntimeError(f"a cópia saiu diferente ({a.shape} em {sr} Hz → {b.shape} em {sr2} Hz)")
    if not lossy:
        if not np.array_equal(a, b):
            raise RuntimeError("a cópia sem perda não ficou idêntica")
        return
    # Not the waveform error: at 128 kbps noisy cymbals differ a lot and still are the right audio.
    x, y = a.mean(1), b.mean(1)
    if float(np.sqrt(np.mean(x ** 2))) < 1e-4:   # near-silent (-80 dB): nothing to compare
        return
    n = 1 << int(np.ceil(np.log2(2 * len(x))))
    cross = np.fft.irfft(np.fft.rfft(y, n) * np.conj(np.fft.rfft(x, n)), n)
    lag = int(np.argmax(cross))
    lag = lag - n if lag > n // 2 else lag
    match = float(cross[0] / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
    if abs(lag) > 2 or match < 0.5:
        raise RuntimeError(f"o MP3 não confere com o original (deslocado {lag} amostras, semelhança {match:.2f})")


def _replace(p: Project, src: Path, dst: Path, kbps: int) -> None:
    """Convert ``src`` to ``dst`` and delete ``src``, only after the new file was checked and is whole on Drive."""
    tmp = p.work / "slim" / dst.name
    tmp.parent.mkdir(parents=True, exist_ok=True)
    codec = {".mp3": ["-c:a", "libmp3lame", "-b:a", f"{kbps}k"], ".wav": ["-c:a", "pcm_s24le"],
             ".flac": ["-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24"]}[dst.suffix]
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src), *codec, str(tmp)],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"o ffmpeg falhou: {r.stderr[-300:]}")
    _check_copy(src, tmp, lossy=dst.suffix == ".mp3")
    part = dst.with_name(dst.name + ".parte")
    with open(tmp, "rb") as i, open(part, "wb") as o:
        shutil.copyfileobj(i, o)
        o.flush()
        os.fsync(o.fileno())
    if part.stat().st_size != tmp.stat().st_size:
        part.unlink()
        raise RuntimeError("a gravação no Drive ficou incompleta (sem espaço?)")
    old = src.stat()
    os.replace(part, dst)
    try:   # same date as the original, so measurements made from it still count as current
        os.utime(dst, (old.st_atime, old.st_mtime))
    except OSError:
        pass
    tmp.unlink()
    before, after = _rel(p, src), _rel(p, dst)
    if p.state.get("vocal_stem") == before:
        p.state["vocal_stem"] = after
    if p.state.get("vocal", {}).get("stem") == before:
        p.state["vocal"]["stem"] = after
    p.save()
    src.unlink()


def slim(projects: Project | list[Project], keep: list[str], kbps: int = 192, fmt: str = "como está",
         apply: bool = False) -> float:
    """Keep the stems in ``keep`` lossless and turn the others into MP3. Returns the MB freed (or that would be).

    Without ``apply`` it only shows the plan. ``apply`` works on a plan already shown in this session;
    otherwise it shows the plan and stops, so a box left ticked never converts another song unseen.
    A stem that is already MP3 is left alone, and one that fails keeps its original.
    """
    projects = [projects] if isinstance(projects, Project) else list(projects)
    plans = [(p, *slim_plan(p, keep, kbps, fmt)) for p in projects]
    todo = [(p, r) for p, rows, _ in plans for r in rows if r["src"] != r["dst"]]
    key = (kbps, tuple((str(r["src"]), str(r["dst"])) for _, r in todo))
    go = apply and key in _PREVIEWED
    detail = len(projects) == 1
    print("Sem perda: " + (", ".join(PT.get(k, k) for k in keep) or "nada") + f". O resto: MP3 de {kbps} kbps.\n")
    for p, rows, notes in plans:
        if not rows:
            print(f"🎵 {p.name}: nenhum stem")
            continue
        print(f"🎵 {p.name}: {sum(r['before'] for r in rows) / 1e6:.0f} MB → ≈ {sum(r['after'] for r in rows) / 1e6:.0f} MB")
        for r in rows if detail else []:
            what = f"fica como está ({r['src'].suffix[1:]})" if r["src"] == r["dst"] else \
                f"{r['src'].suffix[1:]} → {r['dst'].suffix[1:]}, ≈ {r['after'] / 1e6:.1f} MB"
            print(f"   {r['before'] / 1e6:6.1f} MB  {_rel(p, r['src'].with_suffix(''))}: {what}")
        for n in notes:
            print(f"   ⚠️ {n}")
    expected = sum(r["before"] - r["after"] for _, r in todo) / 1e6
    if not todo:
        print("\nNada para converter.")
        return 0.0
    if not go:
        _PREVIEWED.add(key)
        print(f"\n👀 Só uma prévia: nada mudou. Isto liberaria ≈ {expected:.0f} MB ({len(todo)} arquivo{'s' * (len(todo) > 1)}).")
        print("   Confira a lista e rode a célula de novo com CONFIRMAR marcado." if not apply else
              "   Esta escolha ainda não tinha sido mostrada. Confira a lista e rode a célula de novo para converter.")
        return expected
    _PREVIEWED.discard(key)   # redone stems need a new preview
    print()
    freed, failed = 0.0, []
    for n, (p, r) in enumerate(todo, 1):
        name = _rel(p, r["src"]) if detail else f"{p.name}/{_rel(p, r['src'])}"
        try:
            _replace(p, r["src"], r["dst"], kbps)
            freed += (r["before"] - r["dst"].stat().st_size) / 1e6
            print(f"   ✓ {n}/{len(todo)} {name} → {r['dst'].suffix[1:]}", flush=True)
        except Exception as e:  # noqa: BLE001  the original is still there; go on with the others
            failed.append(name)
            print(f"   ✗ {n}/{len(todo)} {name}: {e}. O original ficou.", flush=True)
    if len(failed) < len(todo):
        print(f"\n💾 {freed:.0f} MB a menos nos projetos. Os originais foram para a lixeira do Drive: "
              "esvazie-a para o espaço voltar de verdade (ou recupere-os de lá, se mudar de ideia).")
    if failed:
        print(f"⚠️ {len(failed)} não converteram e continuam como estavam.")
    return freed
