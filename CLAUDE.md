# CLAUDE.md

Personal music/audio toolbox. Most of it is **Google Colab notebooks backed by small Python packages**, plus a few standalone browser tools. There is no build system, CI, or test suite, and nothing here is a deployable app.

## Layout

| Path | What it is |
|---|---|
| `music-to-midi/` | Main song → stems (Demucs) → multi-track MIDI workflow. `modules/` package, `run.py` CLI, `notebooks/Song_to_Stems_to_MIDI.ipynb`. `modules/bakeoff.py` + `notebooks/MIDI_Engine_Bakeoff.ipynb` compare alternative engines on one excerpt (see its section below). `modules/remi.py` + `notebooks/Assemble_MIDI_to_REMI.ipynb` merge per-stem MIDIs and write MIDI-TEXT v2. `modules/workbench.py` + `notebooks/Song_Workbench_v1.1.ipynb` run any subset of those steps on one song (see its section below) |
| `stem-to-midi/` | Earlier single-stem → MIDI project (Basic Pitch, ADTOF drums), now folded into `music-to-midi/` |
| `audio-restoration-pipeline/` | DSP restoration and mastering (spectral gating, EQ, harmonic "frequency restoration", LUFS) with `modules/` and several notebook versions |
| `neural-upscaler/` | Neural restoration of songs in a Google Drive folder. See its section below |
| `voice-conversion/` | Swap a song's singer with Seed-VC (zero-shot) or RVC via Applio (convert and train). See its section below |
| `stem-mastering/` | From a song's stems: split the drum stem into kit pieces, reshape each (transient shaper, EQ), humanize a robotic shaker, rebuild and master. CLI scripts, no notebook yet. See its section below |
| `vocal-lab/` | Workbench for one vocal: split, de-reverb, denoise, upscale, vocal-to-MIDI, analysis, phrase chopper. See its section below |
| Top-level `*.ipynb` | Older standalone Colab notebooks (stem separator, WAV splitter, song→MIDI, LLM lyrics) |
| Top-level `*.html` | Self-contained browser MIDI tools (riff/melody generators). Single file each, Tone.js from cdnjs, no build |
| `upload/`, `images/`, `*.mp3` | User assets. Don't modify, move, or delete them |

## Conventions

- **Colab is the target runtime.** Assume a recent Python (3.13 as of Oct 2026; don't hard-code a version), a T4 GPU, and Drive mounted at `/content/drive/MyDrive`.
- **Notebooks shallow-clone this repo** to `/content/audio`, `sys.path.insert` the project folder, and import its package. A notebook's `BRANCH` must exist, and the notebook falls back to the default branch if the clone fails. The clone is skipped when `/content/audio` already exists, so **after pushing a fix, the user must run *Runtime ▸ Disconnect and delete runtime*** before re-running, or they'll keep the old code. Say so whenever you hand back a fix.
- **Logic lives in `.py` modules, and notebooks stay thin.** They hold form cells (`#@title`, `#@param`, `"cellView": "form"`) that call into the package. Put new logic in the module, not inline in the notebook.
- **Generate or edit `.ipynb` files programmatically** (load JSON, edit cells, dump with `ensure_ascii=False`). Don't hand-edit the JSON. Keep outputs empty and `metadata.accelerator = "GPU"`. Include the "Open in Colab" badge pointing at the right branch.
- **Language:** older READMEs and notebooks are in Portuguese (pt-BR) and `neural-upscaler/` is in English. Match the language of the folder you're editing.
- **Drive paths contain accents** (`áudio`). Compare names with `unicodedata.normalize("NFC", ...)` plus `casefold()`, because Drive may return NFD (see `neural-upscaler/upscaler.py::find_folder`).
- **Never overwrite a user's source audio.** Write results to a sibling output folder and skip existing outputs unless an overwrite flag is set.

## Running other programs from a notebook

Two Colab traps have each broken a real run:

1. **Child output is invisible.** Colab shows only what the kernel prints, so a plain `subprocess.run(check=True)` fails with a bare "exit status 1". Use `neural-upscaler/upscaler.py::run`, which streams output into the cell and raises with the last 25 lines.
2. **Kernel environment variables leak into children.** Colab exports `MPLBACKEND=module://matplotlib_inline.backend_inline` and a `PYTHONPATH`. Both break a program running in a *different* Python, such as a venv: matplotlib rejects the unknown backend, and `PYTHONPATH` mixes in the kernel's packages. Launch such programs with `upscaler.py::venv_env()`, which drops `PYTHONPATH`/`PYTHONHOME` and sets `MPLBACKEND=Agg`.

When a user reports a Colab failure, the streamed output above the traceback is where the real error is.

## neural-upscaler

Pipeline: **BS-RoFormer** vocal split → **Apollo** (lossy-codec repair) → **AudioSR** (bandwidth extension, 48 kHz) → **Matchering** (optional reference master). Every stage can be switched off. It reads a Drive folder (default `áudio`) and writes 24-bit WAVs plus a settings `.json` to `upscaled/` inside it. Scratch files go in `/content/upscaler_work`.

| File | Runs in | Role |
|---|---|---|
| `upscaler.py` | Colab kernel | File selection, setup/installs, stages, `process()` |
| `audiosr_worker.py` | AudioSR venv | Chunked Mid/Side AudioSR with the crossover |
| `upscaler_dsp.py` | both | numpy/scipy only: shelf detection, crossover, chunking, crossfades |
| `Neural_Audio_Upscaler.ipynb` | Colab | 3 form cells: connect Drive, choose and run, A/B compare |

Invariants to keep:
- **Stems sum to the mix.** audio-separator peak-normalises, so `separate_vocals()` scales its input to 0.5 peak and undoes it afterwards. The instrumental is the residual `mix - vocals`.
- **AudioSR only adds highs.** `detect_cutoff()` finds the lossy shelf. Below it the output is the original audio, via a power-complementary zero-phase Butterworth `crossover()`. Files with no shelf skip AudioSR unless the user sets `CUTOFF_HZ`. Each chunk is level-matched to the band just under the cutoff, because AudioSR peak-normalises its output.
- `audiosr_worker.py` may import only `upscaler_dsp.py`, never `upscaler.py`, because the venv lacks the kernel's packages.

## voice-conversion

**`GUIDE.md` and `GUIDE.pt-BR.md` are the user-facing manuals** (the same goes for `neural-upscaler/GUIDE*.md`). Keep both languages in sync whenever cells, settings, defaults or behaviour change, because the user relies on them after months away.

Song → BS-RoFormer split → convert **only the vocal** with Seed-VC or RVC → level-match it to the original vocal → lay it back over the untouched instrumental. Outputs go to `converted/<song>__<voice>__<engine>.wav` plus `_vocals.wav`. Voices live in `<songs folder>/voices/`: audio clips are Seed-VC references, `<name>.pth` (+ `.index`) are RVC models, and subfolders are RVC training sets.

- **Input and output folders are separate.** `scan_voices` / `convert` / `train` take `folder` (songs + `voices/`, may be read-only) and `out` (writable: `converted/`, trained models, `voices/.training/`). `out` defaults to `folder`, which is the Colab/Drive case. Never write into `folder` itself.
- **Flat layout is supported** (the user's Kaggle datasets keep everything at the root): `.pth`/`.index` next to the songs count as models, any listed file can be the Seed-VC reference (`resolve_reference`), and `training_set()` takes a `voices/` subfolder or files picked like `SONGS` (by name or number; numbers need `MODEL_NAME`). The training cache drops recordings removed from the selection.
- **Kaggle** (`Voice_Conversion_Kaggle.ipynb`): the input is a read-only Dataset found by `kaggle_input()`, which skips attached earlier outputs (they contain `converted/`) and anything inside `voices/`. The output is `/kaggle/working`. The repo is cloned to `/tmp/audio` so it isn't saved as output. Every task cell has a `RUN = False` switch, because *Save & Run All* executes all cells. Training resumes from an earlier run's output attached as an input (`_resume_sources` searches `/kaggle/input/**/voices/.training/<model>`). Models trained in an earlier run are found the same way: `scan_voices` also reads `/kaggle/input/**/voices/` (skipping `.training`). The P100's GPU generation isn't supported by Applio's cu128 torch, so use T4.
- **Optional octave check** (`pitch.py`, off by default): librosa pYIN on both vocals (16 kHz, 65–1050 Hz, confidently voiced frames only, at most 2 min sampled), median gap in semitones rounded half-away-from-zero to whole octaves, gaps within 1 st of ±6 flagged as borderline. The shift is added to the user's `semitones`. Seed-VC measures against its reference clip; RVC needs `pitch_reference`, a clip of the model's voice. `pitch_check()` reports without converting. It's meant for clean, dry vocal stems.
- **Name matching** (`U.match_names`, used by `select_files` and `pick`): exact name or stem first, then prefix, then substring, so "male" doesn't also pick "female voice.wav".
- `vc.py` imports `../neural-upscaler/upscaler.py` as `U` for Drive lookup, file selection, decoding, `separate_vocals`, `run`, `venv_env` and `excerpt`. Changes there affect both projects.
- Both engines run from pinned clones with `cwd` set to the clone. Pass them **absolute paths**.
- **Applio exits 0 even when a step failed**, printing "success" after an error. Never trust its exit code: `_expect` / `_expect_files` check that each step wrote its output.
- Training mirrors finished checkpoints to `voices/.training/<name>/` (a file is copied once it's been unchanged for 30 s, and only the newest voice `.pth` is kept). If the local run is gone, `train()` restores the mirror and Applio resumes from `G_/D_`. Always pass `--save-only-latest`: each full checkpoint set is about 1.3 GB.

## music-to-midi bake-off

`modules/bakeoff.py` runs every engine on the same excerpt and scores them. Separation: htdemucs_6s and BS-RoFormer SW, both through `audio-separator`. Transcription: Basic Pitch (with `transcribe.STEM_PRESETS`) and ADTOF on both separators' stems, GAME on vocals and ADT_STR on drums from the best separator, MuScriptor on the full mix. It imports `../../neural-upscaler/upscaler.py` as `U` (Drive lookup, `select_files`, `safe_stem`, `run`, `venv_env`), like `vc.py`.

- State (`RUNS`, `CANDIDATES`, `STEM_FILES`) is module-level. `start()` resets it and decodes the excerpt into `WORK/runs/<song>__<start>s+<len>s/`, so stems are reused for the same excerpt and never across songs.
- Every engine call goes through `measure()`, which records time, torch peak VRAM and errors without raising, so one broken engine doesn't stop the run.
- Quality without ground truth is proxied: chroma-CENS cosine between the audio and a sine render of the MIDI, drum onset F1 against librosa onsets, and the stem's RMS (Basic Pitch writes notes into near-silent bleed stems). With a reference MIDI, `note_f1` gives real mir_eval note F1.
- **Stems are kept at true level** so they sum to the excerpt: `separate()` feeds audio-separator the mix at 0.5 peak with `normalization_threshold=1.0` (otherwise it scales loud stems down one by one), divides the stems back and stores them as float WAV, like `upscaler.separate_vocals`. A `.true_level` marker gates reuse of cached stems.
- Results go to `<Drive folder>/midi-bakeoff/<run tag>/`. `save_outputs()` skips each file that already exists unless `OVERWRITE`, so stems can be added after the MIDIs. `export_stems()` writes `stems/<separator>/<stem>.wav|flac` in 24-bit; if any stem would clip, all of that separator's stems get the same gain cut, so they still sum to the mix.

## music-to-midi assembly + MIDI-TEXT v2

`modules/remi.py` merges per-stem MIDIs into one song and writes it as **MIDI-TEXT v2 (REMI-style)**. That format was defined by the user's standalone "Song → Stems → MIDI v2" notebook, which isn't in this repo; keep the header lines, field order and analysis identical so its `text_to_midi` and the user's existing `.remi.txt` files stay compatible.

- **Picking** (`classify` / `pick`): bake-off names `<separator>__<engine>__<stem>.mid`, plain names whose last word is a stem (incl. Portuguese: `bateria`, `baixo`, `guitarra`, `teclado`, `outros`), and an external `*_vocals.mid` (the vocal lab's), which beats every bake-off vocal. BS-RoFormer SW beats htdemucs_6s; drums follow `DRUMS`. MuScriptor (`mix__…`) and the bake-off's own whole-song files (`A_atual…`, `C_RoFormer_SW…`) are skipped. A single unrecognised `.mid` is treated as an already-assembled song (`convert`, text only).
- **Two versions of the song:** `assemble()` keeps the transcriptions' own notes and velocities, and the `.remi.txt` is written from it. `playback_mix()` is only for the playable `.mid`: square-lead vocal, `MIX` CC7/pan, flat-velocity tracks set to 100, then `velocity_boost`.
- **Structure** follows the v2 notebook exactly (librosa beat grid at 22.05 kHz subdivided to 16ths, Krumhansl–Schmuckler key, per-bar triad chords on chroma_cqt). It comes from the song's audio when given, else from a FluidSynth render of the assembled MIDI (sine fallback). The beat tracker gets the MIDI's tempo as `start_bpm` to avoid half/double tempo. Render-based key/chords are fragile: louder drums can change the key.
- The `.mid` tempo is the vocals file's (the vocal lab writes the detected tempo), else the detected one. Every text written is checked with `check_round_trip()`. Outputs go to `<Drive folder>/midi-montado/<song>/`, existing files kept unless `OVERWRITE`.
- **Fixed after the qne-maq and raio-x runs (Nov 2026):**
  - `assemble()` drops pitch bends. Basic Pitch writes in-tune notes with a +1/3-semitone bend (the same offset appears in transcriptions of different songs), and a bend stays on the channel until the next one, so keeping them made most instrument notes play about 33 cents sharp against the vocal.
  - `_VOCAL_FILE` accepts a take suffix (`_vocals_dry`, `_voz_limpa`, …), so the vocal lab's file still wins over the Basic Pitch vocal stem.
  - When no file carries a tempo, `drum_tempo_hint()` reads the hi-hat grid (phase coherence around the median spacing) and passes it to the beat tracker, which otherwise starts at 120 and can lock onto a dotted kick (raio-x: 107.7 instead of 161.5).

## stem-mastering

`separate.py` (true-level audio-separator wrapper) → `drums.py` (kit split with MDX23C DrumSep, per-piece chains in `dsp.CHAINS`, optional `--humanize-hh`, rebuild) → `master.py` (fixed chain, target LUFS) → `check.py` (what changed, at equal loudness). `README.md` / `README.pt-BR.md` are the user-facing manuals: keep both in sync. Numbers there come from the raio-x run (Nov 2026).

Invariants to keep:
- **Everything sums.** Separations run at true level, so the pieces plus the residual (`drum stem − Σ pieces`, left untouched) rebuild the drum stem. Every shaped piece is RMS-matched to its input, so the kit balance doesn't move; only the shape of the hits does.
- **Peaks are capped against the source**: the drum bus may not exceed the original stem's peak + 1 dB.
- **The master keeps the arrangement's proportions**: the gain ride (3 s windows, > 0.7 dB) undoes section-level drift caused by EQ. Check it with `check.py` (section balance).
- **The shaker humanizer finds its grid by phase coherence** around the median onset spacing. The plain median was biased (0.1858 vs 0.1875 s), and counting hit to hit flips every label after one missed onset.
- **Smoothers start settled** (`dsp.env` takes its initial state from the first sample). Starting from zero faded the file in and looked like 33 dB of limiting.
- **audio-separator outputs 44.1 kHz.** Resample before mixing with 48 kHz sources.
- `master.py` with the same input is deterministic, and `drums.py --seed` fixes the humanizer's random offsets. The repo scripts reproduced the delivered raio-x master to −90 dB (24-bit rounding).

## vocal-lab

`vocal_lab.py` + `Vocal_Stem_Lab.ipynb` (English). One **active file** (`<work>/active.wav`) flows through the modules; each writes to `<project>/<stage>/`, records its main result in `lab.json`, and by default makes it the new active file. `route()` goes back to a stage. Outputs mirror to `MyDrive/audio/outputs/<project>/`, and `start()` restores `lab.json` from Drive in a new session. Scratch is `/content/vocal_lab`. It imports `../neural-upscaler/upscaler.py` as `U`, like `vc.py`.

- **audio-separator runs as a subprocess** (`run_separator`, through `U.run`), not through its Python API, so its memory is gone before AudioSR loads. One function, `separate()`, covers vocal split, lead/backing, de-reverb and denoise: `MODELS` maps a menu label to `(task, model file)` and `TASKS` maps each model's stem names to ours. Output files are named `<input>_(<Stem>)_<model>.wav`; `_stem()` parses that. Stem names differ per model (`noreverb`, `No Reverb`, `dry`, `other`), and some registry entries list none, so only add a model to `MODELS` after checking its stems. An unknown stem is saved and reported, never guessed.
- **Run the upscaler after the 44.1 kHz cleaning models**, or they drop the rebuilt highs. `separate()` warns when the active file is above 44.1 kHz.
- **Upscale** calls `U.setup_audiosr()` / `U.audiosr()` with one job, so it shares the venv and the Mid/Side splice. A mono input comes back mono. FlashSR goes through `flashsr_trial`.
- **GAME** (`GAME_COMMIT`, weights from the v1.0.0 release zips: small/medium/large) pins `numpy<2`, so it has a `uv` Python 3.12 venv with **CPU torch** (a 30 s clip takes about 20 s on 2 cores). Run `infer.py extract` with `cwd` set to the clone. It writes `<name>.mid` and `<name>.csv` (`onset,offset,pitch` with names like `A#3+7`). Languages: `en`, `ja`, `yue`, `zh`; anything else runs language-neutral. Weights are CC BY-NC-SA 4.0.
- **Beat This** (`pip install beat-this`) runs in the kernel; its checkpoint (77 MB) downloads from JKU's cloud. `analyze()` falls back to librosa's tempo if it fails, and stores the BPM so `transcribe()` saves its MIDI at that tempo.
- **Sandbox checks that work here:** GitHub release assets and JKU's cloud are reachable, so GAME, Beat This and audio-separator's models run for real on CPU (keep clips under about 10 s for RoFormer models). `run_separator`, `run_game` and `find_beats` are the seams to fake.
- **Fusion** (`fuse`, on by default in module E): loads `music-to-midi/modules/voice.py` by path, because that package's `__init__` imports the Demucs workflow. GAME's CSV already has cents (`A#3+7`), so nothing is lost to rounding.

## music-to-midi workbench

`modules/workbench.py` is the everyday notebook: one song, one Drive project (`<songs folder>/workbench/<song>/`), checklists to separate and transcribe, then rhythm, lyrics, export and package. It reuses `bakeoff`'s engines and true-level trick, the Vocal Lab's vocal, karaoke, de-reverb and denoise model files, and `remi`'s assembly and MIDI-TEXT v2.

- **Nothing is computed twice.** Stems (24-bit FLAC/WAV), MIDIs and `project.json` live on Drive. Each step skips files that exist unless `overwrite`, and makes a missing prerequisite itself (transcribing the bass on a fresh project separates vocal → instrumental → instruments first).
- **Chain:** vocal model on the mix; `instrumental = mix − vocals`; karaoke on the vocal with `backing = vocals − lead`; de-reverb then denoise on the lead (or the vocal), named `<base>_dry`, `<base>_dry_clean`; the 6-stem model on the instrumental (default) or the mix, in `instruments__<sep>__from-<source>/` so both can coexist. A stem group that would clip in 24-bit gets one shared gain cut.
- **Current MIDI per part** is recorded in `project.json` (`midi/<part>__<engine>__<source>.mid`); the export uses it and is always rewritten. `vocal_for("a mais limpa")` picks `_dry_clean` > `_clean` > `_dry` > raw, lead before vocals at each stage. ADT_STR falls back to ADTOF if its venv can't be built.
- **Quick picks:** `SEPARATE_PRESETS` / `TRANSCRIBE_PRESETS` must list exactly the labels of the notebook's dropdowns; the boxes count only with "marcar abaixo".
- **Whole song only**, so the export's structure (from the song's audio) lines up. If the beat tracker finds no tempo, the export uses the hi-hat hint or 120 BPM instead of 0.
- **Rhythm** (`rhythm.py`, `rhythm.json`): beats, metre and downbeat, from the user or guessed. *Auto* picks only 3/4 or 4/4, from bass attacks and chord changes on the stems, against a shuffled baseline; when unsure it says "baixa" and uses 4/4. Beats are moved onto the drum attacks (`refine`: librosa's are 30-40 ms late; a steady pulse becomes an even grid), and transcribed snares (`backbeat`) halve a doubled pulse and keep the "one" off 2 and 4 (first real song: 172 BPM with the "one" on the snare, really 86). Beats are carried back to 0 (`lead_in`), because librosa drops a quiet intro's. `remi.analyze_structure(rhythm=...)` takes bars and chords from it; without it `remi` is unchanged (4/4 from the first beat).
- **Vocal fusion** (`voice.py`, on by default): GAME's cuts, pitch re-decided with pYIN + the scale, velocity from level, doubts listed in a CSV (CREPE, when installed, only flags disagreement). It is a port of `tools/voz_midi.py --game` in guitorte/music-lab, approved by ear: keep both in step. GAME's own MIDI stays; `bakeoff.game(detail=...)` also saves its decimal pitches. Only `<song>__vocals_expressivo.mid` carries pitch bends.
- **Drive space:** only small data goes to Drive (pitch `.npz`, CSVs, `rhythm.json`, `letra.txt`; well under 1 MB per song). `pack` (zip for a Claude session), `zip_project` (the whole project folder) and `listen_mp3` (MIDI over the rhythm) hold copies, so they are built in `p.work` and downloaded by the browser. Never write them to Drive.
- **Freeing space** (`slim`, cell 10, optional): the only step that loses quality. The user wants every other cell to keep saving lossless as before, so never move compression earlier (instruments are separated from the instrumental, MIDIs from the stems). `KEEP_PRESETS` matches the cell's dropdown; of the vocals only the cleanest lossless one is kept. It applies only a plan already previewed in the session (`_PREVIEWED`), and `_replace` deletes an original only after the copy is decoded, compared and complete on Drive. `find` returns FLAC, WAV, then MP3, so an MP3 stem counts as existing; `_source` warns when a separation starts from one, and `_as_wav` decodes it for the transcribers. ffmpeg's LAME MP3s decode sample-aligned and at the same length (0 lag at 128/192/320, soundfile and ffmpeg).
- **Exported MIDIs are tempo-mapped** (`tempo_mapped`): one tempo per bar of detected beats, set through pretty_midi's `_tick_scales` + `_update_tick_to_time` so `write()` emits the set_tempo events and keeps notes, channels and CCs. Note times in seconds don't move (the MIDI still lines up with the audio from 0); bar lines land on detected downbeats instead of drifting (Border Line: 97-103 BPM per bar, a fixed 99.4 was ~1 s off by the end). A first downbeat at least a beat after 0 gets one pickup bar (song starts at DAW bar 2); a shorter offset is folded into bar 1. After the last detected bar the last bar length continues, and `_extend_grid` does the same for the text's 16th grid, so a beatless outro no longer prints every note as the grid's last bar/position. Pitch bends are dropped. Per part: `<song>__<part>.mid` with the transcription's own velocities. Raw files in `midi/` are untouched.
- Verified Dec 2026 in the CPU sandbox: logic and notebook cells with fake engines; the real separator models, Basic Pitch, ADTOF and GAME on a 15 s clip. Not yet on a Colab GPU, and ADT_STR not run. The rhythm, fusion, MP3 and package cells were run with fake separators/transcribers around a real vocal stem; real GAME decimals, and the torchcrepe install on Colab, are untested.

## Dependency pitfalls (already solved; don't regress)

- **basic-pitch** on Python ≥ 3.12: install with `--no-deps` plus `onnxruntime` (ONNX backend). Plain `pip install basic-pitch` drags in TensorFlow/tflite, which have no wheels for these versions.
- **resampy < 0.4.3** imports `pkg_resources`, which setuptools 82 removed. basic-pitch works with `resampy>=0.4.3` (the bake-off installs that).
- **ADTOF-pytorch** is GitHub-only: `pip install git+https://github.com/xavriley/ADTOF-pytorch.git`.
- **audio-separator** imports `audioread` without declaring it; install it alongside.
- **GAME** (OpenVPI) releases only ONNX weights (`GAME-1.0.3-{small,medium,large}-onnx.zip`), and its own `infer.py` needs a PyTorch checkpoint. `bakeoff.game()` runs the five graphs itself as in GAME's `ONNX.md`: encoder → `dur2bd` → segmenter D3PM loop (`t = i/nsteps`, feeding `boundaries` back as `prev_boundaries`) → `bd2dur` → estimator, on chunks from GAME's `slicer2.py` (loaded from `GAME_COMMIT`) with its CLI settings. The segmenter samples, so runs differ slightly. `dur2bd` and `bd2dur` run on CPU only: with one duration per chunk, `dur2bd` sums over an empty axis, which CPU allows but CUDA's ReduceSum rejects ("Can't reduce on dim with value of 0"), so on a Colab GPU GAME died on its first chunk. A chunk that still fails is skipped with a warning.
- **ADT_STR** pins Python < 3.13, torch 2.8 and torchcodec 0.7, so it runs in a `uv` Python 3.12 venv (`ADT_STR_PINS`, cu126 torch on GPU). Its Hugging Face repo holds the code plus three ~280 MB variants; the worker downloads only the chosen one.
- **MuScriptor** weights are gated (accept the CC BY-NC license, then a `HF_TOKEN` Colab secret; `bakeoff.ensure_hf_token()`). Its API is `TranscriptionModel.load_model(size)` + `transcribe_and_postprocess()`, which returns MIDI bytes; the model card's `transcribe_to_midi` doesn't exist in 0.4. Its tempo detection (beat_this) downloads `final0.ckpt` only from cloud.cp.jku.at, and MuScriptor's `best-effort` mode doesn't catch a failed download (the server returned HTTP 500 on 2026-11-15, which killed the whole transcription). `bakeoff.ensure_beat_this()` fills torch's hub cache first, from JKU or a byte-identical Hugging Face copy, keeping the file only if it matches `BEAT_THIS_SHA256`. If both fail, `muscriptor()` transcribes with `detect_tempo=False`, and it also retries that way if beat_this still fails inside MuScriptor.
- **AudioSR 0.0.7** pins numpy 1.23.5, librosa 0.9.2, and transformers 4.30.2, which can't share Colab's environment. It runs in an isolated `uv` Python 3.10 venv. `upscaler.py::AUDIOSR_PINS` adds three pins of its own:
  - `torch==2.5.1`: before `torch.load` defaulted to `weights_only=True`.
  - `setuptools<70`: librosa 0.9.2 imports `pkg_resources`.
  - `matplotlib`: `audiosr.utilities` imports it without declaring it.

  `setup_audiosr()` re-runs the pinned install every time, so venvs built from an older pin list get repaired. The weights (several GB) download from Hugging Face on first use.
- **Seed-VC** (`SEEDVC_COMMIT`) needs Python 3.10, torch 2.4 and numpy 1.26. `vc.py::SEEDVC_PINS` is the inference-only subset of its `requirements.txt`; the full list drags in GUI and eval packages. Weights download from Hugging Face on first use.
- **Applio** (`APPLIO_COMMIT`) needs Python 3.12 and torch 2.11. Install from `--extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match`, like its own installer: PyPI's torch 2.11 is a CUDA 13 build that may need a newer driver than Colab has. Copy `assets/config_template.json` to `assets/config.json`, or training silently skips writing the voice `.pth`. Pass `--gpu -` (CPU) when there's no GPU, or extraction silently writes nothing.
- **Apollo** is cloned at a pinned commit (`APOLLO_COMMIT`), and its `inference.py` must run with `cwd` set to the clone. It requires 44.1 kHz input.

## Verifying changes

There are no tests and usually no GPU or Hugging Face access in the dev sandbox, so model downloads fail locally. To check changes:
- Unit-check pure helpers directly (e.g. `upscaler_dsp.py`: shelf detection, crossover reconstruction, crossfade weights summing to 1).
- Run pipelines end to end with the model stages monkeypatched (fake separator/Apollo), using `ffmpeg` and the repo's sample MP3.
- Smoke-test notebooks by `exec`-ing their code cells with a stubbed `google.colab`.
- **AudioSR's real code runs without Hugging Face.** Stub `transformers.RobertaTokenizer.from_pretrained` (return `None`) and `RobertaConfig.from_pretrained` (return `cls()`), then replace `audiosr.build_model` with one that builds `audiosr.pipeline.LatentDiffusion(**default_audioldm_config("basic")["model"]["params"])` on CPU with random weights. Run the worker with `--steps 2`. To inject the stub into a worker launched through `venv_env()`, which strips `PYTHONPATH`, use a `.pth` file in the scratch venv's site-packages, gated by an env var.
- **Seed-VC and Applio also run offline with random weights.** For Seed-VC, a `.pth` hook gated by an env var stubs `hf_utils.load_custom_model_from_hf`, `modules.commons.load_checkpoint`, BigVGAN, and Whisper (random `WhisperConfig` at whisper-small size), and uses the repo's bundled `campplus_cn_common.bin`. Pass `--fp16 False` on CPU. For Applio, save random `rmvpe.pt` (`E2E(4, 1, (2, 2))`) and contentvec (`HubertModelWithFinalProj(HubertConfig(classifier_proj_size=256))`) into `rvc/models/`. Training with `--no-pretrained` then produces `G_/D_` files that can stand in as `rvc/models/pretraineds/hifi-gan/f0G40k.pth` / `f0D40k.pth`. This runs the whole preprocess → extract → train → index → infer flow on CPU.
- **MuScriptor runs offline with random weights:** build `muscriptor.transcription_model._build_model(cpu, _ModelConfig(dim=64, num_heads=2, num_layers=2, card=1395))`, save its `state_dict` as `model.safetensors` with a matching `config.json` (`dim`, `num_heads`, `num_layers`, `card`), and patch `TranscriptionModel.load_model` to load that path. GAME's ONNX zips, ADT_STR's weights and the audio-separator models usually download fine in the sandbox.
- **Test launchers in Colab's environment:** set `MPLBACKEND=module://matplotlib_inline.backend_inline` and `PYTHONPATH=/env/python` in the parent process.
- Say plainly which parts were only mock-tested. The first real model run happens in Colab.
- `stem-mastering` runs fully on CPU in the sandbox (DrumSep ≈10 min, htdemucs_ft ≈13 min for 2.5 min of audio on 2 cores). Pass `--kit` to reuse a split while iterating on the chains.
- `music-to-midi` can also run locally: `cd music-to-midi && python run.py song.mp3 -o output/`.
