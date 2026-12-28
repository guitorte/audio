# 🎵→🎼 music-to-midi

Workflow **único** que pega uma música inteira, separa em stems com
**Demucs** e transcreve cada stem para **MIDI multi-track** — numa só passagem.

Unifica os dois cadernos de Colab que antes eram etapas separadas:

| Antes | Etapa | Agora |
|---|---|---|
| `Stems_4` (`stem_separator`) | separação música → stems | `modules/separate.py` |
| `Stem_to_MIDI_Batch` (`stem-to-midi/`) | stems → MIDI multi-track | `modules/batch.py` + `transcribe.py` |
| — | cola dos dois | `modules/pipeline.py` → `song_to_midi()` |

```
song.mp3
  └─► Demucs htdemucs_6s ─┬─► vocals  ─► Basic Pitch ──► vocals.mid
                          ├─► drums   ─► ADTOF ───────► drums.mid
                          ├─► bass    ─► Basic Pitch ──► bass.mid
                          ├─► guitar  ─► Basic Pitch ──► guitar.mid
                          ├─► piano   ─► Basic Pitch ──► piano.mid
                          └─► other   ─► Basic Pitch ──► other.mid
                                                            │
                                                            ▼
                                              merge → <track>.mid (multi-track)
```

## Saída organizada

Tudo cai em `<output_root>/<track>/`:

```
<track>/
├── stems/        vocals.wav, drums.wav, ...   (separados pelo Demucs)
├── stems_clean/  vocals.wav, drums.wav, ...   (mono + denoise + normalize; transcritos)
├── midi/         vocals.mid, drums.mid, ...   (um .mid por stem, p/ editar na DAW)
├── analysis/     <stem>_pianoroll.png + <stem>.txt   (imagem + texto p/ IA)
├── <track>.mid              MIDI multi-track consolidado
└── <track>_instrumental.mid mesmo MIDI, sem a faixa de vocais
```

O `<track>_instrumental.mid` é gerado automaticamente sempre que houver um stem
`vocals` e ao menos uma faixa não-vocal (desligue com `write_instrumental=False`
ou `--no-instrumental`).

## Limpeza dos stems (do `Stems_4`)

Antes de transcrever, cada stem passa pela limpeza do caderno `Stems_4` (ligada
por padrão, `clean_stems=True`):

1. **mono true-mid** — down-mix `(L + R) / 2` (não descarta canal);
2. **denoise leve** — `noisereduce` com `prop_decrease=0.15`;
3. **normalização segura** — pico em `0.90`.

Os stems crus ficam em `stems/` e os limpos (que são os efetivamente
transcritos) em `stems_clean/`. Desligue com `clean_stems=False` (ou `--no-clean`
na CLI) para transcrever o áudio cru do Demucs.

## Escolher a música

Coloque os arquivos em `music-to-midi/input/` (qualquer wav/mp3/flac/m4a/ogg).
No notebook, a célula 4 lista o conteúdo dessa pasta e mostra um **menu suspenso**
para você escolher a track — sem digitar nome nenhum.

## Análise: piano roll + texto legível por IA

Para cada stem (e para o MIDI consolidado), o pipeline grava em `analysis/`:

- **`<stem>_pianoroll.png`** — o piano roll daquela faixa.
- **`<stem>.txt`** — uma representação textual, linha a linha, de todas as notas
  (tempo, duração, pitch/nota, velocity), com um cabeçalho auto-explicativo. É um
  formato que uma IA consegue ler para "sacar" a melodia/padrão **e regenerar o
  MIDI**. O round-trip é provado por `text_to_midi()`:

  ```python
  from modules import text_to_midi
  text_to_midi("output/minha-musica/analysis/minha-musica.txt", "recriado.mid")
  ```

  Trecho do `.txt`:

  ```
  # MIDI-TEXT v1 — representação textual de um MIDI, recriável por IA.
  TEMPO_BPM: 120.00
  DURATION_S: 1.950
  N_TRACKS: 2
  TRACK_BEGIN
  NAME: vocals
  PROGRAM: 53
  IS_DRUM: false
  N_NOTES: 4
  PITCH_RANGE: C4..C5
  # NOTE  start_s  dur_s  pitch  midi  vel
  NOTE	0.000	0.450	C4	60	90
  NOTE	0.500	0.450	E4	64	91
  ...
  TRACK_END
  END
  ```

## Engines por stem

| Stem | Engine | GM program / canal |
|---|---|---|
| `vocals` | Basic Pitch (ONNX) | 53 — Voice Oohs |
| `bass`   | Basic Pitch (ONNX) | 33 — Electric Bass |
| `guitar` | Basic Pitch (ONNX) | 27 — Electric Guitar (clean) |
| `piano`  | Basic Pitch (ONNX) |  0 — Acoustic Grand Piano |
| `other`  | Basic Pitch (ONNX) |  0 — Acoustic Grand Piano |
| `drums`  | ADTOF-pytorch      | canal 10 (GM drum map) |

O roteamento de engine e os presets por instrumento vêm do projeto irmão
[`stem-to-midi`](../stem-to-midi/) (mesmo dispatcher e `STEM_PRESETS`).

## Song Workbench v1.1: separar, transcrever e exportar sob medida

[Abrir no Colab](https://colab.research.google.com/github/guitorte/audio/blob/main/music-to-midi/notebooks/Song_Workbench_v1.1.ipynb) · `notebooks/Song_Workbench_v1.1.ipynb` + `modules/workbench.py`

Uma música, uma pasta de projeto, da separação ao pacote final. Junta o que antes pedia o bake-off, o Vocal Lab e a montagem REMI numa mesma sessão:

| Célula | Marque | Engines |
|---|---|---|
| 4 · Separar | voz + instrumental · instrumentos · voz principal × backing · remover reverb · remover ruído | Mel-RoFormer Big Beta 5e ou BS-RoFormer (voz), Mel-RoFormer Karaoke, de-reverb anvuew, denoise aufr33, BS-RoFormer SW ou htdemucs_6s (instrumentos) |
| 5 · Transcrever | voz, baixo, guitarra, piano, bateria, outros (qualquer combinação) | GAME + fusão (voz), Basic Pitch, ADT_STR ou ADTOF |
| 6 · Ritmo | compasso e onde cai o "um", com prévia de metrônomo | `rhythm` |
| 7 · Letra | colar a letra (opcional) | — |
| 8 · Exportar | MP3 do MIDI sobre o ritmo (opcional) | `remi`: MIDI montado + MIDI-TEXT v2 inteiro, instrumental e por parte |
| 9 · Pacote | — | um zip pequeno para uma sessão do Claude, baixado para o computador |
| 10 · Liberar espaço | o que fica sem perda; o resto vira MP3 (320, 192 ou 128 kbps) | ffmpeg |
| 11 · Baixar tudo | — | a pasta inteira do projeto num zip, baixado sem ocupar o Drive |

Cada lista tem um **atalho** no topo (*todas*, *todas menos a voz*, *só baixo*…); as caixas só valem com *marcar abaixo*.

- **Projeto no Drive:** `<pasta de músicas>/workbench/<música>/` com `stems/`, `midi/`, `export/` e `project.json`. Cada etapa pula o que já existe (a menos que `REFAZER`), também numa sessão nova, e faz sozinha um stem que falta.
- **Instrumentos a partir do instrumental** (padrão): o separador de 6 stems roda na música já sem voz. A opção `mix` grava em outra pasta, para comparar as duas.
- **Voz e instrumental somam a música** (o instrumental é o resíduo `mix − voz`); o backing é `voz − voz principal`.
- **A voz para MIDI** é, por padrão, a mais limpa que existir: sem reverb e sem ruído, e a voz principal antes da voz inteira.
- **MIDIs afinados e no tempo da música:** a exportação tira o *pitch bend* de +1/3 de semitom do Basic Pitch e grava um tempo por compasso, tirado dos tempos detectados no áudio, então as barras de compasso da DAW caem nos tempos fortes da música (com um tempo fixo, numa banda de verdade, a grade escorrega quase um segundo até o fim). Há um `.mid` para a música inteira, para o instrumental e para cada parte.
- **Compasso e "um" (célula 6):** o automático só decide entre 4/4 e 3/4 e avisa quando não tem certeza; ouça a prévia e corrija. Os MIDIs, os acordes por compasso e o texto seguem essa escolha. Sem a célula 6, vale 4/4 a partir da primeira batida.
- **Fusão da voz:** os cortes de sílaba do GAME, com a altura e a força medidas de novo na gravação. Um `.csv` lista cada nota e o motivo de cada dúvida, e a exportação ganha `<música>__vocals_expressivo.mid`, com deslizes e vibrato.
- **MP3 do MIDI com o ritmo (célula 8):** a melodia, ou todas as partes, sobre a bateria transcrita; sem bateria, sobre uma marcação leve nas batidas da célula 6.
- **Espaço no Drive:** o que pesa são os stems em FLAC. Altura medida, ritmo, letra e fusão somam menos de 1 MB por música. O pacote e o MP3 são montados no disco do Colab e baixados, sem passar pelo Drive. A célula 9 mostra quanto cada arquivo ocupa.
- **Liberar espaço (célula 10, opcional):** escolha os stems que ficam em FLAC ou WAV e converta o resto em MP3, nesta música ou em todas. Primeiro mostra uma prévia; só converte com `CONFIRMAR`, e cada original só é apagado depois que a cópia foi conferida. Da voz, fica sem perda só a versão mais limpa. As outras células leem os stems em MP3 normalmente. Não tem volta sem separar de novo, e o espaço só é liberado ao esvaziar a lixeira do Drive.
- **Sempre a música inteira**, para os MIDIs baterem com o áudio. Para testar engines num trecho, use o bake-off.

## Comparar engines (bake-off)

`notebooks/MIDI_Engine_Bakeoff.ipynb` (lógica em `modules/bakeoff.py`) roda
alternativas às engines acima no **mesmo trecho** de uma música e compara as
saídas lado a lado:

| Etapa | Atual | Alternativas testadas |
|---|---|---|
| Separação | htdemucs_6s | **BS-RoFormer SW** (6 stems, via `audio-separator`) |
| Voz | Basic Pitch | **GAME** (OpenVPI, canto → notas, pesos ONNX) |
| Bateria | ADTOF | **ADT_STR** (2026, com velocity; ambiente Python 3.12 próprio) |
| Tudo | — | **MuScriptor** (Kyutai × Mirelo, mix inteiro → multi-track, pesos restritos) |

Ele mede tempo e memória de GPU de cada engine, calcula aproximações de
qualidade (concordância de croma com o stem e com o mix, ataques de bateria,
volume do stem), mostra piano rolls lado a lado e deixa ouvir cada MIDI. Com um
MIDI de referência que bata com a música (projeto da DAW, export do Suno…), dá
também a acurácia real (F1 de notas, padrão mir_eval). As músicas vêm da pasta
do Drive (padrão `áudio`, como nos outros notebooks) e os resultados vão para
`<pasta>/midi-bakeoff/<música>__<início>s+<duração>s/`. Com `SAVE_STEMS` na
última célula, os stems de cada separador também são salvos lá, em
`stems/<separador>/` (WAV ou FLAC de 24 bits, no volume original, de modo que
somados voltam ao mix). Arquivos que já existem são mantidos, a menos que
`OVERWRITE` esteja marcado, então dá para salvar os stems depois dos MIDIs.

O MuScriptor precisa de um token do Hugging Face no segredo `HF_TOKEN` do Colab,
depois de aceitar a licença em
[MuScriptor/muscriptor-medium](https://huggingface.co/MuScriptor/muscriptor-medium).
Sem ele, o notebook só pula essa engine.

## Montar as partes e gerar texto REMI (MIDI-TEXT v2)

`notebooks/Assemble_MIDI_to_REMI.ipynb` (lógica em `modules/remi.py`) junta os
MIDIs de cada parte numa música só e escreve a música no formato **MIDI-TEXT v2
(REMI-style)**, o mesmo do notebook *Song → Stems → MIDI v2*: tonalidade, tempo
e acordes no cabeçalho, e uma linha por nota com compasso, posição em 16ª,
início e duração exatos, nota, MIDI e velocity.

- **Entrada:** uma pasta ou `.zip` no Drive (ou enviado na hora) com os `.mid`
  do bake-off (`per_stem/`), arquivos com nomes simples (`bass.mid`,
  `musica_bateria.mid`…) e/ou uma voz `*_vocals.mid` (do Vocal Lab; também vale
  com sufixo, como `*_vocals_dry.mid`), que tem prioridade. Um MIDI já montado
  também serve: aí só o texto é gerado.
- **Afinação:** os pitch bends do Basic Pitch são descartados na montagem. Ele
  marca notas afinadas com +1/3 de semitom, e o bend fica valendo no canal até o
  próximo, então os instrumentos tocavam uns 33 cents acima da voz.
- **Tempo:** vem do arquivo de voz. Se nenhum arquivo trouxer tempo, a grade do
  chimbal da bateria orienta a detecção (evita, por exemplo, 107,7 BPM num
  bumbo pontuado quando a música está em ~160).
- **Saída:** `<pasta>/midi-montado/<música>/` com `<música>.mid` (voz em
  destaque, volume e pan por faixa), `<música>_instrumental.mid` e os dois
  `.remi.txt` correspondentes (com as velocities originais).
- **Áudio opcional:** com o áudio da música, compasso, tempo, tonalidade e
  acordes vêm dele, como no notebook v2. Sem ele, vêm de um render do MIDI.
- O texto volta ao MIDI sem perda (`remi.remi_text_to_midi`), e isso é
  conferido a cada arquivo escrito.

Também roda localmente:
`python -m modules.remi pasta_ou.zip saida/ --audio musica.flac`.

## Uso no Colab (recomendado)

Abra `notebooks/Song_to_Stems_to_MIDI.ipynb` (badge no topo do notebook),
rode a célula 1, **reinicie o runtime**, aponte `SONG_PATH` para a música e
rode o resto. O MIDI consolidado sai em `OUTPUT_ROOT/<track>/<track>.mid`.

## Uso local (CLI)

```bash
cd music-to-midi
pip install -r requirements.txt
pip install git+https://github.com/xavriley/ADTOF-pytorch.git   # bateria

python run.py "minha-musica.mp3" -o output/
# qualidade maior (mais lento), igual ao notebook Stems_4:
python run.py "minha-musica.mp3" -o output/ --shifts 5 --overlap 0.75
# sem a limpeza mono/denoise (transcreve o áudio cru do Demucs):
python run.py "minha-musica.mp3" -o output/ --no-clean
```

## Uso via Python

```python
from modules import song_to_midi

result = song_to_midi(
    "minha-musica.mp3",
    "output/",
    model="htdemucs_6s",     # 6 stems; use "htdemucs" p/ 4 stems mais rápido
    shifts=1, overlap=0.25,
)
print(result.merged_midi)                      # output/minha-musica/minha-musica.mid
print(result.transcription.total_notes)
for stem, r in result.transcription.stem_results.items():
    print(stem, r.engine, r.n_notes)
```

Etapas isoladas também estão expostas:

```python
from modules import separate_stems, batch_stems_to_midi

sep = separate_stems("song.mp3", "out/song/stems", model="htdemucs_6s")
res = batch_stems_to_midi("out/song/stems", "out/song/song.mid")
```

## Nota sobre Python 3.12 / Colab

`basic-pitch` 0.4.0 declara suporte só até Python 3.11 e, em Linux, puxa
`tensorflow<2.15.1` / `tflite-runtime` — sem wheel para 3.12 (que é o que o
Colab roda hoje). Workaround usado no notebook e no `requirements.txt`:
instalar `basic-pitch --no-deps` + `onnxruntime` e cair no backend **ONNX**
(modelo `nmp.onnx` já embutido). Ver
[spotify/basic-pitch#188](https://github.com/spotify/basic-pitch/issues/188).

## Licenças das engines

- **Demucs:** MIT
- **Basic Pitch:** Apache-2.0 (permissivo)
- **ADTOF-pytorch:** porte de [ADTOF](https://github.com/MZehren/ADTOF)
  (AGPL-3.0). Use o stem `drums` apenas se aceita a AGPL.

Só no bake-off:

- **MuScriptor:** código MIT, pesos CC BY-NC 4.0 (uso não comercial).
- **GAME:** código MIT; os pesos parecem ser CC BY-NC-SA 4.0 (segundo um
  espelho no Hugging Face; a página oficial do release não foi conferida).
- **ADT_STR:** CC BY-SA 4.0 (declarado no `pyproject.toml` do projeto).
- **BS-RoFormer SW / htdemucs_6s:** baixados pelo `audio-separator` (MIT).

## Estrutura

```
music-to-midi/
├── README.md
├── requirements.txt
├── run.py                                  # CLI local
├── input/                                  # solte aqui as músicas (notebook lista p/ escolher)
├── modules/
│   ├── __init__.py
│   ├── separate.py                         # Demucs: música → stems
│   ├── cleanup.py                          # mono + denoise + normalize (do Stems_4)
│   ├── transcribe.py                       # 1 stem → MIDI (Basic Pitch / ADTOF)
│   ├── batch.py                            # stems → MIDI multi-track
│   ├── analyze.py                          # piano roll PNG + MIDI-TEXT (+ text_to_midi)
│   ├── pipeline.py                         # song_to_midi() (cola tudo)
│   ├── bakeoff.py                          # compara engines alternativas num trecho
│   └── remi.py                             # monta as partes + texto MIDI-TEXT v2 (REMI)
└── notebooks/
    ├── Song_to_Stems_to_MIDI.ipynb         # workflow único (Colab)
    ├── MIDI_Engine_Bakeoff.ipynb           # bake-off de engines (Colab)
    └── Assemble_MIDI_to_REMI.ipynb         # monta as partes + texto REMI (Colab)
```
