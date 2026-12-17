# Anotador d'àudio en català (Whisper + marques de temps)

Eina per transcriure àudios en català amb **marques de temps a nivell de paraula**
i generar un JSON compatible amb el pipeline d'anotació de
[moshi-finetune](https://github.com/kyutai-labs/moshi-finetune).

Pensada per preparar dades d'entrenament de models de veu full-duplex
(Moshi / Kyutai) en català, però serveix per a qualsevol transcripció
alineada d'àudio.

## Què fa

- Llegeix un àudio (WAV / MP3 / FLAC) i n'extreu la transcripció amb
  `whisper_timestamped` (Whisper d'OpenAI + alineament temporal).
- Escriu un fitxer `<nom>.json` al costat de l'àudio amb aquest format:

```json
{
  "alignments": [
    ["Hola,", [0.0, 0.32], "SPEAKER_MAIN"],
    ["com", [0.32, 0.48], "SPEAKER_MAIN"],
    ["estàs?", [0.48, 0.92], "SPEAKER_MAIN"]
  ]
}
```

- Cada element és `[paraula, [inici_segons, final_segons], etiqueta_parlant]`.
- Només transcriu el **canal 0** (esquerre) dels àudios estèreo. Si treballes
  amb el conveni agent (Ch0) / usuari (Ch1), això és exactament el que vols
  per al canal de l'agent.
- Si ja existeix `<nom>.json`, el salta (idempotent). Els errors deixen un
  `<nom>.json.err` i es poden reintentar amb `--rerun_errors`
  (`transcribe.sh` ho passa sempre).

## Estructura

```
annotator/
├── annotate.py         # Anotador (derivat de moshi-finetune, comentaris en català)
├── transcribe.sh       # Llançador: ./transcribe.sh <àudio>
├── setup_venv.sh       # Crea/repara el venv individual (.venv) amb requirements.txt
├── activate.sh         # source ./activate.sh -> comprova el venv i l'activa a la shell actual
├── requirements.txt    # Dependències fixades (torch cu121, whisper-timestamped, ...)
├── audios/             # Deixa els àudios aquí (els .json surten al costat)
│   └── exemples/       # 3 clips d'exemple (Common Voice SPS ca 6.0, CC0)
├── referencies/        # Transcripcions de referència i JSON esperats dels exemples
└── egs/                # Fitxers JSONL {"path": "..."} generats per transcribe.sh
```

## Requisits

- GPU NVIDIA amb CUDA (l'script fa servir `torch.cuda`; provat amb RTX 3090 24 GB).
- [`uv`](https://docs.astral.sh/uv/) per gestionar el venv amb Python 3.10.
- `ffmpeg` al PATH (per llegir MP3/FLAC).
- VRAM orientativa: `large-v3` ~3 GB en fp16 (automàtic en GPU de <16 GB, vegeu
  `WHISPER_FP16`), ~6,2 GB en fp32; `medium` ~3 GB en fp32. Amb 8 GB de VRAM cal
  fp16 (activació automàtica) si no es vol baixar de model.

## Instal·lació

```bash
git clone https://github.com/immirete/whisper-annotator-ca.git
cd whisper-annotator-ca
./setup_venv.sh
```

`setup_venv.sh` crea `.venv` (Python 3.10) si no existeix, instal·la
`requirements.txt` i comprova imports + CUDA. Si ja existeix un venv vàlid,
no toca res. Amb `./setup_venv.sh --shell` obre una shell amb el venv activat.

Per activar el venv a la teva shell actual:

```bash
source ./activate.sh
```

## Ús

```bash
# Copia l'àudio a audios/ i llança'l (amb o sense extensió)
cp ~/el_meu_audio.wav audios/
./transcribe.sh el_meu_audio.wav
./transcribe.sh el_meu_audio

# També accepta una ruta arbitrària
./transcribe.sh /ruta/absoluta/audio.wav
```

Sortida: `audios/el_meu_audio.json`.

### Prova ràpida amb els exemples inclosos

El repo inclou 3 clips d'exemple a `audios/exemples/` (extrets de
Common Voice Spontaneous Speech ca 6.0, llicència CC0) per comprovar que la
instal·lació funciona sense descarregar cap corpus:

```bash
# Després de ./setup_venv.sh, des de l'arrel del repo:
./transcribe.sh spontaneous-speech-ca-63727.mp3
# (també pots passar el nom amb extensió, el nom sense extensió o la ruta completa;
#  el model per defecte ja és large-v3, el millor provat en català)
```

Sortida generada: `audios/exemples/spontaneous-speech-ca-63727.json`.
Els altres dos clips es llancen igual: `spontaneous-speech-ca-66727.mp3`
(20,2 s) i `spontaneous-speech-ca-66728.mp3` (39,4 s).

Per comprovar el resultat:

- `referencies/transcripcions-referencia.tsv` conté la transcripció humana
  de referència (columnes `audio_file`, `duration_ms`, `prompt`,
  `transcription`, ...) tal com surt del TSV oficial del corpus.
- `referencies/<clip>.json` conté la sortida esperada amb `MODEL=large-v3`
  (mateixes paraules i timestamps aproximats).

Resultats de referència amb `MODEL=large-v3` (WER normalitzat: minúscules,
sense puntuació ni apòstrofs):

| Clip | Durada | Paraules ref. | WER large-v3 |
|---|---|---|---|
| `spontaneous-speech-ca-63727` | 5,9 s | 9 | 0,000 |
| `spontaneous-speech-ca-66727` | 20,2 s | 46 | 0,000 |
| `spontaneous-speech-ca-66728` | 39,4 s | 102 | 0,010 |

Important: amb `ca-turbo` els clips llargs (més de ~12 s) es tallen a mitges
(WER 0,43–0,52); fes servir `large-v3` per a aquests exemples i per al corpus.

### Triar model de Whisper

El model per defecte és **`large-v3`** (Whisper large-v3 d'OpenAI, ~3 GB),
perquè és el que millor ha funcionat en català a la validació (WER 0–1 %
sobre el corpus Common Voice SPS ca 6.0). El pots canviar amb la variable
d'entorn `MODEL`, puntualment o de forma permanent:

```bash
# Puntual (només per a aquesta comanda)
./transcribe.sh el_meu_audio.wav                        # large-v3 (per defecte)
MODEL=small ./transcribe.sh el_meu_audio.wav            # proves ràpides
MODEL=ca ./transcribe.sh el_meu_audio.wav               # afinat en català (Projecte Aina, ~6,2 GB)
MODEL=ca-turbo ./transcribe.sh el_meu_audio.wav         # afinat en català, ràpid (~0,8 GB)
MODEL=large-v3-turbo ./transcribe.sh el_meu_audio.wav   # turbo d'OpenAI (~1,6 GB)

# Permanent per a tota la sessió de shell
export MODEL=ca

# Permanent en el codi: canvia la línia MODEL="${MODEL:-large-v3}" de transcribe.sh
```

| Valor `MODEL` | Model | Mida descàrrega | Notes |
|---|---|---|---|
| `large-v3` | Whisper d'OpenAI | ~3 GB | **Per defecte**. Millor provat en català (WER 0–1 %) |
| `tiny` / `base` / `small` | Whisper d'OpenAI | 75 MB – 1 GB | Només per proves |
| `medium` | Whisper d'OpenAI | ~1,5 GB | Opció intermèdia |
| `large-v3-turbo` | Whisper d'OpenAI | ~1,6 GB | Ràpid, lleugerament menys precís |
| `ca` | `projecte-aina/whisper-large-v3-ca-3catparla` | ~6,2 GB | Afinat en català (3CatParla); no provat en la validació |
| `ca-turbo` | `duhow/whisper-large-v3-turbo-cat` | ~0,8 GB | Català + ràpid; talla la transcripció en àudios de >12 s |

També pots passar directament un identificador de Hugging Face o una ruta a un
`.pt` d'OpenAI:

```bash
MODEL=HiTZ/whisper-large-v3-ca ./transcribe.sh el_meu_audio.wav
MODEL=/ruta/model.pt ./transcribe.sh el_meu_audio.wav
```

Els models d'OpenAI es baixen a `~/.cache/whisper`; els de Hugging Face a
`~/.cache/huggingface/hub`.

### Altres variables

| Variable | Per defecte | Descripció |
|---|---|---|
| `WHISPER_LANG` | `ca` | Idioma forçat a Whisper |
| `VERBOSE` | `1` | `0` silencia el registre d'annotate.py |
| `WHISPER_FP16` | `auto` | `1` força pesos en fp16 (meitat de VRAM), `0` fp32; `auto` = fp16 si la GPU té <16 GB |

Exemple: `MODEL=ca WHISPER_LANG=ca ./transcribe.sh audios/entrevista.wav`

## Notes utilitzades

- S'ha provat amb català (`WHISPER_LANG=ca`) i models `tiny`, `large-v3` i
  `duhow/whisper-large-v3-turbo-cat` sobre el corpus Common Voice Spontaneous
  Speech ca 6.0 (vegeu la secció de prova ràpida).
- `large-v3` és el model per defecte i dona WER 0–1 % en els 3 clips
  d'exemple; `ca-turbo` talla la transcripció en àudios de més de ~12 s
  (comportament del model, reproduïble amb whisper_timestamped directament,
  no de l'script).
- Els models afinats en català de Hugging Face es carreguen via `transformers`;
  `whisper_timestamped` reconstrueix els caps d'alineament i avisa
  `Could not retrieve alignment heads : taking all attention heads from the top layers`
  (normal, les marques de temps segueixen sortint).
- Els fitxers de menys de 1000 bytes s'ignoren.
- Els àudios de més de 4 hores donen error (`File is too long for now`).

## Crèdits i llicència

- `annotate.py` és una adaptació de l'script homònim de
  [kyutai-labs/moshi-finetune](https://github.com/kyutai-labs/moshi-finetune)
  (llicència Apache 2.0), amb els comentaris i missatges traduïts al català.
- Els àudios de `audios/exemples/` i les seves transcripcions de referència
  provenen de Mozilla Common Voice Spontaneous Speech ca 6.0
  (`sps-corpus-6.0-2026-12-04-ca`), llicència CC0.
- Els models de Whisper aquí referenciats tenen les seves pròpies llicències
  (OpenAI, Projecte Aina, etc.); comprova-les abans de distribuir-ne resultats.
