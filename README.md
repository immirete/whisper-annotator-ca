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
└── egs/                # Fitxers JSONL {"path": "..."} generats per transcribe.sh
```

## Requisits

- GPU NVIDIA amb CUDA (l'script fa servir `torch.cuda`; provat amb RTX 3090 24 GB).
- [`uv`](https://docs.astral.sh/uv/) per gestionar el venv amb Python 3.10.
- `ffmpeg` al PATH (per llegir MP3/FLAC).
- VRAM orientativa: `medium` ~5 GB, `large-v3` ~10 GB en fp32.

## Instal·lació

```bash
git clone <url-del-repo> annotator
cd annotator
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

### Triar model de Whisper

Es controla amb la variable d'entorn `MODEL` (per defecte `medium`):

```bash
MODEL=large-v3 ./transcribe.sh el_meu_audio.wav     # millor model multilingüe d'OpenAI (~3 GB)
MODEL=ca ./transcribe.sh el_meu_audio.wav           # afinat en català (Projecte Aina, ~6,2 GB)
MODEL=ca-turbo ./transcribe.sh el_meu_audio.wav     # afinat en català, ràpid (~0,8 GB)
MODEL=small ./transcribe.sh el_meu_audio.wav        # proves ràpides
```

| Valor `MODEL` | Model | Mida descàrrega | Notes |
|---|---|---|---|
| `tiny` / `base` / `small` | Whisper d'OpenAI | 75 MB – 1 GB | Només per proves |
| `medium` | Whisper d'OpenAI | ~1,5 GB | Per defecte |
| `large-v3` | Whisper d'OpenAI | ~3 GB | Bon català, referència multilingüe |
| `large-v3-turbo` | Whisper d'OpenAI | ~1,6 GB | Ràpid, lleugerament menys precís |
| `ca` | `projecte-aina/whisper-large-v3-ca-3catparla` | ~6,2 GB | Millor qualitat en català (3CatParla) |
| `ca-turbo` | `duhow/whisper-large-v3-turbo-cat` | ~0,8 GB | Català + ràpid |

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

Exemple: `MODEL=ca WHISPER_LANG=ca ./transcribe.sh audios/entrevista.wav`

## Notes utilitzades

- S'ha provat amb català (`WHISPER_LANG=ca`) i models `tiny`, `duhow/whisper-large-v3-turbo-cat`.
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
- Els models de Whisper aquí referenciats tenen les seves pròpies llicències
  (OpenAI, Projecte Aina, etc.); comprova-les abans de distribuir-ne resultats.
