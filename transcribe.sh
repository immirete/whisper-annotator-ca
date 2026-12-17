#!/usr/bin/env bash
# Transcriu un àudio de audios/ amb annotate.py (Whisper + marques de temps per paraula).
# Ús:
#   ./transcribe.sh audio.wav        (o només 'audio'; es busca a audios/)
#   ./transcribe.sh /ruta/abs.wav    (ruta arbitrària; el .json s'escriu al costat de l'àudio)
# Sortida: audios/<nom>.json amb {"alignments": [[paraula, [start, end], "SPEAKER_MAIN"], ...]}
# Variables d'entorn:
#   MODEL=large-v3   tiny|base|small|medium|large-v3|large-v3-turbo|ca|ca-turbo|<repo Hugging Face>  (per defecte: large-v3)
#                    large-v3   = Whisper large-v3 d'OpenAI (millor provat en català, WER 0–1 %; ~3 GB)
#                    ca         = projecte-aina/whisper-large-v3-ca-3catparla (afinat en català, ~6,2 GB)
#                    ca-turbo   = duhow/whisper-large-v3-turbo-cat (~0,8 GB, més ràpid; talla en àudios llargs)
#   WHISPER_LANG=ca  idioma                                                                (per defecte: ca)
#   VERBOSE=0        silencia el registre d'annotate.py
#   WHISPER_FP16     auto|1|0  pesos en fp16 (auto: 1 si la GPU té <16 GB de VRAM)
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
PY="$DIR/.venv/bin/python"
EGS_DIR="$DIR/egs"
AUDIOS="$DIR/audios"
MODEL="${MODEL:-large-v3}"
WLANG="${WHISPER_LANG:-ca}"
VERBOSE="${VERBOSE:-1}"

# Àlies: models Whisper afinats en català
case "$MODEL" in
  ca)       MODEL="projecte-aina/whisper-large-v3-ca-3catparla" ;;
  ca-turbo) MODEL="duhow/whisper-large-v3-turbo-cat" ;;
esac

if [ $# -lt 1 ]; then
  echo "Ús: $0 <audio.wav|nom_sense_extensio|ruta>" >&2
  exit 1
fi

ARG="$1"
AUDIO=""
if [ -f "$ARG" ]; then
  AUDIO="$(readlink -f "$ARG")"
else
  for cand in "$AUDIOS/$ARG" "$AUDIOS/$ARG.wav" "$AUDIOS/$ARG.mp3" "$AUDIOS/$ARG.flac" \
              "$AUDIOS/exemples/$ARG" "$AUDIOS/exemples/$ARG.wav" "$AUDIOS/exemples/$ARG.mp3" "$AUDIOS/exemples/$ARG.flac"; do
    if [ -f "$cand" ]; then AUDIO="$(readlink -f "$cand")"; break; fi
  done
fi
if [ -z "$AUDIO" ]; then
  echo "ERROR: no trobo l'àudio '$ARG' (provat a $AUDIOS)." >&2
  exit 1
fi

# 1) venv: es crea/repara automàticament si cal
if [ ! -x "$PY" ]; then
  echo "No hi ha venv, creant-lo..."
  "$DIR/setup_venv.sh"
fi

# 2) egs jsonl amb el nom de l'àudio
mkdir -p "$EGS_DIR"
BASE="$(basename "${AUDIO%.*}")"
EGS="$EGS_DIR/$BASE.jsonl"
printf '{"path": "%s"}\n' "$AUDIO" > "$EGS"

echo "Àudio : $AUDIO"
echo "Model : $MODEL  lang: $WLANG  egs: $EGS"
echo "Sortida: ${AUDIO%.*}.json"

# 3) executar annotate.py en local (sense Slurm)
ARGS=("$EGS" --local --lang "$WLANG" --whisper_model "$MODEL" --rerun_errors)
[ "$VERBOSE" = "1" ] && ARGS+=(-v)
cd "$DIR"
"$PY" annotate.py "${ARGS[@]}"

OUT="${AUDIO%.*}.json"
if [ -f "$OUT" ]; then
  echo "OK -> $OUT"
else
  echo "ERROR: no s'ha generat $OUT (mira el registre de dalt)." >&2
  exit 1
fi
