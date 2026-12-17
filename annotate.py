import argparse
import gc
import gzip
import importlib
import json
import logging
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import sphn
import submitit
import torch
import torchaudio.functional as F
import whisper_timestamped as whisper

transcribe = importlib.import_module("whisper_timestamped.transcribe")
old_get_vad_segments = transcribe.get_vad_segments
logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000


# Extret de https://github.com/facebookresearch/flashy/blob/3881ba496437cbbc34aea21c6ea42453d298e006/flashy/utils.py#L41
@contextmanager
def write_and_rename(path: Path, mode: str = "wb", suffix: str = ".tmp", pid=False):
    """
    Escriu en un fitxer temporal amb el sufix indicat i després el renombra
    al nom correcte. Com que renombrar un fitxer és molt més ràpid que
    escriure'l, això elimina (o redueix molt) la probabilitat de deixar un
    fitxer a mitges si el procés es mata en el moment equivocat.
    """
    tmp_path = str(path) + suffix
    if pid:
        tmp_path += f".{os.getpid()}"
    with open(tmp_path, mode) as f:
        yield f
    os.rename(tmp_path, path)


def load_audio_paths(egs_path: Path) -> list[Path]:
    """Carrega les rutes d'àudio d'un fitxer egs JSONL.

    Args:
        egs_path (Path): Ruta al fitxer JSONL, pot estar comprimit amb gzip.
    Returns:
        Llista de rutes
    """
    open_fn = gzip.open if str(egs_path).lower().endswith(".gz") else open
    with open_fn(egs_path, "rb") as fp:  # type: ignore
        lines = fp.readlines()
    paths: list[Path] = []
    for line in lines:
        d = json.loads(line)
        paths.append(Path(d["path"]))
    return paths


def init_logging(verbose: bool = False):
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.DEBUG if verbose else logging.INFO,
        format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s",
        datefmt="%m-%d %H:%M:%S",
        force=True,
    )


def process_one(
    in_file: Path,
    out_file: Path,
    language: str,
    w_model,
    params: "Params",
    channel: int = 0,
    seek_time: float | None = None,
    duration: float | None = None,
):
    logger.debug("Carregant àudio %s", in_file)
    gc.collect()
    torch.cuda.empty_cache()
    x, sr = sphn.read(in_file, start_sec=seek_time, duration_sec=duration)
    x = torch.from_numpy(x).cuda()
    dur = x.shape[-1] / sr
    if dur > 3600 * 4:
        raise RuntimeError("El fitxer és massa llarg per ara.")
    vocals = x[channel][None]
    vocals = F.resample(vocals, sr, SAMPLE_RATE)
    sr = SAMPLE_RATE

    def new_get_vad_segments(*args, **kwargs):
        segs = old_get_vad_segments(*args, **kwargs)
        outs = []
        last_end = 0
        d = int(SAMPLE_RATE * params.keep_silence_in_segments)
        logger.debug("Reintroduint %d mostres als límits dels segments.", d)
        for seg in segs:
            outs.append(
                {"start": max(last_end, seg["start"] - d), "end": seg["end"] + d}
            )
            last_end = outs[-1]["end"]
        return outs

    if params.keep_silence_in_segments:
        transcribe.get_vad_segments = new_get_vad_segments  # type: ignore

    vocals = vocals.cpu()
    vocals = vocals.numpy()[0]
    chunks = []
    this_duration = vocals.shape[-1] / sr
    logger.debug("Transcrivint bloc en %s, de durada %.1f", language, this_duration)
    pipe_output = whisper.transcribe(
        w_model,
        vocals,
        language=language,
        vad="auditok" if this_duration > 10 else None,
        best_of=5,
        beam_size=5,
        temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        verbose=None,
    )

    for segment in pipe_output["segments"]:
        if "words" not in segment:
            logger.error("Sense paraules a %s: %r", in_file, segment)
            continue
        for word in segment["words"]:
            try:
                chunks.append(
                    {"text": word["text"], "timestamp": (word["start"], word["end"])}
                )
            except KeyError:
                logger.error("Falta una clau a %s: %r", in_file, word)
                raise
    outputs = {
        "alignments": [
            [chunk["text"], chunk["timestamp"], "SPEAKER_MAIN"] for chunk in chunks
        ]
    }
    logger.debug("Whisper aplicat.")
    with write_and_rename(out_file, "w", pid=True) as f:
        json.dump(outputs, f, ensure_ascii=False)
    logger.debug("Fitxer escrit %s", out_file)


def cast_model_to_fp16(model):
    """Passa els pesos del model a fp16 (large-v3: 6,2 GB -> 3,1 GB de VRAM).

    whisper_timestamped carrega el model en fp32 encara que fp16=True (fp16 només
    s'aplica a la mel), i en una GPU de 8 GB large-v3 no hi cap. Les LayerNorm s'han
    de quedar en fp32: whisper les executa en fp32 (LayerNorm.forward fa
    super().forward(x.float())) i fallen amb error de tipus si el pes és half.
    """
    import whisper.model as wm

    model = model.half()
    for mod in model.modules():
        if isinstance(mod, wm.LayerNorm):
            mod.float()
    return model


def use_fp16(device: torch.device) -> bool:
    """Decideix si passar el model a fp16: WHISPER_FP16=1|0|auto (per defecte auto).

    auto: fp16 si la GPU té menys de 16 GB de VRAM (large-v3 en fp32 no hi entra).
    """
    setting = os.environ.get("WHISPER_FP16", "auto").strip().lower()
    if setting in ("1", "true", "yes", "si", "sí"):
        return True
    if setting in ("0", "false", "no"):
        return False
    if device.type != "cuda":
        return False
    total_gb = torch.cuda.get_device_properties(device).total_memory / 1e9
    return total_gb < 16.0


def run(params: "Params", shard: int = 0):
    init_logging(params.verbose)
    # local_rank = dora.distrib.get_distrib_spec().local_rank
    # shard += local_rank
    local_rank = 0
    logger.info("Hola món, aquest és el shard %d / %d.", shard, params.shards)
    params.shard = shard
    torch.cuda.set_device(local_rank)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(local_rank)
    os.environ["OMP_NUM_THREADS"] = "2"

    logger.info("Carregant tots els models.")
    device = torch.device(f"cuda:{local_rank}")
    w_model = whisper.load_model(params.whisper_model, device=device)
    if use_fp16(device):
        w_model = cast_model_to_fp16(w_model)
        logger.info(
            "Model en fp16 (VRAM %.2f GB).",
            torch.cuda.memory_allocated(device) / 1e9,
        )

    logger.info("Carregant egs %s.", params.egs)
    paths = load_audio_paths(params.egs)
    kept_paths = paths[shard :: params.shards]
    logger.info("Processant % 8d fitxers de % 8d.", len(kept_paths), len(paths))
    del paths

    for idx, path in enumerate(kept_paths):
        if (idx + 1) % 100 == 0:
            logger.info("Processant % 8d / % 8d fitxers.", idx + 1, len(kept_paths))
        out_file = path.with_suffix(".json")
        err_file = path.with_suffix(".json.err")
        if out_file.exists():
            continue
        if err_file.exists() and not params.rerun_errors:
            continue
        try:
            if path.stat().st_size < 1000:
                logger.warning("Fitxer massa petit detectat: %s", path)
                continue
            logger.debug("Processant fitxer %s, el fitxer de sortida és %s", path, out_file)
            process_one(
                path,
                out_file,
                channel=0,
                language=params.lang,
                w_model=w_model,
                params=params,
            )
        except Exception as err:
            if "cuda" in repr(err).lower():
                raise
            logger.exception("Error processant %s", path)
            err_file.touch()
            continue


@dataclass
class Params:
    egs: Path
    verbose: bool
    lang: str
    whisper_model: str
    keep_silence_in_segments: float
    rerun_errors: bool
    shards: int
    shard: int = 0


def main():
    parser = argparse.ArgumentParser(
        description="Anota àudios amb transcripcions i diarització."
    )
    parser.add_argument("egs", type=Path, help="Ruta al fitxer egs jsonl.gz")
    parser.add_argument(
        "--log_folder", type=Path, default=Path.home() / "tmp" / "mass_annotate"
    )
    parser.add_argument(
        "-S", "--shards", type=int, default=1, help="Nombre de shards a llançar."
    )
    parser.add_argument("--lang", default="en", help="Força l'idioma.")
    parser.add_argument(
        "--partition", default="", help="Quina partició de Slurm fer servir."
    )
    parser.add_argument(
        "--whisper_model",
        default="medium",
        help="Quin Whisper fer servir; fes servir medium per a estèreo!",
    )
    parser.add_argument(
        "--rerun_errors",
        action="store_true",
        help="Ignora els errors previs i torna a processar els fitxers fallats.",
    )
    parser.add_argument(
        "--keep_silence_in_segments",
        type=bool,
        default=True,
        help="Conserva part del silenci al principi / final dels segments"
        " a whisper timestamped. Això pot mitigar paraules mal col·locades.",
    )
    parser.add_argument(
        "-l", "--local", action="store_true", help="Executa-ho en local per depurar."
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Registre detallat."
    )

    args = parser.parse_args()

    init_logging(args.verbose)
    kwargs = dict(args.__dict__)
    kwargs.pop("local")
    kwargs.pop("partition")
    kwargs.pop("log_folder")
    params = Params(**kwargs)

    if args.local:
        params.shards = 1
        run(params)
    else:
        executor = submitit.SlurmExecutor(folder=args.log_folder)
        executor.update_parameters(
            cpus_per_task=6,
            ntasks_per_node=1,
            gpus_per_node=1,
            time=60 * 24 * 10,
            signal_delay_s=30,
            partition=args.partition,
            stderr_to_stdout=True,
            array_parallelism=1000,
            exclude="",
            job_name="annotate",
        )
        jobs = []
        with executor.batch():
            for shard in range(args.shards):
                jobs.append(executor.submit(run, params, shard))
        print("Job id:", jobs[0].job_id)
        while True:
            done = 0
            for job in jobs:
                if job.done():
                    done += 1
            print(f"{done:04d} / {len(jobs):04d} jobs done.", end="\r")
            if done == len(jobs):
                break
            time.sleep(10.0)


if __name__ == "__main__":
    main()
