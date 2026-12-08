"""Load a model once and transcribe files chunk by chunk, timestamps shifted to the whole file."""
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from . import audio, filters

DECODE = dict(beam_size=5, vad_filter=False, condition_on_previous_text=False)


@dataclass
class Result:
    id: str
    model: str
    language: str
    detected: str | None
    probability: float | None
    duration: float
    segments: list[dict]  # {"s", "e", "text", "lp", "ns", "cr"}


def cuda_count() -> int:
    import ctranslate2
    return ctranslate2.get_cuda_device_count()


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    return "cuda" if cuda_count() > 0 else "cpu"


def model_dir(model: str, local_only: bool) -> str:
    """Folder with everything faster-whisper needs, tokenizer included.

    Models without a tokenizer.json (techiaith's, for one) make faster-whisper fetch Whisper's tokenizer
    from the Hugging Face Hub on every load. Here it comes from the cache once, and the model's files
    plus that tokenizer are linked into one folder that loads with no network at all.
    """
    from faster_whisper.utils import download_model
    from huggingface_hub import hf_hub_download
    src = Path(model) if Path(model).is_dir() else Path(download_model(model, local_files_only=local_only))
    if (src / "tokenizer.json").exists():
        return str(src)
    tok = hf_hub_download("openai/whisper-tiny", "tokenizer.json", local_files_only=local_only)
    cache = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    merged = cache / "trawsgrifio" / model.replace("/", "--")
    merged.mkdir(parents=True, exist_ok=True)
    for f in [*src.iterdir(), Path(tok)]:
        link = merged / f.name
        link.unlink(missing_ok=True)
        link.symlink_to(f.resolve())
    return str(merged)


def load(model: str, device: str, threads: int = 0, index: int = 0):
    """Load from the local cache with no network at all; download only on first use."""
    from faster_whisper import WhisperModel
    from huggingface_hub.errors import LocalEntryNotFoundError
    try:
        path = model_dir(model, local_only=True)
    except LocalEntryNotFoundError:
        path = model_dir(model, local_only=False)
    return WhisperModel(path, device=device, device_index=index, compute_type="int8", cpu_threads=threads)


def names_prompt(arg: str | None) -> str | None:
    """--names: a comma-separated list, or @FILE with one name per line -> Whisper's initial prompt.

    Whisper can't know proper names (poets, competitors, places); naming them in the prompt makes it
    spell them that way, e.g. "Owen Tudur Jones" instead of "Owen Didier Jones". Whisper reads at most
    224 prompt tokens, so keep the list to the names that matter (roughly 40-60 names).
    """
    if not arg:
        return None
    text = Path(arg[1:]).read_text(encoding="utf-8") if arg.startswith("@") else arg
    names = [n.strip() for n in text.replace("\n", ",").split(",") if n.strip()]
    return ", ".join(names) + "." if names else None


def _rows(segs, offset: float) -> list[dict]:
    return [{"s": round(s.start + offset, 2), "e": round(s.end + offset, 2), "text": s.text.strip(),
             "lp": round(s.avg_logprob, 3), "ns": round(s.no_speech_prob, 3), "cr": round(s.compression_ratio, 2)}
            for s in segs if not filters.is_junk(s.text)]


def transcribe(model, model_name: str, src: Path, language: str, detected=None, probability=None,
               chunk: int = audio.CHUNK, prompt: str | None = None) -> Result:
    dur = audio.duration(src)
    rows: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "c.wav"
        for start in audio.chunk_starts(dur, chunk):
            audio.cut(src, start, wav, chunk)
            segs, _ = model.transcribe(str(wav), language=language, initial_prompt=prompt, **DECODE)
            rows += _rows(segs, start)
    if sum(len(r["text"].split()) for r in rows) < filters.MIN_WORDS:
        rows = []
    return Result(src.stem, model_name, language, detected, probability, round(dur, 1), rows)


def detect(model, src: Path) -> tuple[str, float]:
    """Whisper's language detection on the first 30 s of the file."""
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "d.wav"
        audio.cut(src, 0, wav, 30)
        _, info = model.transcribe(str(wav), **DECODE)
        return info.language, info.language_probability


def share_encoder(model, on: bool = True):
    """Let language detection and transcription of the same audio share one encoder pass.

    faster-whisper encodes the audio once in detect_language and again in transcribe. With this, the second
    call reuses the first result when the (padded) features are identical; otherwise it encodes as usual.
    """
    if not hasattr(model, "_encode_uncached"):
        model._encode_uncached, model._enc_cache = model.encode, (None, None)

        def encode(features):
            if not model._share:
                return model._encode_uncached(features)
            key = (features.shape, hash(features.tobytes()))
            if model._enc_cache[0] != key:
                model._enc_cache = (key, model._encode_uncached(features))
            else:
                model._enc_hits = getattr(model, "_enc_hits", 0) + 1
            return model._enc_cache[1]

        model.encode = encode
    model._share = on
