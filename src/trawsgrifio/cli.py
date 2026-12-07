"""trawsgrifio FILE_OR_DIR... [--lang cy|es|auto] [--out DIR] [--format vtt,txt]"""
import argparse
import sys
import time
from pathlib import Path

from . import __version__, engine, writers
from .filters import pick_language
from .gpulock import gpu_lock
from .presets import DETECT_MODEL, PRESETS

MEDIA = {".m4a", ".mp3", ".mp4", ".wav", ".ogg", ".opus", ".flac", ".webm", ".mkv", ".aac", ".mov"}


def inputs(args) -> list[Path]:
    files: list[Path] = []
    for p in map(Path, args.paths):
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in MEDIA) if p.is_dir() else [p]
    if args.ids:
        base = Path(args.audio_dir)
        for vid in Path(args.ids).read_text().replace(",", "\n").split():
            hit = sorted(base.glob(f"{vid}.*"))
            if hit:
                files.append(hit[0])
            else:
                print(f"missing {vid}", flush=True)
    return files


def parse(argv=None):
    ap = argparse.ArgumentParser(prog="trawsgrifio", description="Welsh / Spanish transcription with Whisper.")
    ap.add_argument("paths", nargs="*", help="audio/video files or folders")
    ap.add_argument("--lang", choices=sorted(PRESETS), default="cy", help="preset (default: cy)")
    ap.add_argument("--model", help="override the preset's model (Hugging Face id or CT2 path)")
    ap.add_argument("--out", default="out", help="output folder (default: out)")
    ap.add_argument("--format", default="json,vtt", help="comma list of json,vtt,srt,txt (json is always written)")
    ap.add_argument("--ids", help="file of ids (one per line or comma-separated), looked up in --audio-dir")
    ap.add_argument("--audio-dir", default="audio")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0: library default)")
    ap.add_argument("--force", action="store_true", help="redo files that already have output")
    ap.add_argument("--version", action="version", version=__version__)
    a = ap.parse_args(argv)
    a.formats = sorted({"json", *(f.strip() for f in a.format.split(",") if f.strip())})
    bad = set(a.formats) - set(writers.WRITERS)
    if bad:
        ap.error(f"unknown format(s): {', '.join(sorted(bad))}")
    if not a.paths and not a.ids:
        ap.error("give files, folders or --ids")
    return a


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def main(argv=None) -> int:
    a = parse(argv)
    out = Path(a.out)
    todo = [p for p in inputs(a) if a.force or not (out / f"{p.stem}.json").exists()]
    if not todo:
        log("nothing to do")
        return 0
    device = engine.resolve_device(a.device)
    preset = PRESETS[a.lang]
    failed = 0
    with gpu_lock(device == "cuda"):
        models: dict[str, object] = {}

        def get(name):
            if name not in models:
                log(f"loading {name} on {device}")
                models[name] = engine.load(name, device, a.threads)
            return models[name]

        for p in todo:
            t = time.time()
            try:
                lang, det, prob = preset.language, None, None
                if lang is None:
                    det, prob = engine.detect(get(DETECT_MODEL), p)
                    lang = pick_language(det, prob)
                name = a.model or (PRESETS[lang].model if preset.language is None else preset.model)
                r = engine.transcribe(get(name), name, p, lang, det, prob)
                writers.write(r, out, a.formats)
                log(f"ok {r.id} {lang} {r.duration:.0f}s in {time.time() - t:.0f}s")
            except Exception as e:  # keep going; a failed file is retried on the next run
                failed += 1
                log(f"error {p.stem}: {e}")
    log(f"finished {len(todo) - failed}/{len(todo)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
