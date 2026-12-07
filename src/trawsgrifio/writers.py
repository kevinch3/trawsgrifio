"""Output formats. json keeps the archive's out-cy schema so its reconstruction reads it unchanged."""
import json
from pathlib import Path

from .engine import Result

NOTE = "generated, not checked"


def ts(s: float, sep: str = ".") -> str:
    ms = round(s * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    sec, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{sec:02d}{sep}{ms:03d}"


def to_json(r: Result) -> str:
    d = {"id": r.id, "model": r.model, "language": r.language, "duration": r.duration, "segments": r.segments}
    if r.detected:
        d |= {"detected": r.detected, "probability": round(r.probability, 3)}
    return json.dumps(d, ensure_ascii=False)


def to_vtt(r: Result) -> str:
    out = ["WEBVTT", "", f"NOTE {r.model}, language {r.language}; {NOTE}", ""]
    for g in r.segments:
        out += [f"{ts(g['s'])} --> {ts(g['e'])}", g["text"], ""]
    return "\n".join(out)


def to_srt(r: Result) -> str:
    out = []
    for i, g in enumerate(r.segments, 1):
        out += [str(i), f"{ts(g['s'], ',')} --> {ts(g['e'], ',')}", g["text"], ""]
    return "\n".join(out)


def to_txt(r: Result) -> str:
    return "\n".join(g["text"] for g in r.segments) + ("\n" if r.segments else "")


WRITERS = {"json": to_json, "vtt": to_vtt, "srt": to_srt, "txt": to_txt}


def write(r: Result, out: Path, formats: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for f in formats:
        # json is always written (it marks the file done); text formats only when there is speech.
        if f == "json" or r.segments:
            (out / f"{r.id}.{f}").write_text(WRITERS[f](r), encoding="utf-8")
