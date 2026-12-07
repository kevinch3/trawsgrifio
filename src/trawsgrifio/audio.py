"""ffprobe / ffmpeg helpers. Long files are cut into one-hour 16 kHz mono WAV chunks:
multi-hour sessions ran an 8 GB GPU out of memory in one piece."""
import subprocess
from pathlib import Path

CHUNK = 3600


def duration(p: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                       capture_output=True, text=True)
    return float(r.stdout.strip() or 0)


def chunk_starts(dur: float, size: int = CHUNK) -> list[int]:
    """Start offsets (s) of each chunk; always at least one."""
    return list(range(0, max(int(dur), 1), size))


def cut(p: Path, start: int, dest: Path, size: int = CHUNK) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-t", str(size), "-i", str(p),
                    "-ac", "1", "-ar", "16000", str(dest)], check=True)
