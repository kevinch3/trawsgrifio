"""trawsgrifio live SOURCE: rolling captions from a live stream, a microphone or a file played in real time.

ffmpeg turns any source into 16 kHz mono PCM. Silero VAD (bundled with faster-whisper) finds pauses, and
each utterance is transcribed as soon as the speaker pauses, or after --max-len seconds of unbroken speech.
Captions trail the speaker by roughly the utterance's length plus a second or two.

  trawsgrifio live srt://0.0.0.0:9000?mode=listener     # e.g. OBS or a phone app sending SRT
  trawsgrifio live udp://0.0.0.0:5000                   # ffmpeg -f mpegts udp://kpc:5000 from another machine
  trawsgrifio live https://example.org/radio.mp3
  trawsgrifio live pulse:default                        # a microphone (alsa:hw:0 also works)
  trawsgrifio live recording.m4a                        # a file, read at real-time speed (test without a stream)
"""
import argparse
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from . import engine, filters
from .gpulock import claim_gpu, no_gpu
from .presets import PRESETS

SR = 16000
BLOCK = SR // 2  # read half a second at a time
# No temperature fallback: over unclear audio Whisper's retries can take 10 s or more, and a live caption
# that late is useless. One pass, beam search as in file mode.
LIVE_DECODE = {**engine.DECODE, "temperature": 0.0}


def ffmpeg_cmd(source: str, realtime: bool) -> list[str]:
    if source.startswith(("alsa:", "pulse:")):
        fmt, dev = source.split(":", 1)
        inp = ["-f", fmt, "-i", dev]
    else:
        inp = (["-re"] if realtime else []) + ["-i", source]
    return ["ffmpeg", "-v", "error", "-nostdin", *inp, "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]


class Cutter:
    """Decides when to transcribe the live buffer.

    cut(buf) returns ("speech", start, end): transcribe buf[start:end] and drop buf[:end];
    ("drop", 0, end): silence, drop buf[:end]; or None: wait for more audio.
    `vad(buf)` returns speech spans as (start, end) sample indexes.
    """

    def __init__(self, vad, pause: float = 0.6, max_len: float = 15.0, idle: float = 5.0):
        self.vad, self.pause, self.max_len, self.idle = vad, int(pause * SR), int(max_len * SR), int(idle * SR)

    def flush(self, buf: np.ndarray):
        """At the end of the stream: whatever speech is left, or drop the rest."""
        spans = self.vad(buf) if len(buf) else []
        return ("speech", spans[0][0], spans[-1][1]) if spans else ("drop", 0, len(buf))

    def cut(self, buf: np.ndarray):
        n = len(buf)
        spans = self.vad(buf)
        if not spans:
            # nothing said: keep the last half second in case speech is just starting
            return ("drop", 0, n - BLOCK) if n >= self.idle else None
        first, last_end = spans[0][0], spans[-1][1]
        if n - last_end >= self.pause:          # the speaker paused: the utterance is complete
            return ("speech", first, last_end)
        if n >= self.max_len:                   # long unbroken speech: cut at the last inner pause
            return ("speech", first, spans[-2][1] if len(spans) > 1 else n)
        return None


def silero_vad(buf: np.ndarray) -> list[tuple[int, int]]:
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    opts = VadOptions(min_silence_duration_ms=300, speech_pad_ms=200)
    return [(s["start"], s["end"]) for s in get_speech_timestamps(buf, vad_options=opts)]


def hms(s: float) -> str:
    h, rem = divmod(int(s), 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"


def reader(proc: subprocess.Popen, q: queue.Queue) -> None:
    """Drain ffmpeg's output on its own thread, so a slow transcription never stalls the stream."""
    while chunk := proc.stdout.read(BLOCK * 2):
        q.put(np.frombuffer(chunk, np.int16).astype(np.float32) / 32768)
    q.put(None)


def parse(argv):
    ap = argparse.ArgumentParser(prog="trawsgrifio live", description="Live captions from a stream, mic or file.")
    ap.add_argument("source", help="URL, file, pulse:DEVICE or alsa:DEVICE")
    ap.add_argument("--lang", choices=["cy", "es"], default="cy")
    ap.add_argument("--model", help="override the preset's model")
    ap.add_argument("--out", help="also append captions to this file")
    ap.add_argument("--pause", type=float, default=0.6, help="seconds of silence that end an utterance")
    ap.add_argument("--max-len", type=float, default=15.0, help="longest utterance before a forced cut (s)")
    ap.add_argument("--no-realtime", action="store_true", help="read a file as fast as possible (testing)")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--gpu", type=int)
    ap.add_argument("--threads", type=int, default=0)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse(argv)
    name = a.model or PRESETS[a.lang].model
    device = engine.resolve_device(a.device)
    is_file = Path(a.source).exists()
    out = open(a.out, "a", encoding="utf-8") if a.out else None
    cutter = Cutter(silero_vad, a.pause, a.max_len)

    def emit(start: float, end: float, text: str, t_start: float) -> None:
        line = f"[{hms(start)}] {text}"
        print(line, flush=True)
        if out:
            out.write(line + "\n")
            out.flush()
        if not a.no_realtime:  # how far the caption trails the speaker
            print(f"  lag {time.time() - t_start - end:.1f}s", file=sys.stderr, flush=True)

    slot = claim_gpu(engine.cuda_count(), a.gpu) if device == "cuda" else no_gpu()
    with slot as index:
        print(f"loading {name} on {device}", file=sys.stderr, flush=True)
        model = engine.load(name, device, a.threads, index)
        proc = subprocess.Popen(ffmpeg_cmd(a.source, is_file and not a.no_realtime), stdout=subprocess.PIPE)
        q: queue.Queue = queue.Queue()
        threading.Thread(target=reader, args=(proc, q), daemon=True).start()
        print(f"listening to {a.source} (Ctrl-C to stop)", file=sys.stderr, flush=True)

        buf, offset, ended = np.zeros(0, np.float32), 0, False
        # When the stream's audio started, in wall-clock time, for the lag figure. ffmpeg holds the first
        # seconds of a network stream while probing and then releases them at once, so the start is the
        # smallest (arrival time - audio received so far) seen, not the first arrival.
        t_start, received = float("inf"), 0
        try:
            while not ended:
                blocks = [q.get()]
                while not q.empty():           # catch up on everything that arrived meanwhile
                    blocks.append(q.get())
                if blocks[-1] is None:      # ffmpeg finished (end of file or stream closed)
                    ended = True
                    blocks.pop()
                if blocks:
                    buf = np.concatenate([buf, *blocks])
                    received += sum(len(b) for b in blocks)
                    t_start = min(t_start, time.time() - received / SR)
                while len(buf) and (c := cutter.cut(buf) or (cutter.flush(buf) if ended else None)):
                    kind, s, e = c
                    if kind == "speech":
                        segs, _ = model.transcribe(buf[s:e], language=a.lang, **LIVE_DECODE)
                        text = " ".join(g.text.strip() for g in segs if not filters.is_junk(g.text))
                        if text:
                            emit((offset + s) / SR, (offset + e) / SR, text, t_start)
                    buf, offset = buf[e:], offset + e
        except KeyboardInterrupt:
            pass
        finally:
            proc.terminate()
            if out:
                out.close()
    return 0
