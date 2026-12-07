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
from dataclasses import dataclass, field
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

    def __init__(self, vad, pause: float = 0.6, max_len: float = 15.0, idle: float = 5.0,
                 min_len: float = 0.0, long_pause: float = 1.5, soft_len: float = 0.0):
        self.vad, self.pause, self.max_len, self.idle = vad, int(pause * SR), int(max_len * SR), int(idle * SR)
        # A phrase shorter than min_len waits for more speech unless the silence after it is a long_pause:
        # one-word fragments ("Vida.") give Whisper too little context to hear right.
        self.min_len, self.long_pause = int(min_len * SR), int(long_pause * SR)
        # Speakers reading a text rarely pause for `pause` seconds. Once a phrase is soft_len long, it is
        # cut at the last short gap the VAD found inside it, instead of waiting for max_len (0 = off).
        self.soft_len = int(soft_len * SR)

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
        silence = n - last_end
        if silence >= self.pause and (last_end - first >= self.min_len or silence >= self.long_pause):
            return ("speech", first, last_end)  # the speaker paused: the utterance is complete
        if self.soft_len and len(spans) > 1 and spans[-2][1] - first >= self.soft_len:
            return ("speech", first, spans[-2][1])
        if n >= self.max_len:                   # long unbroken speech: cut at the last inner pause
            return ("speech", first, spans[-2][1] if len(spans) > 1 else n)
        return None


class LanguageChooser:
    """Welsh or Spanish for each phrase, from Whisper turbo's language detection, with hysteresis.

    Welsh is often detected as English, so the decision uses only the probability of Spanish. To avoid
    flipping on unsure phrases, Welsh switches to Spanish only when p(es) >= to_es, and Spanish back to
    Welsh only when p(es) < to_cy; anything in between keeps the current language. Phrases shorter than
    `short` seconds are too short to judge and keep it too. Thresholds come from Patagonian recordings
    (2026-12-07): mid values (0.25-0.45) inside Spanish speech, 0.95+ for real Spanish inside Welsh events.
    """

    def __init__(self, detector, short: float = 1.5, to_es: float = 0.6, to_cy: float = 0.2, first: str = "cy"):
        self.detector, self.short, self.to_es, self.to_cy, self.last = detector, int(short * SR), to_es, to_cy, first

    def choose(self, audio: np.ndarray) -> str:
        if len(audio) >= self.short:
            _, _, probs = self.detector.detect_language(audio=audio)
            p_es = dict(probs).get("es", 0.0)
            if self.last == "cy" and p_es >= self.to_es:
                self.last = "es"
            elif self.last == "es" and p_es < self.to_cy:
                self.last = "cy"
        return self.last


def make_vad(min_silence_ms: int = 300, pad_ms: int = 200):
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    opts = VadOptions(min_silence_duration_ms=min_silence_ms, speech_pad_ms=pad_ms)
    return lambda buf: [(s["start"], s["end"]) for s in get_speech_timestamps(buf, vad_options=opts)]


silero_vad = make_vad()


@dataclass
class LiveConfig:
    """Every live setting worth tuning, in one place (tools/eval_live.py sweeps these)."""
    pause: float = 0.6          # silence that ends a phrase (s)
    max_len: float = 15.0       # longest phrase before a forced cut (s)
    min_len: float = 0.0        # shorter phrases wait for more speech...
    long_pause: float = 1.5     # ...unless the silence after them is this long (s)
    soft_len: float = 0.0       # once a phrase is this long, cut at the last short gap inside it (0 = off)
    vad_silence_ms: int = 300   # VAD: gap that splits speech spans
    vad_pad_ms: int = 200       # VAD: padding around speech
    beam_size: int = 5
    temperature: tuple = (0.0,)  # (0.0,) = no retries; (0.0, 0.4) = one retry on failure
    context: bool = False       # pass the previous caption (same language) as Whisper's prompt
    to_es: float = 0.6          # language hysteresis, see LanguageChooser
    to_cy: float = 0.2
    short: float = 1.5


@dataclass
class Caption:
    start: float        # stream time (s)
    end: float
    text: str
    lang: str
    waited: float       # from the end of the phrase to the moment it was cut (s of audio)
    work: float = 0.0   # detection + transcription time (s)

    @property
    def lag(self) -> float:
        return self.waited + self.work


class Pipeline:
    """The live loop without I/O: feed() 16 kHz float32 blocks, get finished captions back."""

    def __init__(self, models: dict, lang: str, cfg: LiveConfig, prompt: str | None = None):
        self.models, self.lang, self.cfg, self.prompt = models, lang, cfg, prompt
        self.cutter = Cutter(make_vad(cfg.vad_silence_ms, cfg.vad_pad_ms), cfg.pause, cfg.max_len,
                             min_len=cfg.min_len, long_pause=cfg.long_pause, soft_len=cfg.soft_len)
        self.chooser = (LanguageChooser(models["es"], cfg.short, cfg.to_es, cfg.to_cy) if lang == "auto" else None)
        self.buf, self.offset, self.prev = np.zeros(0, np.float32), 0, {}
        self.decode = {**engine.DECODE, "beam_size": cfg.beam_size, "temperature": list(cfg.temperature)}

    def feed(self, block: np.ndarray | None) -> list[Caption]:
        """block=None marks the end of the stream: whatever speech is left is transcribed."""
        ended = block is None
        if not ended:
            self.buf = np.concatenate([self.buf, block])
        out = []
        while len(self.buf) and (c := self.cutter.cut(self.buf) or (self.cutter.flush(self.buf) if ended else None)):
            kind, s, e = c
            if kind == "speech":
                cap = self._transcribe(s, e)
                if cap:
                    out.append(cap)
            self.buf, self.offset = self.buf[e:], self.offset + e
        return out

    def _transcribe(self, s: int, e: int) -> Caption | None:
        t0, audio = time.time(), self.buf[s:e]
        lang = self.chooser.choose(audio) if self.chooser else self.lang
        prompt = " ".join(x for x in (self.prompt, self.prev.get(lang) if self.cfg.context else None) if x) or None
        segs, _ = self.models[lang].transcribe(audio, language=lang, initial_prompt=prompt, **self.decode)
        text = " ".join(g.text.strip() for g in segs if not filters.is_junk(g.text)
                        and not filters.looks_hallucinated(g.compression_ratio, g.avg_logprob, g.no_speech_prob))
        if not text or filters.echoes_prompt(text, self.prompt):
            return None
        self.prev[lang] = text[-200:]
        return Caption((self.offset + s) / SR, (self.offset + e) / SR, text, lang,
                       waited=(len(self.buf) - e) / SR, work=time.time() - t0)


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
    ap.add_argument("--lang", choices=["auto", "cy", "es"], default="auto",
                    help="auto (default): detect each phrase, Welsh to Bangor's model, Spanish to Whisper turbo")
    ap.add_argument("--model", help="override the preset's model")
    ap.add_argument("--out", help="also append captions to this file")
    ap.add_argument("--names", help='names Whisper should spell right: "Owen Tudur Jones, Gaiman" or @names.txt')
    ap.add_argument("--glossary", help="TSV of names and terms; the ones that fit --context go into the prompt")
    ap.add_argument("--context", default="", help='the event, e.g. "Eisteddfod del Chubut 2026, Seremoni\'r Gadair"')
    ap.add_argument("--pause", type=float, default=0.6, help="seconds of silence that end an utterance")
    ap.add_argument("--max-len", type=float, default=15.0, help="longest utterance before a forced cut (s)")
    ap.add_argument("--no-realtime", action="store_true", help="read a file as fast as possible (testing)")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--gpu", type=int)
    ap.add_argument("--threads", type=int, default=0)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse(argv)
    langs = ["cy", "es"] if a.lang == "auto" else [a.lang]
    names = {lang: (a.model if a.model and a.lang != "auto" else PRESETS[lang].model) for lang in langs}
    device = engine.resolve_device(a.device)
    is_file = Path(a.source).exists()
    out = open(a.out, "a", encoding="utf-8") if a.out else None
    cfg = LiveConfig(pause=a.pause, max_len=a.max_len)

    def emit(c: Caption, t_start: float) -> None:
        line = f"[{hms(c.start)}] {c.text}"
        print(line, flush=True)
        if out:
            out.write(line + "\n")
            out.flush()
        if not a.no_realtime:  # how far the caption trails the speaker
            print(f"  {c.lang} lag {time.time() - t_start - c.end:.1f}s", file=sys.stderr, flush=True)

    slot = claim_gpu(engine.cuda_count(), a.gpu) if device == "cuda" else no_gpu()
    with slot as index:
        models = {}
        for lang in langs:
            print(f"loading {names[lang]} ({lang}) on {device}", file=sys.stderr, flush=True)
            models[lang] = engine.load(names[lang], device, a.threads, index)
        from . import glossary
        prompt = glossary.prompt(a.glossary, a.context, engine.names_prompt(a.names))
        if prompt:
            print(f"prompt: {prompt}", file=sys.stderr, flush=True)
        pipe = Pipeline(models, a.lang, cfg, prompt)
        proc = subprocess.Popen(ffmpeg_cmd(a.source, is_file and not a.no_realtime), stdout=subprocess.PIPE)
        q: queue.Queue = queue.Queue()
        threading.Thread(target=reader, args=(proc, q), daemon=True).start()
        print(f"listening to {a.source} (Ctrl-C to stop)", file=sys.stderr, flush=True)

        # When the stream's audio started, in wall-clock time, for the lag figure. ffmpeg holds the first
        # seconds of a network stream while probing and then releases them at once, so the start is the
        # smallest (arrival time - audio received so far) seen, not the first arrival.
        t_start, received, ended = float("inf"), 0, False
        try:
            while not ended:
                blocks = [q.get()]
                while not q.empty():           # catch up on everything that arrived meanwhile
                    blocks.append(q.get())
                if blocks[-1] is None:         # ffmpeg finished (end of file or stream closed)
                    ended = True
                    blocks.pop()
                if blocks:
                    received += sum(len(b) for b in blocks)
                    t_start = min(t_start, time.time() - received / SR)
                    for c in pipe.feed(np.concatenate(blocks)):
                        emit(c, t_start)
                if ended:
                    for c in pipe.feed(None):
                        emit(c, t_start)
        except KeyboardInterrupt:
            pass
        finally:
            proc.terminate()
            if out:
                out.close()
    return 0
