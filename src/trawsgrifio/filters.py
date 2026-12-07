"""Judgment calls about the audio: which language a file is in, and which lines are
Whisper's stock hallucinations over music, applause and silence."""
import re

# Lines Whisper fills music and silence with (from the archive's transcribe.py).
JUNK = {"", ".", "you", "thank you.", "thank you", "music", "gracias.", "gracias", "¡gracias!",
        "subtítulos realizados por la comunidad de amara.org", "transcribed by eso, translated by —",
        "subtitulado por la comunidad de amara.org", "i", "oh", "the"}

# Lines that are only sound tags ([Music], (applause), *risas*), music notes or punctuation.
TAG_ONLY = re.compile(r"^(?:\s|[\[(*][^\])*]*[\])*]|[♪♫♬#.,!?¡¿…\-–—\"'])*$")

# A file with fewer words than this, after dropping junk, gets no output.
MIN_WORDS = 4

# --lang auto: Spanish only when Whisper is at least this sure (the archive's rule).
ES_MIN_PROB = 0.5


def is_junk(text: str) -> bool:
    """True when a segment's text is a stock hallucination, not speech."""
    t = text.strip().lower()
    return t in JUNK or bool(TAG_ONLY.match(t))


def pick_language(detected: str, prob: float) -> str:
    """Language for --lang auto, from Whisper's detection on the first 30 s.

    Returns "cy" or "es". Welsh singing is usually detected as English (or something else),
    so anything that is not confidently Spanish should probably become Welsh.
    """
    return "es" if detected == "es" and prob >= ES_MIN_PROB else "cy"


def looks_hallucinated(compression_ratio: float, avg_logprob: float, no_speech_prob: float) -> bool:
    """Whisper's own failure signs, for live mode, which has no temperature retries to recover:
    very repetitive text ("mefodd mefodd mefodd ...", compression ratio above 2.4, Whisper's threshold),
    or a segment Whisper itself thinks is probably not speech and is unsure of."""
    return compression_ratio > 2.4 or (no_speech_prob > 0.6 and avg_logprob < -1.0)
