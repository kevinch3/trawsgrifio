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


def echoes_prompt(text: str, prompt: str | None) -> bool:
    """Whisper sometimes prints its prompt back over near-silence ("Gaiman, Trelew, Trelew, Trelew...").
    True when most of the line's words come from the names prompt, or one word repeats 4+ times in a row."""
    words = [w.strip(".,;:!?¡¿\"'()").lower() for w in text.split()]
    words = [w for w in words if w]
    if any(words[i] == words[i + 1] == words[i + 2] == words[i + 3] for i in range(len(words) - 3)):
        return True
    if not prompt or len(words) < 3:
        return False
    vocab = {w.strip(".,;:").lower() for w in prompt.split()}
    return sum(w in vocab for w in words) / len(words) >= 0.6


# Verbatim habits of the Welsh model, unwanted in Spanish captions: fillers ("Ymm", "eh"), false starts
# ("coron- coronación") and doubled words ("va va"). Not used on Welsh, where "ym" is a word.
FILLER = re.compile(r"^(y+m+|m{2,}|e{2,}|eh+m*|ah+|hm+)[,.…]*$", re.I)


def clean_verbatim(text: str) -> str:
    out: list[str] = []
    for w in text.split():
        if FILLER.match(w) or (len(w) > 1 and w.endswith("-")):
            continue
        if out and out[-1].isalpha() and out[-1].lower() == w.strip(",.…;:!?").lower():
            continue  # "va va"; "no, no" keeps its comma and both words
        out.append(w)
    return " ".join(out)
