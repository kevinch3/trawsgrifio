import numpy as np

from trawsgrifio.live import BLOCK, SR, Cutter, ffmpeg_cmd


def cutter_with(spans_s, **kw):
    """A Cutter whose VAD always reports these spans (in seconds)."""
    return Cutter(lambda buf: [(int(a * SR), int(b * SR)) for a, b in spans_s], **kw)


def buf(seconds):
    return np.zeros(int(seconds * SR), np.float32)


def test_waits_while_speaking():
    assert cutter_with([(0.5, 3.0)]).cut(buf(3.2)) is None


def test_cuts_after_a_pause():
    assert cutter_with([(0.5, 3.0)]).cut(buf(3.7)) == ("speech", 8000, 48000)


def test_long_speech_cut_at_last_inner_pause():
    c = cutter_with([(0, 6), (6.4, 15.5)], max_len=15)
    assert c.cut(buf(15.5)) == ("speech", 0, 6 * SR)


def test_long_speech_without_pause_is_cut_at_max_len():
    assert cutter_with([(0, 16)], max_len=15).cut(buf(16)) == ("speech", 0, 16 * SR)


def test_silence_is_dropped_keeping_a_tail():
    c = cutter_with([], idle=5)
    assert c.cut(buf(4)) is None
    assert c.cut(buf(5)) == ("drop", 0, 5 * SR - BLOCK)


def test_flush_at_end_of_stream():
    assert cutter_with([(1, 2)]).flush(buf(2.1)) == ("speech", SR, 2 * SR)
    assert cutter_with([]).flush(buf(2)) == ("drop", 0, 2 * SR)


def test_ffmpeg_sources():
    assert ffmpeg_cmd("pulse:default", False)[4:8] == ["-f", "pulse", "-i", "default"]
    assert "-re" in ffmpeg_cmd("talk.m4a", True)
    assert "-re" not in ffmpeg_cmd("udp://0.0.0.0:5000", False)


def test_language_chooser_hysteresis():
    from trawsgrifio.live import LanguageChooser

    class Detector:
        def __init__(self, p_es):
            self.p_es = list(p_es)

        def detect_language(self, audio):
            p = self.p_es.pop(0)
            return "es", p, [("es", p), ("cy", 1 - p)]

    c = LanguageChooser(Detector([0.4, 0.9, 0.3, 0.1, 0.5]))
    assert c.choose(buf(3)) == "cy"     # unsure: stays Welsh
    assert c.choose(buf(3)) == "es"     # sure it's Spanish
    assert c.choose(buf(1)) == "es"     # too short to judge: no detection, keeps Spanish
    assert c.choose(buf(3)) == "es"     # a dip to 0.3 inside Spanish doesn't flip it
    assert c.choose(buf(3)) == "cy"     # clearly not Spanish
    assert c.choose(buf(3)) == "cy"     # 0.5 isn't enough to switch back


def test_soft_len_cuts_long_speech_at_last_gap():
    c = cutter_with([(0, 6.5), (6.8, 8)], soft_len=5)
    assert c.cut(buf(8)) == ("speech", 0, int(6.5 * SR))
    assert cutter_with([(0, 3), (3.3, 8)], soft_len=5).cut(buf(8)) is None   # first part too short yet
