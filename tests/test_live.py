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
