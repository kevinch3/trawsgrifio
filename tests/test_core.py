from types import SimpleNamespace as NS

from trawsgrifio import audio, engine, writers
from trawsgrifio.gpulock import gpu_lock


def seg(start, end, text):
    return NS(start=start, end=end, text=text, avg_logprob=-0.2, no_speech_prob=0.01, compression_ratio=1.4)


class FakeModel:
    """Returns the same two segments for every chunk."""
    def __init__(self):
        self.calls = []

    def transcribe(self, path, language=None, **kw):
        self.calls.append(language)
        return [seg(1.0, 2.5, " Bore da i chi gyd "), seg(3.0, 4.0, " thank you ")], NS(language="cy", language_probability=0.9)


def test_chunk_starts():
    assert audio.chunk_starts(0) == [0]
    assert audio.chunk_starts(3599) == [0]
    assert audio.chunk_starts(7201) == [0, 3600, 7200]


def test_transcribe_shifts_timestamps_and_drops_junk(monkeypatch, tmp_path):
    monkeypatch.setattr(audio, "duration", lambda p: 7000.0)
    monkeypatch.setattr(audio, "cut", lambda *a, **k: None)
    m = FakeModel()
    r = engine.transcribe(m, "fake", tmp_path / "meirion.m4a", "cy")
    assert m.calls == ["cy", "cy"]
    assert [(g["s"], g["e"], g["text"]) for g in r.segments] == [
        (1.0, 2.5, "Bore da i chi gyd"), (3601.0, 3602.5, "Bore da i chi gyd")]
    assert r.id == "meirion" and r.duration == 7000.0


def test_too_few_words_gives_no_segments(monkeypatch, tmp_path):
    monkeypatch.setattr(audio, "duration", lambda p: 10.0)
    monkeypatch.setattr(audio, "cut", lambda *a, **k: None)
    m = FakeModel()
    m.transcribe = lambda *a, **k: ([seg(0, 1, "Diolch")], None)
    assert engine.transcribe(m, "fake", tmp_path / "x.m4a", "cy").segments == []


def test_writers(tmp_path):
    r = engine.Result("x", "m", "cy", None, None, 5.0, [{"s": 3661.5, "e": 3662.25, "text": "Helo", "lp": 0, "ns": 0, "cr": 1}])
    assert writers.ts(3661.5) == "01:01:01.500"
    assert "01:01:01,500 --> 01:01:02,250" in writers.to_srt(r)
    writers.write(r, tmp_path, ["json", "vtt", "txt"])
    assert (tmp_path / "x.txt").read_text() == "Helo\n"
    assert '"segments"' in (tmp_path / "x.json").read_text()


def test_empty_result_writes_only_json(tmp_path):
    r = engine.Result("y", "m", "cy", None, None, 5.0, [])
    writers.write(r, tmp_path, ["json", "vtt"])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["y.json"]


def test_gpu_lock(monkeypatch, tmp_path):
    monkeypatch.setenv("TRAWSGRIFIO_LOCK", str(tmp_path / "l"))
    with gpu_lock():
        assert (tmp_path / "l").exists()
    with gpu_lock(False):
        pass


def test_faster_whisper_can_read_audio(tmp_path):
    """Catches library combinations that break audio decoding (PyAV 19 vs faster-whisper 1.2.1)."""
    import shutil, subprocess
    import pytest
    from faster_whisper import decode_audio
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    f = tmp_path / "tone.m4a"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=1", "-ac", "1", str(f)], check=True)
    assert len(decode_audio(str(f))) > 15000
