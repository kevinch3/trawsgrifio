from pathlib import Path
from types import SimpleNamespace as NS

from trawsgrifio import audio, engine, writers
import threading

from trawsgrifio.gpulock import claim_gpu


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


def test_jobs_spread_over_gpus_and_wait_when_all_busy(monkeypatch, tmp_path):
    monkeypatch.setenv("TRAWSGRIFIO_LOCK_DIR", str(tmp_path))
    with claim_gpu(2) as a:
        with claim_gpu(2) as b:
            assert (a, b) == (0, 1)
            got = []
            th = threading.Thread(target=lambda: got.append(claim_gpu(2, poll=0.05).__enter__()))
            th.start()
            th.join(0.3)
            assert got == []          # both busy: the third job waits
        th.join(2)
        assert got == [1]             # ...and takes GPU 1 as soon as it frees up


def test_pinned_gpu(monkeypatch, tmp_path):
    monkeypatch.setenv("TRAWSGRIFIO_LOCK_DIR", str(tmp_path))
    with claim_gpu(2, only=1) as i:
        assert i == 1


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


def test_model_without_tokenizer_gets_cached_one(monkeypatch, tmp_path):
    import faster_whisper.utils, huggingface_hub
    snap = tmp_path / "snap"; snap.mkdir()
    for f in ("model.bin", "config.json"):
        (snap / f).write_text(f)
    tok = tmp_path / "tok" / "tokenizer.json"; tok.parent.mkdir(); tok.write_text("{}")
    calls = []
    monkeypatch.setattr(faster_whisper.utils, "download_model", lambda m, local_files_only: calls.append(local_files_only) or str(snap))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, local_files_only: str(tok))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    d = engine.model_dir("org/model-ct2", local_only=True)
    assert sorted(p.name for p in Path(d).iterdir()) == ["config.json", "model.bin", "tokenizer.json"]
    assert calls == [True]
    engine.model_dir("org/model-ct2", local_only=True)   # idempotent: links are replaced, not duplicated


def test_names_prompt(tmp_path):
    assert engine.names_prompt(None) is None
    assert engine.names_prompt("Owen Tudur Jones, Gaiman ,") == "Owen Tudur Jones, Gaiman."
    f = tmp_path / "names.txt"
    f.write_text("Owen Tudur Jones\nAmado Nervo\n\n")
    assert engine.names_prompt(f"@{f}") == "Owen Tudur Jones, Amado Nervo."


def test_glossary_selects_by_context(tmp_path):
    from trawsgrifio import glossary
    g = tmp_path / "g.tsv"
    g.write_text("term\tkind\tweight\tyears\tcollections\n"
                 "Eisteddfod\tterm\t1000\t\t\n"
                 "Gaiman\tplace\t999\t\t\n"
                 "Billy Hughes\tperson\t16\t2018\tchubut\n"
                 "Owen Tudur Jones\tperson\t1\t2019\tchubut\n"
                 "Ana Pérez\tperson\t3\t1990\ttrevelin\n")
    p = glossary.prompt(str(g), "2019 Ceremonia Corona del Poeta - Owen Tudur Jones", "Meirion Griffiths")
    assert p.startswith("Meirion Griffiths, Eisteddfod, Gaiman, Owen Tudur Jones")   # --names first, then base, then named
    assert "Ana Pérez" not in p                     # no match to the context and rare
    assert glossary.prompt(None, "x", None) is None
    tiny = glossary.select(glossary.load(g), "", budget=8)
    assert sum(glossary.tokens(t) + 1 for t in tiny) <= 8


def _run_auto(monkeypatch, tmp_path, *flags):
    """File mode with --lang auto on a fake Spanish file; returns (models loaded, (model, lang) transcribed)."""
    from trawsgrifio import cli
    loaded, done = [], []
    monkeypatch.setattr(engine, "resolve_device", lambda d: "cpu")
    monkeypatch.setattr(engine, "load", lambda name, *a, **k: loaded.append(name) or name)
    monkeypatch.setattr(engine, "detect", lambda model, p: ("es", 0.9))
    monkeypatch.setattr(engine, "transcribe", lambda model, name, p, lang, *a, **k:
                        done.append((model, lang)) or NS(id=p.stem, duration=10.0))
    monkeypatch.setattr(writers, "write", lambda *a, **k: None)
    f = tmp_path / "talk.wav"
    f.write_bytes(b"")
    assert cli.main([str(f), "--lang", "auto", "--out", str(tmp_path / "out"), *flags]) == 0
    return loaded, done


def test_file_mode_one_model_detects_and_transcribes_with_the_welsh_model(monkeypatch, tmp_path):
    from trawsgrifio.presets import DETECT_MODEL, PRESETS
    loaded, done = _run_auto(monkeypatch, tmp_path, "--one-model")
    assert loaded == [PRESETS["cy"].model]                     # turbo never loaded
    assert done == [(PRESETS["cy"].model, "es")]               # Spanish, transcribed by the Welsh model
    loaded, done = _run_auto(monkeypatch, tmp_path)
    assert loaded == [DETECT_MODEL] and done == [(PRESETS["es"].model, "es")]  # default file mode: turbo
