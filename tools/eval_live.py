"""Measure live mode against references, for tuning LiveConfig.

  python tools/eval_live.py --manifest clips.json --configs configs.json --out results/ [--gpu 0]

clips.json: [{"id", "audio", "start", "dur", "kind": "es"|"cy"|"mixed", "ref"?: "path/to/ref.json"}]
  ref.json: {"seg": [[t, text], ...], "idiomas"?: ["es"|"cy", ...]} with t in seconds of the whole file.
  Without a ref, the clip's reference is file mode's own transcription (the best the same model does
  offline), so the score is what live mode loses, not absolute accuracy.
configs.json: [{"name": "baseline"}, {"name": "pause08", "pause": 0.8}, ...]  (LiveConfig overrides)

The excerpt is replayed through the real live Pipeline in half-second blocks, faster than real time. Lag is
simulated on a virtual clock: block k becomes available at its audio time, processing starts when both the
audio and the GPU are free, so a slow transcription delays later captions as it would live.

Reports per config: WER of live and of file mode against the reference, lag (median, p90), loops left,
inserted-word rate (invented text), and how many words went to the right language model.
"""
import argparse
import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
import unicodedata
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trawsgrifio import engine, filters, glossary  # noqa: E402
from trawsgrifio.live import BLOCK, SR, LiveConfig, Pipeline  # noqa: E402
from trawsgrifio.presets import PRESETS  # noqa: E402


def norm(text: str) -> list[str]:
    text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text.lower())
    return text.split()


def align(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """(substitutions, deletions, insertions) of the word-level edit distance."""
    n, m = len(ref), len(hyp)
    prev = [(j, 0, 0, j) for j in range(m + 1)]  # (cost, sub, del, ins)
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)]
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                cur.append(prev[j - 1])
                continue
            s, d, ins = prev[j - 1], prev[j], cur[j - 1]
            best = min((s[0] + 1, "s", s), (d[0] + 1, "d", d), (ins[0] + 1, "i", ins), key=lambda x: x[0])
            c, kind, b = best
            cur.append((c, b[1] + (kind == "s"), b[2] + (kind == "d"), b[3] + (kind == "i")))
        prev = cur
    return prev[m][1], prev[m][2], prev[m][3]


def wer(ref_text: str, hyp_text: str) -> dict:
    r, h = norm(ref_text), norm(hyp_text)
    s, d, i = align(r, h)
    return {"wer": (s + d + i) / max(len(r), 1), "ins": i / max(len(h), 1), "ref_words": len(r)}


def excerpt(audio: str, start: float, dur: float) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".wav") as t:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-t", str(dur), "-i", audio,
                        "-ac", "1", "-ar", str(SR), t.name], check=True)
        from faster_whisper import decode_audio
        return decode_audio(t.name)


def offline(models, lang: str, audio: np.ndarray) -> str:
    """File mode: whole excerpt, beam 5, temperature retries (faster-whisper's defaults)."""
    segs, _ = models[lang].transcribe(audio, language=lang, **engine.DECODE)
    return " ".join(s.text.strip() for s in segs if not filters.is_junk(s.text))


def ref_window(ref: dict, start: float, dur: float) -> tuple[str, list[tuple[float, str]]]:
    seg = [(float(t) - start, str(x)) for t, x, *_ in ref["seg"]]
    langs = ref.get("idiomas") or [None] * len(seg)
    inside = [(t, x, lg) for (t, x), lg in zip(seg, langs) if 0 <= t < dur]
    return " ".join(x for _, x, _ in inside), [(t, lg) for t, _, lg in inside]


def lang_at(spans: list[tuple[float, str]], t: float) -> str | None:
    found = None
    for s, lg in spans:
        if s <= t:
            found = lg
    return found


def run_live(models, cfg: LiveConfig, kind: str, audio: np.ndarray, prompt: str | None):
    """Replay through Pipeline; returns captions with simulated lag."""
    pipe = Pipeline(models, "auto", cfg, prompt)
    run_live.redo = getattr(run_live, "redo", 0)
    clock, caps = 0.0, []
    blocks = [audio[i:i + BLOCK] for i in range(0, len(audio), BLOCK)] + [None]
    fed = 0
    for b in blocks:
        fed += 0 if b is None else len(b)
        available = fed / SR
        t0 = time.time()
        out = pipe.feed(b)
        clock = max(clock, available) + (time.time() - t0)
        for c in out:
            caps.append((c, clock - c.end))
    run_live.redo += pipe.redo
    return caps


def loops(text: str) -> int:
    w = norm(text)
    return sum(1 for i in range(len(w) - 3) if w[i] == w[i + 1] == w[i + 2] == w[i + 3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--configs", required=True)
    ap.add_argument("--out", default="eval-out")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--gpu2", type=int, help="GPU for the Spanish model in configs with \"parallel\": true")
    ap.add_argument("--names", help="as trawsgrifio --names")
    ap.add_argument("--glossary", help="as trawsgrifio --glossary; each clip's \"context\" field selects terms")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clips = json.loads(Path(a.manifest).read_text())
    configs = json.loads(Path(a.configs).read_text())
    prompt = engine.names_prompt(a.names)
    terms = glossary.load(a.glossary) if a.glossary else []

    models = {lg: engine.load(PRESETS[lg].model, "cuda", 0, a.gpu) for lg in ("cy", "es")}
    parallel_models = ({"cy": models["cy"], "es": engine.load(PRESETS["es"].model, "cuda", 0, a.gpu2)}
                       if a.gpu2 is not None else None)
    audio, refs, base = {}, {}, {}
    cache = out / "offline.json"
    cached = json.loads(cache.read_text()) if cache.exists() else {}
    for c in clips:
        audio[c["id"]] = excerpt(c["audio"], c["start"], c["dur"])
        if c["kind"] in ("es", "cy"):
            if c["id"] not in cached:
                cached[c["id"]] = offline(models, c["kind"], audio[c["id"]])
                cache.write_text(json.dumps(cached, ensure_ascii=False, indent=1))
            base[c["id"]] = cached[c["id"]]
        if c.get("ref"):
            refs[c["id"]] = ref_window(json.loads(Path(c["ref"]).read_text()), c["start"], c["dur"])
        print(f"prepared {c['id']} ({c['kind']})", file=sys.stderr, flush=True)

    summary = []
    for spec in configs:
        spec = dict(spec)
        name = spec.pop("name")
        if "temperature" in spec:
            spec["temperature"] = tuple(spec["temperature"])
        cfg = replace(LiveConfig(), **spec)
        rows, lags, by_kind = [], [], {}
        for c in clips:
            clip_prompt = glossary.prompt(a.glossary, c.get("context", ""), prompt) if a.glossary else prompt
            if cfg.parallel and not parallel_models:
                sys.exit("parallel configs need --gpu2")
            caps = run_live(parallel_models if cfg.parallel else models, cfg, c["kind"], audio[c["id"]], clip_prompt)
            hyp = " ".join(x.text for x, _ in caps)
            lags += [lag for _, lag in caps]
            ref_text, spans = refs.get(c["id"], (None, []))
            r = {"id": c["id"], "kind": c["kind"], "captions": len(caps), "loops": loops(hyp)}
            if a.glossary and ref_text:
                # names: glossary terms said in the reference, and how many the captions spell right
                said = [t.term for t in terms if t.kind != "term" and t.term.lower() in ref_text.lower()]
                r["names"] = [len(said), sum(t.lower() in hyp.lower() for t in said)]
            r["text"] = [[round(x.start, 1), round(x.end, 1), x.lang, round(lag, 1), x.text] for x, lag in caps]
            if c["kind"] in ("es", "cy"):
                truth = ref_text if ref_text is not None else base[c["id"]]
                r["live"] = wer(truth, hyp)
                r["offline"] = wer(truth, base[c["id"]]) if ref_text is not None else None
                words = [(x.lang, len(norm(x.text))) for x, _ in caps]
                r["routed"] = sum(n for lg, n in words if lg == c["kind"]) / max(sum(n for _, n in words), 1)
            elif ref_text is not None:
                r["live"] = wer(ref_text, hyp)
                ok = tot = 0
                for x, _ in caps:
                    want = lang_at(spans, (x.start + x.end) / 2)
                    if want:
                        n = len(norm(x.text))
                        tot += n
                        ok += n * (x.lang == want)
                if tot:  # only clips whose reference has language labels
                    r["routed"] = ok / tot
            rows.append(r)
            by_kind.setdefault(c["kind"], []).append(r)
        (out / f"{name}.json").write_text(json.dumps({"config": spec, "clips": rows}, indent=1))

        def avg(kind, key, sub="wer"):
            v = [r[key][sub] if isinstance(r.get(key), dict) else r.get(key) for r in by_kind.get(kind, [])]
            v = [x for x in v if x is not None]
            return statistics.mean(v) if v else float("nan")

        lags.sort()
        s = {"config": name,
             "es_live": avg("es", "live"), "es_file": avg("es", "offline"),
             "cy_vs_file": avg("cy", "live"), "mixed": avg("mixed", "live"),
             "routed": statistics.mean([r["routed"] for r in rows if "routed" in r and r["kind"] != "mixed"]),
             "routed_mixed": statistics.mean([r["routed"] for r in rows if "routed" in r and r["kind"] == "mixed"] or [float("nan")]),
             "ins": statistics.mean([r["live"]["ins"] for r in rows if "live" in r]),
             "ins_es": statistics.mean([r["live"]["ins"] for r in rows if r["kind"] == "es" and "live" in r] or [float("nan")]),
             "lag_med": lags[len(lags) // 2] if lags else float("nan"),
             "lag_p90": lags[int(len(lags) * 0.9)] if lags else float("nan"),
             "slow": sum(x > 6 for x in lags) / max(len(lags), 1),   # share of captions later than 6 s
             "lag_max": lags[-1] if lags else float("nan"),
             "loops": sum(r["loops"] for r in rows),
             "names": (lambda n: f"{n[1]}/{n[0]}")([sum(x) for x in zip(*[r["names"] for r in rows if "names" in r])] or [0, 0])}
        s["redo"], run_live.redo = getattr(run_live, "redo", 0), 0
        summary.append(s)
        print("  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in s.items()), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
