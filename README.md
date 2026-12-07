# trawsgrifio

Welsh and Spanish speech-to-text for long recordings (eisteddfodau, talks, interviews), built on
[faster-whisper](https://github.com/SYSTRAN/faster-whisper). For Welsh it uses Bangor University's
[Techiaith](https://huggingface.co/techiaith) fine-tune `techiaith/whisper-large-ft-cy-en-ct2`;
for Spanish, Whisper `large-v3-turbo`.

Output is **generated, not checked**: clear speech is usually close to word for word, but over
music, applause and hall noise Whisper invents text.

## Quick start (NVIDIA GPU, Docker)

```sh
docker run --rm --gpus all -v whisper-models:/models -v "$PWD":/work \
  ghcr.io/kevinch3/trawsgrifio recording.mp4 --lang cy --format vtt,txt
```

Models download into the `whisper-models` volume on the first run and are reused afterwards.
Files must be inside the current folder (it is mounted at `/work`). `bin/trawsgrifio-kpc` wraps this command.

## Without Docker (CPU or GPU)

```sh
uv tool install git+https://github.com/kevinch3/trawsgrifio   # or pipx install ...
trawsgrifio recording.m4a --lang cy --device cpu
```

## Options

| | |
|---|---|
| `--lang cy` (default) / `es` / `auto` | `auto` detects on the first 30 s; anything not confidently Spanish is read as Welsh |
| `--format json,vtt,srt,txt` | `json` is always written and marks the file done |
| `--out DIR` | default `out/`; files already done are skipped unless `--force` |
| `--ids FILE --audio-dir DIR` | batch by id, `DIR/<id>.*` |
| `--device auto/cuda/cpu`, `--model` | |

Long files are cut into one-hour chunks so an 8 GB GPU doesn't run out of memory, and a lock in the
models folder lets only one GPU job run at a time; others wait.

Speed, measured with int8: about 0.3 s of work per second of audio on a Quadro P4000, and about 0.7 s on a 6-core Ryzen CPU.

## Cymraeg

Trawsgrifio lleferydd Cymraeg (a Sbaeneg) gyda model Whisper Prifysgol Bangor. Testun wedi'i gynhyrchu, heb ei wirio.

## Castellano

Transcripción de habla en galés y castellano con Whisper (modelo galés de la Universidad de Bangor). Texto generado, no revisado.

## Credits and license

Code: MIT. The Welsh model belongs to the Techiaith unit at Bangor University and is downloaded at runtime
under its own license (see its Hugging Face page); this project does not redistribute it.
