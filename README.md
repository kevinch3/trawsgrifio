# trawsgrifio

Welsh and Spanish speech-to-text for long recordings (eisteddfodau, talks, interviews, oral history),
built on [faster-whisper](https://github.com/SYSTRAN/faster-whisper).
For Welsh it uses the Techiaith unit's (Bangor University) fine-tuned model
[`techiaith/whisper-large-ft-cy-en-ct2`](https://huggingface.co/techiaith/whisper-large-ft-cy-en-ct2);
for Spanish, Whisper `large-v3-turbo`.

Output is **generated, not checked**. Clear speech usually comes out close to word for word; over music,
applause and hall noise, Whisper invents text.

## Quick start: NVIDIA GPU with Docker

Needs Docker, the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/)
and a driver that supports CUDA 12.9 or newer (driver 575+). Works on older cards such as Pascal (GTX 10xx, Quadro P-series).

```sh
curl -fsSLO https://raw.githubusercontent.com/kevinch3/trawsgrifio/main/bin/trawsgrifio-docker
chmod +x trawsgrifio-docker
./trawsgrifio-docker recording.mp4 --lang cy --format vtt,txt     # writes out/recording.{json,vtt,txt}
```

or directly:

```sh
docker run --rm --gpus all -v ~/.cache/trawsgrifio:/models -v "$PWD":/work \
  ghcr.io/kevinch3/trawsgrifio recording.mp4 --lang cy
```

Files must be in the current folder (mounted at `/work`).

## Without Docker (CPU or GPU)

```sh
uv tool install git+https://github.com/kevinch3/trawsgrifio     # or: pipx install git+https://...
trawsgrifio recording.m4a --lang cy
```

Needs `ffmpeg`. Without a GPU it runs on the CPU (int8).

## Models and offline use

Each model downloads once (about 1.5 GB for Welsh) into the cache: `~/.cache/trawsgrifio` with the Docker
wrapper, Hugging Face's usual cache otherwise. After that, trawsgrifio loads from the cache **without
contacting the internet** (checked: zero requests), so it works on a machine with no connection. It only
goes online the first time a model is used.

## Options

| | |
|---|---|
| `--lang cy` (default) / `es` / `auto` | `auto` detects on the first 30 s; anything not confidently Spanish is read as Welsh (Welsh singing is often detected as English) |
| `--format json,vtt,srt,txt` | `json` is always written and marks the file done |
| `--out DIR` | default `out/`; files already done are skipped unless `--force` |
| `--ids FILE --audio-dir DIR` | batch by id: `DIR/<id>.*` |
| `--device auto/cuda/cpu`, `--gpu N`, `--model` | `--model` takes any faster-whisper / CTranslate2 model |

Long files are cut into one-hour chunks so an 8 GB card doesn't run out of memory.

**Several GPUs:** each job takes the first free GPU and holds it with a lock file in the model cache. On a
two-GPU machine two jobs run side by side; a third waits until one finishes. `--gpu N` pins a job to one card.

Speed, int8, on a Quadro P4000: about 0.2–0.3 s of work per second of audio once the model is loaded
(loading takes about 20–30 s). On a 6-core Ryzen CPU, about 0.7.

## Live captions

`trawsgrifio live SOURCE` transcribes as people speak. Each phrase is printed when the speaker pauses, about
1–2 s later on a Quadro P4000 (up to `--max-len`, 15 s, during long unbroken speech).

```sh
trawsgrifio live "srt://0.0.0.0:9000?mode=listener"   # OBS, or a phone app, sending SRT to this machine
trawsgrifio live udp://0.0.0.0:5000                   # from another computer: ffmpeg -i <input> -f mpegts udp://HOST:5000
trawsgrifio live https://example.org/stream.mp3       # an internet radio or stream
trawsgrifio live pulse:default                        # a microphone (or alsa:hw:0)
trawsgrifio live talk.m4a --out captions.txt          # a file played at real-time speed, to try it out
```

With Docker, pass the port or the sound device through the wrapper:
`TRAWSGRIFIO_DOCKER_ARGS="-p 9000:9000/udp" trawsgrifio-docker live "srt://0.0.0.0:9000?mode=listener"`.
`--lang` is `cy` or `es` (no `auto` in live mode); `--pause` sets how much silence ends a phrase.

## JSON output

```json
{"id": "recording", "model": "...", "language": "cy", "duration": 153.0,
 "segments": [{"s": 0.0, "e": 19.0, "text": "...", "lp": -0.41, "ns": 0.02, "cr": 1.6}]}
```

`lp` is the average log-probability (closer to 0 is surer; below about −0.8 is often invented text),
`ns` the no-speech probability, `cr` the compression ratio (high means repetition).

## Cymraeg

Trawsgrifio lleferydd Cymraeg a Sbaeneg mewn recordiadau hir, gyda model Whisper uned Techiaith Prifysgol
Bangor. Testun wedi'i gynhyrchu, heb ei wirio. Mae'r model yn llwytho i lawr unwaith, ac wedyn yn gweithio heb y rhyngrwyd.

## Castellano

Transcripción de habla en galés y castellano para grabaciones largas, con el modelo galés de Whisper de la
unidad Techiaith (Universidad de Bangor). Texto generado, no revisado. El modelo se descarga una sola vez y
después funciona sin internet.

## Credits and license

Code: MIT (`LICENSE`). The Welsh model is by [Techiaith, Bangor University](https://huggingface.co/techiaith)
(Apache-2.0), fine-tuned from OpenAI's Whisper. Models are downloaded at runtime and not redistributed here.
Other components and their licenses: `NOTICE.md`.
