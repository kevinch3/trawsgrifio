# Third-party notices

trawsgrifio's own code is MIT-licensed (see `LICENSE`). It depends on, or downloads at runtime:

| Component | License | How it is used |
|---|---|---|
| [techiaith/whisper-large-ft-cy-en-ct2](https://huggingface.co/techiaith/whisper-large-ft-cy-en-ct2) (Techiaith, Bangor University), fine-tuned from [openai/whisper-large-v2](https://huggingface.co/openai/whisper-large-v2) | Apache-2.0 | Welsh model, downloaded on first use, **not** included in this repository or image |
| [mobiuslabsgmbh/faster-whisper-large-v3-turbo](https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo), converted from [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | MIT | Spanish model and language detection, downloaded on first use |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | MIT | Python dependency |
| [CTranslate2](https://github.com/OpenNMT/CTranslate2) | MIT | Python dependency |
| [PyAV](https://github.com/PyAV-Org/PyAV) | BSD-3-Clause (bundles LGPL FFmpeg libraries) | Python dependency |
| huggingface-hub, tokenizers | Apache-2.0 | Python dependencies |
| onnxruntime | MIT | Python dependency |
| FFmpeg (Ubuntu package, in the Docker image) | LGPL-2.1+ / GPL-2+ | Audio cutting; source available from Ubuntu |
| [nvidia/cuda](https://hub.docker.com/r/nvidia/cuda) base image (CUDA runtime, cuDNN) | NVIDIA Deep Learning Container License / CUDA EULA | Base of the Docker image |

Transcripts produced with the models are yours; check the rights of the recordings you transcribe.
