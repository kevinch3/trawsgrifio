# Plan: one fast Welsh + Spanish model

Goal: a single Whisper model with a small decoder (large-v3-turbo class: 4 decoder layers instead of 32)
that transcribes both Welsh and Spanish, runs in CTranslate2, and keeps live captions under about 3 s.

Status (2026-12-08): research only. No training has started.

## Recommendation

1. **Fine-tune `openai/whisper-large-v3-turbo` ourselves on public Welsh data, mixing in Spanish.**
   - No Welsh fine-tune of turbo can be downloaded today (see below).
   - Stock turbo already gives the best Spanish in our tests, and it is the only turbo-class base available.
   - Train with LoRA in fp16 on a 16 GB T4 (Colab or Kaggle), merge the adapters, then convert to CTranslate2.
2. **Ask Bangor University's Techiaith unit about their withdrawn turbo model**
   (`techiaith/whisper-large-v3-turbo-ft-btb-cv-cy`, Welsh).
   - Its archived model card reported WER 30.27 on the BTB test set.
   - Their current large-v2 model scores 26.71 on the same set. That is a measured estimate of what the smaller
     decoder costs on Welsh: about 3.5 points.
   - If they share it, it is a better starting point than stock turbo: only Spanish would need adding.
3. **Distil our current Welsh model into a small decoder**, distil-whisper style.
   - Pseudo-label untranscribed Welsh audio with the large model, then train a 2–4 layer decoder on those labels.
   - This is the most work. It is worth it only if options 1 and 2 fall short.

Rejected, for now:
- `alphaedge-ai/whisper-large-v3-turbo-cym-32768` trims turbo's vocabulary for Welsh. It reports no WER, and
  its card warns other languages may suffer.
- `BuzzASR/welsh` is full large-v3, not turbo, and Welsh only.
- `techiaith/stt_cy_parakeet_tdt_ctc_110m` is built for voice commands, with no Spanish, and outputs lowercase
  text with no punctuation.

## Existing models (checked on their model cards, 2026-12-08)

| model | base | languages | reported WER | license | CTranslate2 |
|---|---|---|---|---|---|
| techiaith/whisper-large-ft-cy-en (what we use) | whisper-large-v2 | cy, en | average 20.29 over 4 test sets (BTB 26.71, CV23-cy 15.10) | Apache-2.0 | yes (`-ct2`) |
| techiaith/whisper-large-v3-turbo-ft-btb-cv-cy | large-v3-turbo | cy | BTB 30.27 (archived card, 2024-11) | Apache-2.0 | no; repo now private or deleted |
| alphaedge-ai/whisper-large-v3-turbo-cym-32768 | large-v3-turbo, vocabulary trimmed | cy | none | Apache-2.0 | no |
| BuzzASR/welsh | large-v3 | cy | on card | MIT | no |
| techiaith/stt_cy_parakeet_tdt_ctc_110m | parakeet-tdt_ctc-110m (not Whisper) | cy, en | 30–53 (voice commands) | Apache-2.0 | n/a |

No Welsh + Spanish model of any size was found.

Our own measurements (file mode, same test clips):

| test | result |
|---|---|
| techiaith on Spanish | WER 17.4 % against YouTube captions; stock turbo gets 15.7 % |
| techiaith detecting the language of 5 s phrases | Welsh scored p(es) = 0.00 on every phrase; Spanish median 0.94–0.98 |
| stock turbo on Welsh | 62 % different from techiaith's text, so unusable |

## Public training data

| dataset | content | size | license |
|---|---|---|---|
| Common Voice Welsh 25.0 (Mozilla Data Collective) | read sentences, many speakers | 124 h validated | CC0 |
| techiaith/banc-trawsgrifiadau-bangor (BTB) | spontaneous speech, mostly podcasts | 71 h (63 h train) | CC0, gated |
| techiaith/corpws-clllc-wlga | spontaneous, verbatim | about 38 h | CC0, gated |
| cymen-arfor/lleisiau-arfor | conversation and public events, 6 accent regions | 74.7k clips | CC0 |
| Bangor Patagonia corpus (TalkBank) | Welsh–Spanish code-switching conversation, Patagonia, 94 speakers | about 21 h | GPL-3.0: check before use in model weights |
| OpenSLR SLR61 | Argentinian Spanish, read speech | 5.7k recordings | CC BY-SA 4.0 |
| Common Voice Spanish | read sentences | hundreds of hours | CC0 |

The Patagonia corpus is the only public speech in the local accent and with code-switching. Its licence and
its transcript format (CHAT) need a decision before using it.

## Recipe (to be measured in the pilot)

- **Base:** `openai/whisper-large-v3-turbo` with Hugging Face `transformers` and `peft`.
- **Data mix:** all the Welsh sets above, plus about 10–20 % Spanish (Common Voice es with SLR61) so turbo keeps
  its Spanish. Techiaith keep their model's English the same way, with about 10 % English Common Voice.
  - Freezing the encoder does not prevent forgetting (arXiv 2408.10680, 2407.06800). The Spanish has to stay in
    the mix.
- **Training:** LoRA on the attention layers, fp16 (a T4 has no bf16), gradient checkpointing, batch 8–16 with
  gradient accumulation up to an effective 64.
  - Techiaith's reference config: lr 1e-5, cosine schedule, 15k steps at batch 64, SpecAugment.
  - Force the language token when evaluating: PEFT models can misdetect the language.
- **Compute estimate (unverified, to be measured):** at about 1.5 s per step of 16 on a T4, 15k effective steps
  at batch 64 is about 60k micro-steps, roughly 25 GPU hours.
  - That fits about one week of Kaggle's free quota (30 h a week).
  - Colab's free sessions are shorter and can be cut, so checkpoint to Drive every 500 steps.
- **Export:** `merge_and_unload()`, then
  `ct2-transformers-converter --model merged/ --output_dir ct2/ --copy_files tokenizer.json preprocessor_config.json --quantization int8_float16`.
  The result loads in trawsgrifio with `--model ct2/`.

## Measuring success

Public test sets show whether the model learned. Only our own recordings show whether it works for us.

- **Public:** BTB test and Common Voice 25 cy test (Welsh); Common Voice es test (Spanish).
- **Our recordings:** the live bench (`tools/eval_live.py`) with Spanish against YouTube captions, as today.
- **Welsh on our recordings needs corrected ("gold") transcripts.** Today Welsh can only be compared against the
  large model's own output, which disagrees with itself by about 36 % when the audio is cut differently.
  - About **60 minutes of corrected Welsh** (around 8,000 words) across at least 10 recordings and speakers
    gives a WER to within roughly ±2 points. That is enough to tell a 5-point difference.
  - 20–30 minutes is the minimum for a first look.
  - Correcting the large model's draft is faster than transcribing from scratch: roughly 4–6 hours of work per
    hour of audio.
  - These transcripts stay private. They are for testing, and are never sent to an outside service without
    the owner's agreement.

## Pilot: go / no-go

Pilot: about 2–3 GPU hours on Kaggle, a LoRA run on Common Voice Welsh with 15 % Spanish. Public data only.

Go to the full run if, after the pilot:
- Welsh WER on Common Voice cy test has fallen at least halfway from stock turbo towards techiaith's 15.10;
- Spanish WER on Common Voice es test is within 2 points of stock turbo;
- the merged model converts to CTranslate2 and runs in trawsgrifio.

Stop, and stay with the current two-model or one-model setup, if:
- the Welsh WER curve has flattened far above techiaith;
- Spanish drops by more than 2 points even with the Spanish mix.

Adopt the full model only if, on our recordings:
- Welsh WER against gold is within 3 points of techiaith;
- Spanish is within 1 point of stock turbo;
- live lag is at least 0.3 s better than the current default.
