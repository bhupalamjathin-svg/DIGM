# DIGM on speech models: the audio needle test

Does DIGM keep the right part of a long *spoken* prompt? A speech LLM turns audio into tokens in its KV cache, so a
long call fills memory fast. This test hides one spoken keyword ("...the keyword of the day is volcano...", espeak-ng)
in 1–10 minute recordings joined from LibriSpeech clips, asks for it, and checks the answer after the prompt's cache
has been cut to 25%, 10% or 5%.

Script: `digm_voice_needle.py` (uses the presses in `../../trtllm/digm_ablate_q.py`).

```bash
# Qwen2.5-Omni-3B (needs ~12 GB of GPU memory; audio up to 5 min)
python digm_voice_needle.py --backend omni --sanity          # the model must hear the keyword at all
python digm_voice_needle.py --backend omni                   # 1/2/4 min, keep 25% and 50%
python digm_voice_needle.py --backend omni --keeps 0.1,0.05 --minutes 2,4 --seeds 6
python digm_voice_needle.py --backend omni --confirm         # 36 fresh recordings, keep 25%
python digm_voice_needle.py --backend omni --q-after         # question asked AFTER the audio is compressed
# Ultravox v0.5 (Llama-3.2-1B + Whisper encoder; fits an 8 GB laptop GPU)
python digm_voice_needle.py --sanity && python digm_voice_needle.py && python digm_voice_needle.py --ablate
```

Needs: `espeak-ng` (apt), `librosa soundfile kvpress transformers`; Ultravox also needs `peft` and access to
`meta-llama/Llama-3.2-1B-Instruct`.

## Results (December 2026; RTX 4080 for Qwen2.5-Omni, RTX 4070 Laptop for Ultravox)

Counts are recordings answered correctly **out of those the full cache answered correctly**, so a miss is something
compression lost. Question in the prompt. "Two-layer DIGM-Q" scores at 3/8 and 5/8 of the depth with 10% of the budget
pinned to recent tokens; "DIGM-Q" is the one-layer engine version (one layer chooses for all layers).

**Qwen2.5-Omni-3B**, 1–4 min recordings (about 25 audio tokens per second, up to ~6,300 tokens):

| Method | Keep 25% | Keep 10% | Keep 5% |
|---|---|---|---|
| SnapKV | 26/26 | 35/35 | 35/35 |
| Two-layer DIGM-Q | 26/26 | 35/35 | 33/35 |
| DIGM-Q | 25/26 | 34/35 | 33/35 |
| Key-norm DIGM (never sees the question) | 26/26 | 32/35 | 27/35 |
| StreamingLLM (sinks + recent) | 18/26 | 23/35 | 25/35 |

Confirm run, 36 new 2-minute recordings at keep 25%: SnapKV 36/36, two-layer DIGM-Q 36/36, DIGM-Q 35/36.

**Ultravox v0.5 1B** (about 6 audio tokens per second; this small model finds the keyword with the full cache only
about half the time, so treat it as a weaker test): at keep 25%, DIGM-Q kept 13/20 against SnapKV 18/20 on fresh
recordings; two-layer DIGM-Q kept 17/20. Smaller chunks did not help; layer 4 of 16 was much worse than 8 or 12.

**What this shows:** DIGM matches SnapKV down to 10% of the cache on this test while scoring one or two layers instead
of all of them, with one keep set shared by every head and layer. It is not more accurate: at 5% SnapKV leads.

**Limits:** one keyword per recording, English audiobook speech, small numbers of recordings, question in the prompt.
Not yet measured: the question-after-audio setting (`--q-after`) and timing on the speech model.
