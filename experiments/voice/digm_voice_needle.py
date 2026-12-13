# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Sai Jathin Bhupalam and Naveen N C
"""Voice feasibility test: does DIGM keep a spoken fact in a long audio prompt?

Model: Ultravox v0.5 (Whisper-large-v3-turbo encoder + Llama-3.2-1B-Instruct). The audio becomes ~6 LLM tokens per
second inside Llama's KV cache, so the same kvpress presses we use on text compress the audio tokens.

Test ("audio needle"): LibriSpeech clips are joined into one 2/5/10-minute recording. One spoken sentence with a
random password word (espeak-ng) is inserted at 10%/50%/90% depth. The question comes after the audio, in the prompt:
    "What is the keyword of the day mentioned in the recording?"
Each method keeps 25% or 50% of the prompt's KV cache; we score whether the answer contains the password.

Methods: full cache, StreamingLLM (sinks + recent: control, should lose the needle), SnapKV, DIGM key-norm
(question-agnostic), DIGM-Q (kvpress version) and DIGM-Q one-layer (the TensorRT-LLM engine semantics).

    python digm_voice_needle.py --sanity           # 1 min: can the model hear the needle at all?
    python digm_voice_needle.py                    # full grid, ~15-30 min on an 8 GB laptop GPU

Needs: espeak-ng (apt), librosa, soundfile, kvpress, transformers>=4.56, HF access to meta-llama/Llama-3.2-1B-Instruct.
"""
import argparse
import csv
import io
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "trtllm"))   # DIGM-Q presses (digm_ablate_q.py, digm_kvpress_compare.py)
SR = 16000
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
# VERSION 8. A spoken 4-digit code failed the sanity check ("four" heard as "for"), so the needle is one distinctive word.
PASSWORDS = ["elephant", "volcano", "pineapple", "umbrella", "telescope", "giraffe", "lighthouse", "avocado",
             "kangaroo", "saxophone", "dinosaur", "chocolate", "butterfly", "submarine", "pyramid", "tornado"]
QUESTION = ("What is the keyword of the day mentioned in the recording? "
            "Answer with that one word only.")


# ----------------------------------------------------------------------------------------------- audio building
def tts(text):
    """espeak-ng -> 16 kHz float32. Robotic, but Whisper transcribes it reliably."""
    import librosa
    import soundfile as sf
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        subprocess.run(["espeak-ng", "-v", "en-us", "-s", "135", "-w", f.name, text], check=True)
        y, sr = sf.read(f.name, dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return (0.9 * y / (np.abs(y).max() + 1e-6)).astype(np.float32)


def needle(word):
    return tts(f"Please note: the keyword of the day is {word}. Again, the keyword of the day is {word}.")


def load_pool(minutes, dataset):
    """Enough LibriSpeech clips for the longest haystack (+20% slack), decoded with soundfile (no torchcodec)."""
    import soundfile as sf
    from datasets import Audio, load_dataset
    if dataset == "dummy":
        ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
    else:
        ds = load_dataset("openslr/librispeech_asr", "clean", split="validation", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    need, have, pool = minutes * 60 * 1.2, 0.0, []
    for ex in ds:
        a = ex["audio"]
        y, sr = sf.read(io.BytesIO(a["bytes"]) if a.get("bytes") else a["path"], dtype="float32")
        if sr != SR:
            import librosa
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        pool.append(y)
        have += len(y) / SR
        if have >= need:
            break
    print(f"[voice] clip pool: {len(pool)} clips, {have / 60:.1f} min", flush=True)
    return pool


def haystack(pool, minutes, depth, needle_wav, rng):
    gap = np.zeros(int(0.3 * SR), np.float32)
    clips = pool[:]
    rng.shuffle(clips)
    out, t = [], 0.0
    for c in clips:
        out.append(c)
        t += len(c) / SR + 0.3
        if t >= minutes * 60:
            break
    k = int(round(depth * len(out)))
    out.insert(k, needle_wav)
    return np.concatenate([x for c in out for x in (c, gap)])


# ----------------------------------------------------------------------------------------------- model
def load_model(model_id, device):
    import transformers
    model = transformers.AutoModel.from_pretrained(model_id, trust_remote_code=True, dtype=torch.bfloat16)
    model.to(device).eval()
    proc = transformers.AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    lm = model.language_model
    if hasattr(lm, "get_base_model"):                           # unwrap a PEFT wrapper if present
        lm = lm.get_base_model()
    return model, proc, lm


@torch.no_grad()
def embed(model, proc, audio, device, chunk_batch=4):
    """Text + audio embeddings exactly as UltravoxModel.forward merges them; computed once per prompt."""
    turns = [{"role": "user", "content": f"<|audio|>\n\n{QUESTION}"}]
    text = proc.tokenizer.apply_chat_template(turns, add_generation_prompt=True, tokenize=False)
    x = proc(text=text, audio=audio, sampling_rate=SR)
    ids = x["input_ids"].to(device)
    emb = model.get_input_embeddings()(ids).clone()
    av = x["audio_values"].to(device, model.audio_tower.dtype)
    lens = x["audio_lens"].to(device)
    outs = []
    for i in range(0, av.shape[0], chunk_batch):                # Whisper 30 s chunks, a few at a time
        h = model.audio_tower.forward(av[i:i + chunk_batch], audio_len=lens[i:i + chunk_batch]).last_hidden_state
        outs.append(model.multi_modal_projector.forward(h.to(emb.dtype)))
    ae = torch.cat(outs)
    n_audio = 0
    for i in range(ae.shape[0]):
        s, n = int(x["audio_token_start_idx"][i]), int(x["audio_token_len"][i])
        emb[0, s:s + n] = ae[i][:n]
        n_audio += n
    return emb, n_audio


@torch.no_grad()
def answer(lm, tok, emb, press, max_new=16):
    from transformers import DynamicCache
    cache = DynamicCache()
    L = emb.shape[1]
    with (press(lm) if press is not None else nullcontext()):
        try:
            out = lm(inputs_embeds=emb, past_key_values=cache, use_cache=True, logits_to_keep=1)
        except TypeError:
            out = lm(inputs_embeds=emb, past_key_values=cache, use_cache=True)
    kept = cache.get_seq_length()
    stop = {tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>")}
    nxt = out.logits[:, -1].argmax(-1)
    gen = []
    for i in range(max_new):
        if int(nxt) in stop:
            break
        gen.append(int(nxt))
        pos = torch.tensor([[L + i]], device=emb.device)            # original positions continue after eviction
        out = lm(input_ids=nxt[:, None], past_key_values=cache, position_ids=pos, use_cache=True)
        nxt = out.logits[:, -1].argmax(-1)
    return tok.decode(gen, skip_special_tokens=True).strip(), kept


def hit(word, text):
    return word in text.lower()


def digits(text):
    t = text.lower()
    for i, w in enumerate(WORDS):
        t = re.sub(rf"\b{w}\b", str(i), t)
    return re.sub(r"\D", "", t)


# ----------------------------------------------------------------------------------------------- Qwen2.5-Omni
def load_omni(model_id, device, low_memory=False):
    """Thinker only (text out). We do not use Qwen2_5OmniProcessor: on some transformers versions it crashes while
    loading the video processor when torchvision is missing. Audio needs only the tokenizer + Whisper features."""
    from types import SimpleNamespace
    from transformers import AutoFeatureExtractor, AutoTokenizer, Qwen2_5OmniThinkerForConditionalGeneration
    dmap = device
    if low_memory:   # 8 GB GPUs: the image/video encoder (~1.3 GB) is never used here, so it stays in CPU RAM
        dmap = {"model": device, "audio_tower": device, "lm_head": device, "visual": "cpu"}
    try:
        thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16,
                                                                              device_map=dmap)
    except (ValueError, KeyError) as e:
        print(f"[voice] low-memory device map not accepted ({e}); loading everything on {device}", flush=True)
        thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16,
                                                                              device_map=device)
    thinker.eval()
    proc = SimpleNamespace(tokenizer=AutoTokenizer.from_pretrained(model_id),
                           fe=AutoFeatureExtractor.from_pretrained(model_id))
    return thinker, proc


def omni_inputs(thinker, proc, audio, device):
    """Same tensors Qwen2_5OmniProcessor builds: Whisper features padded to 5 min, and <|AUDIO|> repeated once per
    audio-encoder output frame inside <|audio_bos|> ... <|audio_eos|> (chat_template.json of Qwen2.5-Omni)."""
    f = proc.fe(audio, sampling_rate=SR, return_attention_mask=True, padding="max_length", return_tensors="pt")
    feats, fmask = f["input_features"], f["attention_mask"]
    r = thinker.audio_tower._get_feat_extract_output_lengths(fmask.sum(-1))
    n_audio = int((r[1] if isinstance(r, tuple) else r)[0])
    head = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
            "<|audio_bos|>" + "<|AUDIO|>" * n_audio + "<|audio_eos|>")
    tail = QUESTION + "<|im_end|>\n<|im_start|>assistant\n"
    h_ids = proc.tokenizer(head, return_tensors="pt", add_special_tokens=False)["input_ids"]
    t_ids = proc.tokenizer(tail, return_tensors="pt", add_special_tokens=False)["input_ids"]
    ids = torch.cat([h_ids, t_ids], dim=1)
    audio_id = proc.tokenizer.convert_tokens_to_ids("<|AUDIO|>")
    assert int((ids == audio_id).sum()) == n_audio, "audio placeholder count mismatch"
    x = {"input_ids": ids.to(device), "attention_mask": torch.ones_like(ids).to(device),
         "input_features": feats.to(device, thinker.dtype), "feature_attention_mask": fmask.to(device),
         "n_head": h_ids.shape[1]}
    return x, n_audio


@torch.no_grad()
def answer_omni(thinker, tok, x, press, max_new=16, q_after=False, timing=None):
    """Prefill with the press (audio encoder runs inside), then greedy decode with explicit M-RoPE positions that
    continue after the ORIGINAL prompt, not after the shorter compressed cache.

    q_after=True is the realistic call setting: the press compresses the audio turn BEFORE the question exists (so
    query-aware methods can only use the end of the audio as their observation window). The question is then
    prefilled on top of the compressed cache, uncompressed, and the model answers."""
    from transformers import DynamicCache
    cache = DynamicCache()
    seen = {}

    def grab(module, args, kwargs):
        if kwargs.get("position_ids") is not None and "pos" not in seen:
            seen["pos"] = kwargs["position_ids"]

    n_head = x["n_head"]
    model_in = {k: v for k, v in x.items() if k != "n_head"}
    if q_after:
        model_in["input_ids"] = x["input_ids"][:, :n_head]
        model_in["attention_mask"] = x["attention_mask"][:, :n_head]
    h = thinker.model.register_forward_pre_hook(grab, with_kwargs=True)
    try:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with (press(thinker) if press is not None else nullcontext()):
            try:
                out = thinker(**model_in, past_key_values=cache, use_cache=True, logits_to_keep=1)
            except TypeError:
                out = thinker(**model_in, past_key_values=cache, use_cache=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if timing is not None:
            timing["prefill_ms"] = 1000 * (time.perf_counter() - t0)
    finally:
        h.remove()
    kept = cache.get_seq_length()
    pos0 = seen["pos"]
    nxt_pos = int(pos0.max()) + 1
    if q_after:                                   # the question arrives now, on top of the compressed audio
        q_ids = x["input_ids"][:, n_head:]
        T = q_ids.shape[1]
        pos = (torch.arange(T, device=q_ids.device) + nxt_pos).view(1, 1, T).expand(pos0.shape[0], 1, T)
        out = thinker(input_ids=q_ids, past_key_values=cache, position_ids=pos, use_cache=True)
        nxt_pos += T
    stop = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    nxt = out.logits[:, -1].argmax(-1)
    gen = []
    for i in range(max_new):
        if int(nxt) in stop:
            break
        gen.append(int(nxt))
        pos = torch.full_like(pos0[..., -1:], nxt_pos + i)
        out = thinker(input_ids=nxt[:, None], past_key_values=cache, position_ids=pos, use_cache=True)
        nxt = out.logits[:, -1].argmax(-1)
    return tok.decode(gen, skip_special_tokens=True).strip(), kept


# ----------------------------------------------------------------------------------------------- presses
def patch_kvpress():
    """Two fixes for running kvpress presses here:
    1. transformers >= ~5.1 no longer passes cache_position to attention layers. We rebuild it from the cache length,
       so prefill (cache holds exactly this call's tokens) and decode (one new token) are told apart correctly.
    2. Qwen2.5-Omni uses multimodal RoPE: cos/sin arrive as (3, batch, seq, dim). kvpress expects (batch, seq, dim), so
       we merge the three sections exactly as apply_multimodal_rotary_pos_emb does."""
    from kvpress.presses.base_press import BasePress
    orig = BasePress.forward_hook

    def forward_hook(self, module, input, kwargs, output):
        kwargs = dict(kwargs)
        hs = kwargs.get("hidden_states", input[0] if input else None)
        if kwargs.get("cache_position") is None and hs is not None:
            q = hs.shape[1]
            cache = kwargs.get("past_key_values")
            n = cache.get_seq_length(module.layer_idx) if cache is not None else q
            kwargs["cache_position"] = torch.arange(n - q, n, device=hs.device)
        pe = kwargs.get("position_embeddings")
        if pe is not None and pe[0].dim() == 4:
            cfg = module.config
            rs = getattr(cfg, "rope_scaling", None) or getattr(cfg, "rope_parameters", None) or {}
            sec = rs.get("mrope_section")
            if sec:
                sec2 = list(sec) * 2
                cos, sin = pe
                cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(sec2, dim=-1))], dim=-1)
                sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(sec2, dim=-1))], dim=-1)
                kwargs["position_embeddings"] = (cos, sin)
        return orig(self, module, input, kwargs, output)

    BasePress.forward_hook = forward_hook


def make_presses(nl, keeps):
    from kvpress import SnapKVPress, StreamingLLMPress
    from digm_ablate_q import DIGMQ1Press, DIGMQ2Press, DIGMQPress
    from digm_kvpress_compare import DIGMPress
    runs = [("full", 1.0, None)]
    for k in keeps:
        cr = round(1 - k, 4)
        runs += [
            ("streaming_llm", k, StreamingLLMPress(compression_ratio=cr)),
            ("snapkv", k, SnapKVPress(compression_ratio=cr)),
            ("digm_norm", k, DIGMPress(compression_ratio=cr, score_layer=nl // 4, chunk=8, recent_frac=0.25)),
            ("digm_q", k, DIGMQPress(compression_ratio=cr, score_layer=nl // 2, mix="query", chunk=8,
                                     recent_frac=0.25)),
            ("digm_q1", k, DIGMQ1Press(compression_ratio=cr, score_layer=nl // 2, chunk=8, recent_frac=0.25)),
            ("digm_q2", k, DIGMQ2Press(compression_ratio=cr, first_layer=round(3 * nl / 8),
                                       score_layer=round(5 * nl / 8), chunk=8, recent_frac=0.10)),
        ]
    return runs


def make_ablation(nl, keep):
    """Why does DIGM-Q lose short spoken words at 25%? Vary chunk size, pinned recent share, max-pool and layer."""
    from kvpress import SnapKVPress
    from digm_ablate_q import DIGMQ1Press
    cr = round(1 - keep, 4)
    runs = [("full", 1.0, None), ("snapkv", keep, SnapKVPress(compression_ratio=cr))]
    for chunk, recent, pool, layer in [(8, 0.25, 5, nl // 2),          # current DIGM-Q
                                       (4, 0.25, 5, nl // 2), (1, 0.25, 5, nl // 2),
                                       (8, 0.10, 5, nl // 2), (1, 0.10, 5, nl // 2),
                                       (1, 0.10, 1, nl // 2),
                                       (1, 0.10, 5, nl // 4), (1, 0.10, 5, 3 * nl // 4)]:
        runs.append((f"q1_c{chunk}_r{recent:g}_p{pool}_L{layer}", keep,
                     DIGMQ1Press(compression_ratio=cr, score_layer=layer, chunk=chunk, recent_frac=recent, pool=pool)))
    from digm_ablate_q import DIGMQ2Press
    for tag, a_, b_ in [("late", nl // 2, 3 * nl // 4), ("mid", round(3 * nl / 8), round(5 * nl / 8))]:
        runs.append((f"q2{tag}_c8_r0.1_L{a_}+L{b_}", keep,
                     DIGMQ2Press(compression_ratio=cr, first_layer=a_, score_layer=b_, chunk=8, recent_frac=0.1,
                                 pool=5)))
    return runs


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="ultravox", choices=["ultravox", "omni"],
                    help="omni = Qwen2.5-Omni-3B thinker (needs ~12 GB VRAM; audio limit 5 min)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--q-after", action="store_true",
                    help="omni only: compress the audio BEFORE the question arrives (realistic call setting)")
    ap.add_argument("--low-memory", action="store_true", help="omni only: keep the unused vision encoder on CPU")
    ap.add_argument("--minutes", default="2,5,10", help="haystack lengths in minutes")
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--keeps", default="0.25,0.5")
    ap.add_argument("--dataset", default="librispeech", choices=["librispeech", "dummy"])
    ap.add_argument("--sanity", action="store_true", help="needle alone + one 2-min haystack, full cache only")
    ap.add_argument("--confirm", action="store_true",
                    help="fresh recordings (seeds 100-111): full, SnapKV, DIGM-Q, two-layer DIGM-Q (3/8+5/8 depth), keep 25%%")
    ap.add_argument("--ablate", action="store_true",
                    help="DIGM-Q variants at keep 25%% on 2/5-min recordings, 6 seeds (use with default --minutes)")
    ap.add_argument("--output", default=os.path.join(HERE, "voice_results"))
    a = ap.parse_args()

    dev = "cuda"
    patch_kvpress()
    t0 = time.time()
    omni = a.backend == "omni"
    if a.model is None:
        a.model = "Qwen/Qwen2.5-Omni-3B" if omni else "fixie-ai/ultravox-v0_5-llama-3_2-1b"
    if omni:
        if a.minutes == "2,5,10":
            a.minutes = "1,2,4"                     # Qwen2.5-Omni's audio front end takes at most 5 minutes
        thinker, proc = load_omni(a.model, dev, low_memory=a.low_memory)
        tok = proc.tokenizer
        tc = getattr(thinker.config, "text_config", thinker.config)
        nl = tc.num_hidden_layers

        def prep(wav):
            return omni_inputs(thinker, proc, wav, dev)

        TIMING = {}

        def run(x, press):
            return answer_omni(thinker, tok, x, press, q_after=a.q_after, timing=TIMING)

        def plen(x):
            return x["input_ids"].shape[1]
    else:
        model, proc, lm = load_model(a.model, dev)
        tok = proc.tokenizer
        nl = lm.config.num_hidden_layers

        def prep(wav):
            return embed(model, proc, wav, dev)

        def run(x, press):
            return answer(lm, tok, x, press)

        def plen(x):
            return x.shape[1]
    print(f"[voice] {a.model}: LLM layers {nl}; loaded in {time.time() - t0:.0f}s", flush=True)

    if a.sanity:
        for word in ["elephant", "volcano", "telescope"]:
            nd = needle(word)
            emb, n_audio = prep(nd)
            ans, _ = run(emb, None)
            print(f"[sanity] needle only ({len(nd) / SR:.1f}s, {n_audio} audio tokens): '{ans}'  "
                  f"-> {'OK' if hit(word, ans) else 'MISSED'}")
        code = "pineapple"
        nd = needle(code)
        pool = load_pool(2, a.dataset)
        wav = haystack(pool, 2, 0.5, nd, random.Random(0))
        emb, n_audio = prep(wav)
        ans, _ = run(emb, None)
        print(f"[sanity] 2-min haystack ({len(wav) / SR / 60:.1f} min, {n_audio} audio tokens, prompt {plen(emb)}): "
              f"'{ans}' -> {'OK' if hit(code, ans) else 'MISSED'}")
        print("[sanity] If the needle-only line is MISSED, the test itself is broken; tell Sai before the full run.")
        return

    seed0 = 0
    if a.q_after and not omni:
        raise SystemExit("--q-after is implemented for --backend omni only")
    if omni:
        a.output += "_omni" + ("_qafter" if a.q_after else "")
    if a.ablate:
        a.minutes, a.seeds, a.output = ("2,4" if omni else "2,5"), 6, a.output + "_ablate"
    if a.confirm:
        a.minutes, a.seeds, a.output, seed0 = "2", 12, a.output + "_confirm", 100
    minutes = [float(m) for m in a.minutes.split(",")]
    depths = [float(d) for d in a.depths.split(",")]
    runs = make_ablation(nl, 0.25) if a.ablate else make_presses(nl, [float(k) for k in a.keeps.split(",")])
    if a.confirm:   # chosen on the ablation recordings; checked here on recordings never seen before
        runs = [r for r in make_ablation(nl, 0.25)
                if r[0] in ("full", "snapkv") or r[0].startswith("q2mid")
                or r[0] in (f"q1_c8_r0.25_p5_L{nl // 2}", f"q1_c8_r0.1_p5_L{nl // 2}")]
    pool = load_pool(max(minutes), a.dataset)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in minutes:
        for d in depths:
            for seed in range(seed0, seed0 + a.seeds):
                rng = random.Random(hash((m, d, seed)) & 0xFFFFFFFF)
                code = rng.choice(PASSWORDS)
                wav = haystack(pool, m, d, needle(code), rng)
                emb, n_audio = prep(wav)
                for name, keep, press in runs:
                    ans, kept = run(emb, press)
                    ok = int(hit(code, ans))
                    pms = round(TIMING.get("prefill_ms", float("nan")), 1) if omni else float("nan")
                    rows.append(dict(minutes=m, depth=d, seed=seed, method=name, keep=keep, correct=ok, prefill_ms=pms,
                                     prompt_tokens=plen(emb), audio_tokens=n_audio, kept_tokens=kept,
                                     code=code, answer=ans))
                    torch.cuda.empty_cache()
                done = [r for r in rows if r["minutes"] == m and r["depth"] == d and r["seed"] == seed]
                print(f"[voice] {m:g} min, depth {d:.1f}, seed {seed}: prompt {plen(emb)} tokens "
                      f"({n_audio} audio); correct: " + " ".join(f"{r['method']}@{r['keep']:g}={r['correct']}"
                                                                 for r in done), flush=True)

    with open(out / "voice_needle.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # Summary: accuracy (%) per method/keep, per haystack length and overall.
    keys = []
    for r in rows:
        k = (r["method"], r["keep"])
        if k not in keys:
            keys.append(k)
    # Accuracy only on recordings the full cache answers correctly: what compression actually lost.
    okfull = {(r["minutes"], r["depth"], r["seed"]) for r in rows if r["method"] == "full" and r["correct"]}
    lines_c = [f"\n=== Kept when the full cache was right ({len(okfull)} recordings) ==="]
    for meth, keep in [k for k in dict.fromkeys((r["method"], r["keep"]) for r in rows)]:
        sub = [r["correct"] for r in rows if r["method"] == meth and r["keep"] == keep
               and (r["minutes"], r["depth"], r["seed"]) in okfull]
        if sub:
            lines_c.append(f"{meth:28s}{keep:>6.2f}   {sum(sub)}/{len(sub)}")
    lines = [f"\n=== Audio needle ({a.model}; {a.seeds} seeds x {len(depths)} depths per length) ===",
             f"{'method':28s}{'keep':>6s}" + "".join(f"{f'{m:g} min':>9s}" for m in minutes) + f"{'all':>8s}"
             + f"{'prefill ms':>12s}"]
    for meth, keep in keys:
        rs = [r for r in rows if r["method"] == meth and r["keep"] == keep]
        cells = []
        for m in minutes:
            sub = [r["correct"] for r in rs if r["minutes"] == m]
            cells.append(f"{100 * sum(sub) / len(sub):>8.0f}%")
        ms = [r["prefill_ms"] for r in rs if r["prefill_ms"] == r["prefill_ms"]]
        ms_txt = f"{np.median(ms):>12.0f}" if ms else f"{'-':>12s}"
        lines.append(f"{meth:28s}{keep:>6.2f}" + "".join(cells) + f"{100 * sum(r['correct'] for r in rs) / len(rs):>7.0f}%"
                     + ms_txt)
    toks = {m: int(np.mean([r["prompt_tokens"] for r in rows if r["minutes"] == m])) for m in minutes}
    lines.append("prompt tokens (mean): " + ", ".join(f"{m:g} min = {t}" for m, t in toks.items()))
    if omni:
        lines.append("prefill ms = median time of the compressed prefill (audio encoder + LLM + scoring/eviction); "
                     "subtract the 'full' row to get the selection overhead")
        if a.q_after:
            lines.insert(1, "MODE: question asked AFTER the audio was compressed")
    text = "\n".join(lines + lines_c)
    print(text)
    (out / "summary_voice_needle.txt").write_text(text + "\n")
    print(f"\n[voice] done in {(time.time() - t0) / 60:.1f} min; per-prompt rows in {out / 'voice_needle.csv'}")


if __name__ == "__main__":
    main()
    # The streaming LibriSpeech reader leaves a download thread alive, which makes Python abort while shutting down
    # ("PyGILState_Release ... finalizing"). Results are already written, so exit without the finalizer.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
