# DIGM in TensorRT-LLM (prototype)

An out-of-tree prototype of DIGM as a method in TensorRT-LLM's KV cache compression framework
(`tensorrt_llm/_torch/kv_cache_compression`), plus the benchmark scripts behind the numbers in
[NVIDIA/TensorRT-LLM#23162](https://github.com/NVIDIA/TensorRT-LLM/issues/23162).

**Status:** research prototype for discussion, not the upstream implementation. The upstream version will follow
the framework's "Adding a compression method" guide (own config class, factory branch, GPU-side scoring, tests).

## What it does

At the end of prefill (`on_context_step_end`), for each request:

1. Read the keys of one middle layer (`score_layer = num_layers / 4`) for the prompt from the KV pool.
2. Score each token by its z-scored key norm, averaged over KV heads (low norm = keep), then max-pool (window 5).
3. Average the scores over fixed 8-token chunks, so spans are kept or dropped whole.
4. Keep a fixed budget: 4 sink tokens + a recent window (25% of the budget) + the best-scoring chunks.
5. Compact every layer with the framework's own mover (`build_compaction_params` / `compact`), shrink the
   cache, and add the evicted count to `request.py_num_compressed_tokens` so RoPE positions stay original.

## Requirements

- TensorRT-LLM **1.3.0**, PyTorch backend, `KvCacheConfig(use_kv_cache_manager_v2=True, enable_block_reuse=False)`
- Tested on SM89 (RTX 4070 Laptop 8 GB). Dense attention, beam width 1, no speculative decoding.
- kvpress comparison: `kvpress` 0.5.x, `transformers` 5.x, `accelerate`, `fire<0.7`
- On WSL, TRT-LLM needed these before any run:

```bash
export OMPI_MCA_btl=self,vader OMPI_MCA_btl_vader_single_copy_mechanism=none OMPI_MCA_pml=ob1
export OMPI_MCA_btl_tcp_if_include=lo OMPI_MCA_oob_tcp_if_include=lo OMPI_MCA_hwloc_base_binding_policy=none
export PMIX_MCA_gds=hash TLLM_WORKER_USE_SINGLE_PROCESS=1
```

## Files

| File | What it is |
|---|---|
| `digm_trtllm_proto.py` | The DIGM compression manager, the factory hook, and `identity` / `evict` / `trace` modes |
| `digm_trtllm_bench_v2.py` | Retrieval benchmark in TRT-LLM: full cache vs DIGM vs a sink+recent window |
| `digm_kvpress_compare.py` | Same prompts through kvpress: DIGM vs StreamingLLM, SnapKV, KeyDiff, ChunkKV, Knorm, ExpectedAttention |
| `digm_tasks.py` | Prompt generators (passkey; RULER-style multi-key NIAH) shared by both |
| `digm_ablate.py` | Dev-set ablation (score layer, keep high/low, chunk size, recent share). Refuses the test seed. |
| `digm_needle_retention.py` | Diagnostic: share of the target needle's tokens each method keeps |
| `digm_cost.py` | Prefill overhead, decode speed and peak memory per method (HF + kvpress, batch 1) |
| `digm_trtllm_aime.py` | AIME 2025 in TRT-LLM: full KV vs DIGM, with how many prompts triggered eviction and how many prompt tokens were kept |
| `digm_longbench.py` | LongBench through kvpress's official evaluation pipeline: full KV vs DIGM, DIGM-Q, ChunkKV, SnapKV, question in or after the compressed prompt |
| `digm_ablate_q.py` | Dev-set ablation with the question in prefill: norm-only vs query-aware single-layer scoring, chunk size |
| `results/` | CSV outputs of the runs reported below, and the dev ablation log |

## How to run

Put all `.py` files in one folder. Settings come from environment variables:
`DIGM_MODEL` (default `Qwen/Qwen3-0.6B`), `DIGM_LAYER` (default: number of layers / 4, read from the model),
`DIGM_CHUNK` (8), `DIGM_RECENT` (0.25), `DIGM_MAX_SEQ` (8192), `DIGM_MEM_FRAC` (KV share of free GPU memory, 0.4).
Geometry (layers, KV heads, head size, page size, pools) is read from the model and the KV cache manager, not hard-coded.

```bash
# Sanity: budget = prompt length, compaction runs, output must match the stock engine exactly
python3 digm_trtllm_proto.py identity

# Per-step bookkeeping (position, retained KV, capacity, history_length), chunked prefill, keep 25%
python3 digm_trtllm_proto.py trace
DIGM_HISTORY_FIX=0 python3 digm_trtllm_proto.py trace     # stock KVCacheManagerV2 behaviour

# TRT-LLM retrieval benchmark with the reported settings
DIGM_LAYER=7 DIGM_CHUNK=8 python3 digm_trtllm_bench_v2.py --task mk --recent 0.25
DIGM_MODEL=Qwen/Qwen3-1.7B DIGM_MEM_FRAC=0.8 DIGM_LAYER=7 DIGM_CHUNK=8 \
  python3 digm_trtllm_bench_v2.py --task mk --recent 0.25      # 1.7B on an 8 GB GPU needs the larger KV share

# kvpress comparison (question appended after compression, kvpress's protocol)
python3 digm_kvpress_compare.py --task mk --presses full,digm,digmv,streaming,snapkv,keydiff,chunkkv \
  --digm-layer 7 --digm-chunk 8 --digm-recent 0.25
# ...or with the question inside the compressed prompt (the TRT-LLM use case)
python3 digm_kvpress_compare.py --task mk --question-in-prefill --presses full,digmv,snapkv,streaming \
  --digm-layer 7 --digm-chunk 8 --digm-recent 0.25
```

In `digm_kvpress_compare.py`, `digm` is the original configuration (layer 1, token-level, recent 50%) and `digmv`
the one configured by the `--digm-*` flags.

## Results

Task: RULER-style multi-key retrieval. Varied random-sentence haystack, 4 "special magic number" needles with
different names, the question asks for one 7-digit value. 10 depths × 3 lengths (~2K/4K/7K tokens), greedy
decoding, test seed 0. Keep = share of prompt tokens retained.

**TRT-LLM** (whole prompt, context + question, compressed at the end of prefill):

| Method | 0.6B, 25% | 0.6B, 50% | 1.7B, 25% | 1.7B, 50% |
|---|---|---|---|---|
| full cache | 28/30 | | 29/30 | |
| DIGM | 20/30 | 24/30 | 24/30 | 28/30 |
| window (4 sinks + recent) | 7/30 | 15/30 | 7/30 | 15/30 |

**kvpress** (context compressed, question appended afterwards):

| Method | 0.6B, 25% | 0.6B, 50% | 1.7B, 25% | 1.7B, 50% |
|---|---|---|---|---|
| full cache | 27/30 | | 29/30 | |
| DIGM | 18/30 | 23/30 | 24/30 | 29/30 |
| KeyDiff | 1/30 | 10/30 | 13/30 | 25/30 |
| ChunkKV (SnapKV, chunk 20) | 7/30 | 14/30 | 11/30 | 19/30 |
| StreamingLLM | 8/30 | 15/30 | 8/30 | 15/30 |
| SnapKV | 2/30 | 5/30 | 2/30 | 3/30 |
| DIGM, original configuration | 3/30 | 8/30 | 3/30 | 8/30 |

**Protocol.** The settings (score layer = layers / 4, chunk 8, recent 25%) were picked from 48 variants on a
separate dev set (seed 1, Qwen3-0.6B, 25% keep; log in `results/`), then fixed and run once on the test set,
including on Qwen3-1.7B. The original configuration fails here because layer-1 key norms do not single out the
needles in varied text: it keeps about 20% of the target needle's tokens versus 25% of other tokens.

**Limits so far.** Two small models from one family, one synthetic task, 30 prompts per cell. Short prompts at
25% keep are a weak spot (2/10 on 0.6B, 7/10 on 1.7B at ~2K). Scoring is a per-request Python path, so no
latency or throughput numbers yet. LongBench, AIME, an attention-based comparison with the question in prefill,
MLA models and serving metrics are the next steps listed in the issue.

## Prototype-only shortcuts

- TRT-LLM has no DIGM config class yet, so the script passes a `TriAttentionKvCacheCompressionConfig` with
  `calibration_path="__digm__"` as a carrier and patches `create_kv_cache_compression_manager` to build DIGM.
- `KVCacheManagerV2._resize_context_history` is patched for DIGM-bound managers so `history_length` stays at 0
  during prefill. Stock KVCMv2 sets it to the prompt length, after which the cache cannot be resized below the
  prompt ("History length cannot exceed capacity"). The upstream fix is discussed in the issue.
- Requires block reuse off and dense attention; the manager refuses other setups.

## License, patent, authors

Apache-2.0, like the rest of this repository. DIGM is covered by Indian patent application IN202641128952
(applicants: Sai Jathin Bhupalam and Dr. Naveen N C); this code is offered under Apache-2.0, including its patent
grant. Authors: Sai Jathin Bhupalam and Dr. Naveen N C (Ramaiah Institute of Technology, Bengaluru).

An AI assistant (Claude) helped write this code. The authors ran every experiment and checked the results.

## Lab RTX 4080, December 12 2026: query window and two-layer scoring (LongBench dev tasks, keep 25%)

narrativeqa, samsum, passage_count, repobench-p, 20% sample, question in the prompt. Runners: `run_lab_w128.sh`,
`run_lab_q2.sh`.

| Method | Qwen3-1.7B | Qwen3-4B |
|---|---|---|
| Full cache | 20.8 | 23.9 |
| DIGM-Q, engine version (`digm_q1`) | 21.0 | 24.7 |
| DIGM-Q, 128-query window | 20.5 | 24.4 |
| DIGM-Q, 10% recent | 20.8 | 24.6 |
| Two-layer DIGM-Q (`digm_q2`) | 20.3 | 24.4 |
| SnapKV | 20.7 | 24.6 |
| SnapKV, 128-query window | 21.0 | 24.1 |

A 128-query window moves each method by under a point, up or down, so the default stays 64. Two-layer scoring is
neutral on text (it helped on speech models, see `../experiments/voice`). The engine version stays the default.
