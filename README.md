<h1 align="center">DIGM</h1>
<p align="center"><b>Dynamic Importance-Gated Memory</b><br>
KV-cache eviction for LLM serving, built on vLLM</p>

<p align="center">
<img alt="vLLM 0.30.0 | 0.33.0" src="https://img.shields.io/badge/vLLM-0.30.0%20%7C%200.33.0-blue">
<img alt="status: research prototype" src="https://img.shields.io/badge/status-research%20prototype-orange">
<img alt="licence: Apache-2.0" src="https://img.shields.io/badge/licence-Apache--2.0-blue">
<a href="https://pypi.org/project/digm-vllm/"><img alt="PyPI" src="https://img.shields.io/pypi/v/digm-vllm"></a>
<a href="https://pepy.tech/projects/digm-vllm"><img alt="downloads" src="https://static.pepy.tech/badge/digm-vllm"></a>
</p>

<table align="center"><tr><td>

**Keep 25% of the KV cache, serve 1.4–1.8× more tokens per second.** DIGM evicts the least important cached tokens inside a stock vLLM engine, only when GPU memory runs short, at a cost of 2.0–3.4 LongBench points on 7–8B models ([results](#results)).

**Try it in five minutes** on your own GPU ([details](#try-it-in-five-minutes)):

```bash
pip install "digm-vllm[benchmarks]"   # installs vLLM too; use a fresh environment
digm demo
```

</td></tr></table>

> **What's in 0.4:** **DIGM-Q** (the question-aware variant) is available for **Hugging Face models via kvpress**
> (`digm/kvpress_presses.py`, see [below](#digm-q-for-hugging-face-models-kvpress)). The **vLLM integration** still uses
> the original question-free DIGM selection; DIGM-Q inside vLLM is in progress. DIGM-Q inside TensorRT-LLM is being
> proposed upstream (draft PR NVIDIA/TensorRT-LLM#23869).

<p align="center">
<a href="#about">About</a> ·
<a href="#results">Results</a> ·
<a href="#getting-started">Getting started</a> ·
<a href="#reproducing-the-paper">Reproducing the paper</a> ·
<a href="#try-it-on-your-hardware">Try it on your hardware</a> ·
<a href="#contributing">Contributing</a> ·
<a href="#citation">Citation</a>
</p>

<p align="center">
<img src="docs/overview.svg" alt="With a full KV cache, four requests fill GPU memory and two wait. With DIGM, each request keeps only its important tokens, so six requests run in the same memory." width="900">
</p>

---

## About

An LLM server keeps a key-value (KV) cache entry for every token of every request. On a busy GPU this cache fills the memory and limits how many requests can run at once.

DIGM is an eviction layer for vLLM. It drops the least important cached tokens of a request, only when memory runs short, and it starts with the requests that tolerate eviction best.

On three 7–8B models it raises throughput by 1.4–1.8× and shortens time to first token by 17–41%, at a cost of 2–3 LongBench accuracy points. End-to-end latency gets longer; see [Results](#results).

## How it works

DIGM runs inside a stock vLLM engine, with no kernel changes.

| Part | What it does |
|---|---|
| **Per-head scoring** | Each attention head scores every cached token from its keys and keeps its own top tokens. No query is needed. |
| **Packing** | Kept tokens are copied to the front of the request's own blocks. The freed tail blocks go back to vLLM's block pool, so the memory is really returned. |
| **Position offset** | New tokens keep their original positions, so the model's position encoding stays correct after eviction. |
| **Preemption and chunked prefill** | An evicted request can still be preempted safely, and a long prompt can be evicted while it is being prefilled. |
| **Governor** | Eviction happens only when memory runs short. Requests shrink in steps of 12.5% of their context, never below 25%. |
| **Sensitivity** | A statistic of each request's scores predicts how well it tolerates eviction. Tolerant requests shrink first. |

When DIGM keeps every token, the output is identical to full-cache vLLM.

## Results

**In one line:** keeping only 25% of the KV cache, DIGM keeps 93–96% of LongBench accuracy and lets one GPU serve 1.4–1.8× more tokens per second. Needle-in-a-haystack retrieval (RULER) loses more, and we report that openly.

**Setup.** Three 7–8B instruction models (Llama-3.1-8B, Qwen2.5-7B, Mistral-7B), AWQ 4-bit, one RTX 4080 (16 GB), vLLM 0.30.0. "Full" means no eviction. "DIGM 25%" means 75% of the context's KV cache is evicted and its memory is returned to vLLM. Full details and confidence intervals are in the paper.

### 1. Accuracy when keeping 25% of the context

| Model | LongBench full | LongBench DIGM 25% | kept | RULER-4K full | RULER-4K DIGM 25% | kept |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | 48.5 | 46.2 | 95% | 84.3 | 73.8 | 88% |
| Qwen2.5-7B | 48.9 | 46.9 | 96% | 84.7 | 65.4 | 77% |
| Mistral-7B | 47.0 | 43.6 | 93% | 82.1 | 68.1 | 83% |

"kept" = DIGM score ÷ full score.

How to read it:
- **LongBench** is closest to real use: summarising, answering questions about long documents, few-shot tasks. Here the drop is 2.0–3.4 points.
- **RULER** hides one or a few exact facts (a "needle") in a long text and asks for them. It is the hardest case for any eviction method: DIGM decides what to keep before it sees the question, so if the needle's tokens were evicted, the answer is wrong. That is why the drop here is 10–19 points.
- The **sensitivity-aware governor** (it keeps more memory in layers that break easily) beat the plain governor in 37 of 56 paired runs, and lost in 3; the gains were up to 7 accuracy points.

### 2. Serving: what the freed memory buys

| Measure | Effect of DIGM | Why |
|---|---|---|
| Throughput (generated tokens/s) | **1.4–1.8× higher** | each request uses ~4× less KV memory, so vLLM runs more requests at once |
| Time to first token | **17–41% shorter** | requests wait less in the queue to be admitted |
| Median end-to-end latency | 15–60% longer | the GPU is shared by more requests at once, so each one finishes a bit later |

This is the usual trade-off of serving more users per GPU: total work done goes up and replies start sooner, but a single request takes longer to finish. If you care only about the latency of one request at a time, eviction does not help.

### 3. Prompts longer than GPU memory

With eviction **during** prefill (`--long`), DIGM can run prompts that do not fit in the KV pool at all. Smaller check: Llama-3.2-3B, RTX 4070 laptop (8 GB), vLLM 0.33.0, 16K-token RULER prompts, a 9.6K-token KV pool, keep budget 2,048 tokens.

| Method | Prompts that ran (of 26) | Accuracy | Peak KV |
|---|---|---|---|
| Full KV | 0 (does not fit) | – | – |
| Evict after prefill | 0 (does not fit) | – | – |
| **DIGM, evict during prefill** | **26** | 52.4 | ~3.1K tokens |

### Correctness checks

Every run also checks that the eviction machinery itself is exact: with "evict nothing" (identity), DIGM must give the same output as plain vLLM, and it does on every question. Without DIGM's position (RoPE) fix, accuracy collapses (24 vs 52 on the first five questions, Llama-3.2-3B check), which shows the fix matters.

## Getting started

**Requirements**

- Any NVIDIA GPU that runs vLLM, with enough memory for the model you choose.
- vLLM 0.33.0 (latest tested) or 0.30.0. On 0.33.0 the correctness, throughput, preemption,
  long-prompt and CUDA-graph checks pass; the paper's numbers were measured on 0.30.0.
  DIGM reaches into vLLM internals, so untested versions may break.

| Tested so far | Models |
|---|---|
| 16 GB desktop GPU (RTX 4080) | Llama-3.1-8B, Qwen2.5-7B, Mistral-7B (AWQ 4-bit) |
| 8 GB laptop GPU (RTX 4070) | Llama-3.2-3B, Qwen2.5-3B (AWQ 4-bit) |

Other GPUs, larger models and unquantized models have not been tested yet. See [Try it on your hardware](#try-it-on-your-hardware).

```bash
git clone https://github.com/bhupalamjathin-svg/DIGM.git && cd DIGM
python3 -m venv ~/vllm_env && source ~/vllm_env/bin/activate
pip install -r requirements.txt
```

### Try it in five minutes

```bash
pip install "digm-vllm[benchmarks]"   # installs vLLM too; use a fresh environment
digm check                            # CPU self-test, no GPU needed
digm demo --n 16                      # GPU: Full KV vs DIGM on 16 RULER prompts with Llama-3.2-3B (AWQ)
digm demo --n 32 --pool-blocks 400    # emulate a small GPU so the memory governor has work to do
```

`digm demo` prints accuracy, the fraction of context kept and the time per mode, and checks that evicting with
"keep everything" reproduces Full KV exactly. If you run it, please share the output in a
[Results on my hardware](https://github.com/bhupalamjathin-svg/DIGM/issues/new?template=results-on-my-hardware.md) issue,
whether it works or not.

Use it from Python:

```python
import digm
from vllm import SamplingParams

llm = digm.make_llm("Qwen/Qwen2.5-3B-Instruct-AWQ", max_model_len=8192)
runner = digm.DIGMRunner(llm, digm.DIGMConfig(keep=0.25), mode="elastic")   # or "static", "full"
outs = runner.generate(prompts, SamplingParams(max_tokens=64, temperature=0))
print(outs[0]["text"], outs[0]["kept"])
```

`mode="static"` keeps `keep` of each prompt's context right after prefill (the paper's DIGM); `mode="elastic"`
evicts nothing until the KV pool runs short, then shrinks running requests (the memory governor). The last 64
tokens of each prompt (the question) are always kept; pass `n_ctx=[...]` for an exact context/question split.

Hardware: tested on RTX 4070 and RTX 4080 with vLLM 0.30 and 0.33. GPUs where vLLM uses Triton attention
instead of FlashAttention (for example Colab's T4) store the KV cache in a different layout that DIGM does
not support yet.

Models and datasets download from Hugging Face on first run (`simonjegou/ruler`, `Xnhyacinth/LongBench`).

**Quick check (3B model)**

```bash
cd paper_artifact
DIGM_SEL=head:cos python3 digm_vllm_v18.py
```

`DIGM_SEL=head:cos` selects the per-head scoring used in the paper. Without it the script falls back to an older single-layer selection (`one`), kept only for comparison.

The script loads `AMead10/Llama-3.2-3B-Instruct-AWQ` and runs each RULER test question four ways:

| Check | What it does | What to expect |
|---|---|---|
| A | Full KV cache, no eviction | baseline answer |
| B | "Eviction" that keeps every token | **must equal A exactly** |
| C | DIGM keeps 25% of the context | answer + number of freed blocks |
| D | Same as C without the position offset (first 5 questions) | shows why the offset is needed |

The script takes the model as its first argument, so you can run the same check on any model vLLM can load:

```bash
DIGM_SEL=head:cos python3 digm_vllm_v18.py <hugging-face-model-id>
```

For reference, with the default 3B model on an 8 GB laptop GPU the check takes under two minutes once the model has downloaded, and ends with:

```
identity eviction reproduces Full KV exactly : 26/26   (must be all)
per-head PERMUTED slots reproduce Full KV    : 26/26
evicted minus Full KV: -15.9 points, 95% CI [-22.1, -9.7]
```

If the first line is not N out of N, the vLLM version is wrong or something is broken. Stop there.
The accuracy drop is large here because this check uses RULER on a 3B model. Use `--longbench` for LongBench.

## Reproducing the paper

**On any GPU.** Leave the request rates out and the script measures what your GPU sustains with a full cache, then tests at 0.5×, 1× and 2× of that:

```bash
cd paper_artifact
export VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_USE_FLASHINFER_SAMPLER=0
DIGM_SEL=head:cos DIGM_DEBUG=0 DIGM_NREQ=48 DIGM_GEN=256 \
DIGM_SENS_FLOOR=0.25 DIGM_SERVE_MODES=full,sens \
python3 digm_vllm_v18.py --serve <hugging-face-model-id> 4 0.85
```

`full` is the normal full cache and `sens` is DIGM's final policy. The last argument is the share of GPU memory vLLM may use.

**The paper's exact setting.** Mixed 4K/8K/16K prompts, bursty arrivals, at 1× and 2× of full-cache capacity, Llama-3.1-8B:

```bash
DIGM_SEL=head:cos DIGM_DEBUG=0 \
DIGM_MIX=4096:0.5,8192:0.3,16384:0.2 DIGM_BURST=2.0 DIGM_MAXLEN=24576 DIGM_NREQ=40 DIGM_GEN=256 \
DIGM_SEED=0 DIGM_SENS_FLOOR=0.25 DIGM_RATES=0.564,1.128 DIGM_SERVE_MODES=sens \
python3 digm_vllm_v18.py --serve hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 4 0.85
```

Those rates (`DIGM_RATES`) are what 1× and 2× meant on the 16 GB GPU used for the paper. On other hardware, use the first command.

All runs: `bash run_lab_tue.sh`, then `bash run_lab_wed.sh`. They take many hours, skip any run that already finished, and expect the environment at `~/vllm_env`. The summaries they produced for the paper are in `paper_artifact/results/`.

**Modes**

| Flag | What it runs |
|---|---|
| (none) | the quick check above |
| `--throughput` | all requests submitted at once: full cache vs eviction |
| `--serve` | timed arrivals: time to first token, per-token time, latency, accuracy |
| `--stress` | small memory pool: preemption after eviction, with and without restore |
| `--long` | eviction during chunked prefill, for prompts longer than the memory pool |
| `--longbench` | LongBench accuracy at a fixed budget |

Settings are `DIGM_*` environment variables. They are commented near the top of the script and where each mode starts.

## Repository layout

```
digm/                    the library
  config.py              DIGMConfig: every knob in one place
  scoring.py             query-free per-head scores (KeyDiff-style cosine, norms)
  selection.py           which tokens to keep: budgets, sinks, recency, question, per-head top-k
  compaction.py          copy kept K/V into the first slots of a request's own blocks
  vllm_integration.py    DIGMvLLM: block freeing, RoPE offset, preemption restore inside vLLM
  kvpress_presses.py     DIGM-Q for Hugging Face models as kvpress presses (needs kvpress; see below)
trtllm/                  DIGM-Q in TensorRT-LLM: prototype, LongBench/AIME/cost scripts, fused Triton kernel, results
experiments/
  voice/                 DIGM on speech LLMs (Qwen2.5-Omni-3B, Ultravox): audio needle test and results
  diagnosis/             what DIGM-Q loses on multi-document QA, and whether restoring it helps
benchmarks/
  stage1.py              correctness + RULER accuracy (identity / permutation checks)
  throughput.py          many requests at once: Full KV vs DIGM
tests/
  test_cpu_equivalence.py   no GPU needed: library == paper script on random KV
  test_kvpress_presses.py   no GPU needed: DIGM-Q presses keep one shared keep set of the requested size
  run_equivalence.sh        on a GPU: library and paper script give identical stage-1 results
paper_artifact/
  digm_vllm_v18.py       the exact script behind the paper's numbers (kept unchanged)
  run_lab_tue.sh, run_lab_wed.sh, results/
docs/overview.svg
```

The paper's numbers come from `paper_artifact/digm_vllm_v18.py`, kept unchanged so they can be reproduced exactly. The `digm/` library gives the same results (checked by `tests/`) and is the code to build on. Stress, long-prompt, LongBench and serving benchmarks and the governor still live in the paper script for now.

### Using the library

```python
import os; os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
from vllm import LLM, SamplingParams
from digm import DIGMConfig, DIGMvLLM

llm = LLM("AMead10/Llama-3.2-3B-Instruct-AWQ", enable_prefix_caching=False, enforce_eager=True, async_scheduling=False)
digm = DIGMvLLM(llm, DIGMConfig(keep=0.25, sel="head:cos"), num_kv_heads=8, head_dim=128)

# after a request's prompt is prefilled (see benchmarks/stage1.py for the full loop):
#   keep = digm.select_keep(rid, n_ctx, n)   # n_ctx = context length, n = prompt length
#   digm.evict(rid, keep, n)                 # frees ~75% of its KV blocks back to vLLM
```

### DIGM-Q for Hugging Face models (kvpress)

DIGM-Q is the question-aware variant: it scores the prompt with the attention of its last 64 queries at one middle
layer and keeps the same chunks in every layer and head. In our tests it matches SnapKV's accuracy while scoring one
layer instead of all of them (see `trtllm/README.md` and `experiments/`).

```python
# pip install kvpress && pip install --no-deps digm-vllm     (--no-deps: skips installing vLLM, not needed here)
from transformers import AutoModelForCausalLM, DynamicCache
from digm.kvpress_presses import DIGMQ1Press, patch_kvpress_cache_position

patch_kvpress_cache_position()          # needed with recent transformers; harmless otherwise
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype="bfloat16", device_map="cuda")
press = DIGMQ1Press(compression_ratio=0.75, score_layer=model.config.num_hidden_layers // 2)  # keep 25%
cache = DynamicCache()
with press(model):
    model(input_ids=prompt_ids, past_key_values=cache)   # the prompt's cache is compressed during prefill
# decode as usual from `cache` (continue position ids from the original prompt length)
```

`DIGMQ2Press` scores two layers (3/8 and 5/8 of the depth) and helped on speech models; `DIGMQPress(mix="norm")` is
the original question-agnostic key-norm DIGM.

## Try it on your hardware

DIGM has only been tested on models up to 8B, on single 8 GB and 16 GB GPUs. Results on anything else are welcome, good or bad:

- larger models (13B, 32B, 70B) and unquantized models;
- larger GPUs (24 GB, 48 GB, 80 GB);
- other model families.

Run the quick check and the "any GPU" serving command, then open an issue using the **Share results** template. Reported results will be collected in a table here, with credit.

## Limitations

- Tested on vLLM 0.30.0 and 0.33.0 only.
- Single GPU, in-process engine, prefix caching off, async scheduling off.
- The paper's runs used eager mode (`DIGM_EAGER=1`, the default here).
- Other figures in the paper came from earlier versions of this script. They are not in this repo yet.

## Roadmap

- Move the remaining benchmarks and the governor into the library.
- A vLLM plugin built on vLLM's block-eviction API (PR #53871).
- DIGM-Q inside TensorRT-LLM's KV-cache compression framework (issue NVIDIA/TensorRT-LLM#23162; first PR #23869, draft).
- Larger models and multi-GPU.

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for how to report a bug, what to check before a pull request, and how contributions are licensed.

## Citation

See [CITATION.cff](CITATION.cff), or use GitHub's "Cite this repository" button. The preprint link will be added here.

## Licence

[Apache License 2.0](LICENSE). Copyright 2026 Sai Jathin Bhupalam and Naveen N C (see [NOTICE](NOTICE)).

## Acknowledgements

DIGM is built on [vLLM](https://github.com/vllm-project/vllm). Accuracy is measured on RULER and LongBench.

The idea, experiments and results are the authors'. An AI assistant was used to write the code. The authors ran every experiment and checked the results.

## Authors

- **Sai Jathin Bhupalam**, B.E. CSE (AI/ML), Ramaiah Institute of Technology, Bengaluru. KV-cache and LLM inference efficiency. [GitHub](https://github.com/bhupalamjathin-svg) · [LinkedIn](https://www.linkedin.com/in/sai-jathin-bhupalam-502b88344/)
- **Dr. Naveen N C**, Professor, Ramaiah Institute of Technology, Bengaluru. Research guide and co-inventor of DIGM. [LinkedIn](https://www.linkedin.com/in/dr-naveen-n-c-b1b17345/)
