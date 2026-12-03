# SPDX-License-Identifier: Apache-2.0
"""Minimal repro (no DIGM code): one prompt that does not fit the KV cache pool, TensorRT-LLM PyTorch backend,
KVCacheManagerV2.

Observed on 1.3.0 (Qwen3-1.7B, RTX 4070 Laptop 8 GB, max_seq_len 16512, one 16384-token prompt):
  pool far too small (fraction 0.30 - 0.66)  -> "Error in event loop: User-provided base page indices is too short"
  pool slightly too small (fraction 0.68)    -> no error; the scheduler retries resize_context forever, GPU idle
  pool big enough (fraction >= 0.70)         -> works

  timeout 180 python3 trtllm_pool_repro.py --frac 0.68 --prompt-len 16384 --max-seq-len 16512; echo "exit $?"
(exit 124 = hung until timeout)
"""
import argparse
import random
import time

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
ap.add_argument("--frac", type=float, default=0.68, help="KvCacheConfig.free_gpu_memory_fraction")
ap.add_argument("--prompt-len", type=int, default=16384)
ap.add_argument("--max-seq-len", type=int, default=16512)
ap.add_argument("--new", type=int, default=1)
ap.add_argument("--requests", type=int, default=2, help="sequential generate() calls (fresh prompt each)")
ap.add_argument("--no-overlap", action="store_true", help="disable_overlap_scheduler=True (as in our DIGM runs)")
a = ap.parse_args()

from tensorrt_llm import LLM, SamplingParams  # noqa: E402
from tensorrt_llm.llmapi import KvCacheConfig  # noqa: E402

llm = LLM(model=a.model, backend="pytorch", max_seq_len=a.max_seq_len, max_num_tokens=a.max_seq_len,
          max_batch_size=1, disable_overlap_scheduler=a.no_overlap,
          kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True, enable_block_reuse=False,
                                        free_gpu_memory_fraction=a.frac))
rng = random.Random(0)
for i in range(a.requests):
    prompt = [rng.randrange(1000, 100000) for _ in range(a.prompt_len)]
    print(f"[repro] request {i + 1}/{a.requests}: one {a.prompt_len}-token prompt (fraction {a.frac}, "
          f"max_seq_len {a.max_seq_len})", flush=True)
    t = time.time()
    out = llm.generate([prompt], SamplingParams(max_tokens=a.new, temperature=0.0, ignore_eos=True), use_tqdm=False)
    print(f"[repro] request {i + 1} finished in {time.time() - t:.1f} s, {len(out[0].outputs[0].token_ids)} token(s)",
          flush=True)
llm.shutdown()
