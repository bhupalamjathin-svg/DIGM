"""DIGM: training-free KV-cache eviction inside vLLM.

Library layout
  config.py            DIGMConfig: every knob in one place
  scoring.py           query-free per-head token scores (KeyDiff-style cosine, norms)
  selection.py         which prompt positions to keep (budgets, sinks, recency, question)
  compaction.py        copy kept K/V into the first slots of a request's own blocks
  vllm_integration.py  DIGMvLLM: wires the above into a running vLLM engine
                       (block freeing, RoPE offset, preemption restore)

The paper's numbers come from paper_artifact/digm_vllm_v18.py, which is kept unchanged.
This package reproduces its stage-1 and throughput results exactly (see tests/).
"""
from .config import DIGMConfig
from .vllm_integration import DIGMvLLM

__all__ = ["DIGMConfig", "DIGMvLLM"]
__version__ = "0.2.0"
