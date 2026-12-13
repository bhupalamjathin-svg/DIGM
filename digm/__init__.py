"""DIGM: training-free KV-cache eviction inside vLLM.

Library layout
  config.py            DIGMConfig: every knob in one place
  scoring.py           query-free per-head token scores (KeyDiff-style cosine, norms)
  selection.py         which prompt positions to keep (budgets, sinks, recency, question)
  compaction.py        copy kept K/V into the first slots of a request's own blocks
  vllm_integration.py  DIGMvLLM: wires the above into a running vLLM engine
                       (block freeing, RoPE offset, preemption restore, shrinking a running request)
  governor.py          when memory runs short, which running request to shrink and by how much
  runner.py            DIGMRunner + make_llm: run a batch of prompts with DIGM in a few lines
  cli.py               `digm check` (CPU self-test) and `digm demo` (GPU run on RULER)
  kvpress_presses.py   DIGM-Q for Hugging Face models as kvpress presses (optional; import it directly)

The paper's numbers come from paper_artifact/digm_vllm_v18.py, which is kept unchanged.
This package reproduces its stage-1 and throughput results exactly (see tests/).
"""
from .config import DIGMConfig
from .governor import GovernorConfig
from .runner import DIGMRunner, make_llm
from .vllm_integration import DIGMvLLM

__all__ = ["DIGMConfig", "DIGMRunner", "DIGMvLLM", "GovernorConfig", "make_llm"]
__version__ = "0.4.0"
