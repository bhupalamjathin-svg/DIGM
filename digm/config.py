"""All DIGM knobs in one place. Defaults match paper_artifact/digm_vllm_v18.py."""
from dataclasses import dataclass
import os


@dataclass
class DIGMConfig:
    keep: float = 0.25          # fraction of the context kept (ignored when budget > 0)
    budget: int = 0             # > 0: keep this many context tokens instead of keep * context
    sel: str = "head:cos"       # "head:<kind>" per-head (composite) | "one" DIGM-one | "<kind>/<fusion>" consensus | "stream"
    lstar: int = 4              # layer whose keys drive DIGM-one
    n_sink: int = 4             # attention-sink tokens always kept (DIGM-one, consensus, stream)
    recent_frac: float = 0.5    # DIGM-one: share of the budget given to the most recent tokens
    pool: int = 5               # DIGM-one: max-pool window over scores
    head_sinks: bool = False    # per-head mode: also force the first n_sink tokens
    preempt_mode: str = "restore"   # "restore" puts the original prompt back on preemption | "naive"
    use_evict_api: bool = True  # use vLLM's evict_token_range_for_request when the engine has it

    @classmethod
    def from_env(cls, **over):
        """Read the same DIGM_* environment variables as the paper script."""
        c = cls(
            keep=float(os.environ.get("DIGM_KEEP", "0.25")),
            budget=int(os.environ.get("DIGM_BUDGET", "0")),
            sel=os.environ.get("DIGM_SEL", "head:cos"),
            head_sinks=os.environ.get("DIGM_HEAD_SINKS", "0") == "1",
            preempt_mode=os.environ.get("DIGM_PREEMPT", "restore"),
            use_evict_api=os.environ.get("DIGM_EVICT_API", "1") == "1",
        )
        for k, v in over.items():
            setattr(c, k, v)
        return c
