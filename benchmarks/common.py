"""Shared setup for the benchmarks: engine creation, RULER prompts, strict scoring."""
import os, sys, random
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"          # DIGM needs the in-process engine

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root -> import digm

STRICT_SLACK = 5


def parse_args():
    """Same positional args as the paper script: model layer gpu_util questions_per_task."""
    a = sys.argv[1:]
    model = a[0] if len(a) > 0 else "AMead10/Llama-3.2-3B-Instruct-AWQ"
    lstar = int(a[1]) if len(a) > 1 else 4
    gpu_util = float(a[2]) if len(a) > 2 else 0.8
    per_task = int(a[3]) if len(a) > 3 else 2
    return model, lstar, gpu_util, per_task


def make_engine(model, gpu_util, cfg, extra=None):
    """Create the vLLM engine and wrap it with DIGM."""
    from transformers import AutoConfig
    from vllm import LLM
    from digm import DIGMvLLM
    hf = AutoConfig.from_pretrained(model)
    H = hf.num_key_value_heads
    D = getattr(hf, "head_dim", None) or hf.hidden_size // hf.num_attention_heads
    extra = dict(extra or {})
    if "awq" in model.lower():
        extra.setdefault("quantization", "awq")
    if os.environ.get("DIGM_POOL_BLOCKS"):                    # emulate a small GPU
        extra["num_gpu_blocks_override"] = int(os.environ["DIGM_POOL_BLOCKS"])
    eager = os.environ.get("DIGM_EAGER", "1") == "1"
    kw = dict(model=model, gpu_memory_utilization=gpu_util, enforce_eager=eager,
              max_model_len=int(os.environ.get("DIGM_MAXLEN", "8192")), enable_prefix_caching=False, **extra)
    try:
        llm = LLM(async_scheduling=False, **kw)
    except TypeError:
        llm = LLM(**kw)
    d = DIGMvLLM(llm, cfg, H, D)
    print(f"\n[vLLM] {model} | layers {d.L} | kv heads {d.H} | D {d.D} | block {d.BS} | l*={cfg.lstar} | "
          f"free blocks {d.pool.get_num_free_blocks()} | evict API {d.use_evict_api} | digm package", flush=True)
    return llm, d, eager


def ruler_by_task(ctx_len):
    from datasets import load_dataset
    by_task = {}
    for row in load_dataset("simonjegou/ruler", str(ctx_len))["test"]:
        by_task.setdefault(row["task"], []).append(row)
    return by_task


def ruler_rows(ctx_len, per_task, split="dev"):
    """Same rows as the paper script: per task, seeded shuffle, first per_task (dev) or rows 10.. (heldout)."""
    by_task = ruler_by_task(ctx_len)
    rng = random.Random(42); out = []
    for task in sorted(by_task):
        rows = by_task[task]; rng.shuffle(rows)
        out += rows[:per_task] if split == "dev" else rows[10:10 + per_task]
    return out, by_task


def build_prompt(tok, row):
    """Token ids of the chat prompt, and n_ctx = where the context ends (everything after is kept)."""
    full = tok.apply_chat_template([{"role": "user", "content": row["context"] + "\n\n" + row["question"]}],
                                   tokenize=False, add_generation_prompt=True) + (row.get("answer_prefix") or "")
    cut = full.find(row["context"]) + len(row["context"])
    ids = tok(full, add_special_tokens=False).input_ids
    n_ctx = len(tok(full[:cut], add_special_tokens=False).input_ids) - 2
    return ids, max(n_ctx, 8)


def strict(pred, ans):
    ans = [ans] if isinstance(ans, str) else list(ans)
    kk = sum(len(a.split()) for a in ans) + STRICT_SLACK
    head = " ".join((pred or "").split()[:kk]).lower()
    return sum(a.lower() in head for a in ans) / len(ans)
