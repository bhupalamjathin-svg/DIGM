"""High-level API: run a batch of prompts through vLLM with DIGM, without writing the engine loop yourself.

    import digm
    from vllm import SamplingParams

    llm = digm.make_llm("Qwen/Qwen2.5-3B-Instruct-AWQ", max_model_len=8192)
    runner = digm.DIGMRunner(llm, digm.DIGMConfig(keep=0.25), mode="elastic")
    outs = runner.generate(["...long document...\\n\\nQuestion: ..."], SamplingParams(max_tokens=64, temperature=0))
    print(outs[0]["text"], outs[0]["kept"])

Modes
  full      no eviction (the baseline)
  identity  evict but keep every token; the output must equal "full" exactly (a correctness check)
  static    after a prompt is prefilled, keep cfg.keep of its context (the paper's DIGM)
  elastic   no eviction until memory runs short; then the governor shrinks running requests (the paper's
            elastic governor)
  sens      elastic, but requests measured as tolerant (share25 below the median) are shrunk first and further

Only the context part of a prompt is evicted. The last `protect_last` tokens (the question) are always kept;
pass n_ctx per prompt for an exact split.
"""
import itertools
import os

import torch

from .config import DIGMConfig
from .governor import GovernorConfig, blocks_needed_next_step, pick_shrink, share25
from .vllm_integration import DIGMvLLM, relax_kv_memory_check

MODES = ("full", "identity", "static", "elastic", "sens")
_uid = itertools.count()


def make_llm(model: str, *, num_gpu_blocks_override=None, relax_memory_check=False, **kwargs):
    """Create a vLLM LLM the way DIGM needs it: in-process engine, prefix caching off, synchronous scheduling.
    Extra keyword arguments go to vllm.LLM (for example max_model_len, gpu_memory_utilization, quantization).
    num_gpu_blocks_override emulates a smaller GPU (fewer KV blocks), which is where the governor matters."""
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    if relax_memory_check:
        relax_kv_memory_check()
    from vllm import LLM

    kwargs.setdefault("enable_prefix_caching", False)
    if num_gpu_blocks_override is not None:
        kwargs["num_gpu_blocks_override"] = int(num_gpu_blocks_override)
    if "awq" in model.lower():
        kwargs.setdefault("quantization", "awq")
    try:
        return LLM(model=model, async_scheduling=False, **kwargs)
    except TypeError:                                    # older vLLM without async_scheduling
        return LLM(model=model, **kwargs)


def _kv_geometry(llm):
    hf = llm.llm_engine.model_config.hf_config
    text = hf.get_text_config() if hasattr(hf, "get_text_config") else hf
    heads = text.num_attention_heads
    kv_heads = getattr(text, "num_key_value_heads", None) or heads
    head_dim = getattr(text, "head_dim", None) or text.hidden_size // heads
    return kv_heads, head_dim


class DIGMRunner:
    def __init__(self, llm, cfg: DIGMConfig = None, mode: str = "elastic", governor: GovernorConfig = None,
                 protect_last: int = 64):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.llm, self.mode = llm, mode
        self.cfg = cfg or DIGMConfig()
        self.gcfg = governor or GovernorConfig()
        self.protect_last = protect_last
        kv_heads, head_dim = _kv_geometry(llm)
        self.dv = DIGMvLLM(llm, self.cfg, kv_heads, head_dim)
        self.engine = llm.llm_engine
        self.stats = {}

    # ------------------------------------------------------------------
    def _tokenize(self, prompt):
        if isinstance(prompt, str):
            return self.llm.get_tokenizer()(prompt, add_special_tokens=True).input_ids
        return list(prompt)

    def _maybe_evict_static(self, rid, m):
        """Evict once after the prompt is computed; evict AGAIN after a restored preemption's re-prefill."""
        dv = self.dv
        req = dv.sched.requests[rid]
        st = dv.evicted.get(rid)
        if m["ev"] and not (st is not None and st["needs"]):
            return
        if req.num_computed_tokens >= m["n"] and req.num_output_tokens >= 1 and rid in dv.runner.req_states.req_id_to_index:
            if self.mode == "identity":
                keep = torch.arange(m["n"], device=dv.dev)
            else:
                keep = dv.select_keep(rid, m["n_ctx"], m["n"])
            dv.evict(rid, keep, m["n"])
            m["ev"] = True
            m["evictions"] += 1
            m["kc"] = int(keep.shape[-1]) - (m["n"] - m["n_ctx"])

    def _governor_step(self, meta_by_rid):
        dv = self.dv
        running = list(dv.sched.running)
        try:
            w = next(iter(dv.sched.waiting))
            waiting_len = len(w.prompt_token_ids)
        except (StopIteration, TypeError, AttributeError):
            waiting_len = None
        need = blocks_needed_next_step((r.num_computed_tokens for r in running), waiting_len, dv.BS)
        free = dv.pool.get_num_free_blocks()
        sens = self.mode == "sens"
        population = [m.get("sens") for m in meta_by_rid.values() if m["fin"] is None]
        for _ in range(self.gcfg.max_shrinks_per_step):
            if free >= need:
                return
            eligible = {}
            for rid, m in meta_by_rid.items():
                if rid not in dv.sched.requests or rid not in dv.runner.req_states.req_id_to_index:
                    continue
                req = dv.sched.requests[rid]
                if req.num_output_tokens >= 1 and req in dv.sched.running:
                    eligible[rid] = m
            pick = pick_shrink(eligible, self.gcfg, sensitivity=sens, population_sens=population)
            if pick is None:
                self.stats["floor_hit"] += 1
                return
            rid, new_kc = pick
            free += dv.shrink(rid, meta_by_rid[rid], new_kc)
            meta_by_rid[rid]["evictions"] += 1
            self.stats["shrinks"] += 1

    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(self, prompts, sampling_params, n_ctx=None):
        """prompts: strings or token-id lists. n_ctx: optional context length per prompt (the rest is kept).
        Returns one dict per prompt: text, token_ids, n_prompt, n_ctx, kept (fraction of context kept at the end),
        evictions, preemptions."""
        dv, engine = self.dv, self.engine
        self.stats = {"shrinks": 0, "floor_hit": 0}
        run = next(_uid)
        meta, order = {}, []
        for j, p in enumerate(prompts):
            ids = self._tokenize(p)
            nc = n_ctx[j] if n_ctx is not None else max(len(ids) - self.protect_last, 0)
            tag = f"digm{run}q{j}X"
            meta[tag] = {"n": len(ids), "n_ctx": nc, "kc": nc, "ev": False, "evictions": 0, "rid": None, "fin": None,
                         "text": None, "token_ids": None, "sens": None, "S": None, "preempts": 0}
            order.append(tag)
            engine.add_request(tag, {"prompt_token_ids": ids}, sampling_params)
        tag_of = {}
        while engine.has_unfinished_requests():
            if self.mode in ("elastic", "sens"):
                self._governor_step({m["rid"]: m for m in meta.values() if m["rid"] is not None})
            outs = engine.step()
            for rid in list(dv.sched.requests):
                tg = tag_of.get(rid) or next((t for t in meta if t in str(rid)), None)
                if tg is None:
                    continue
                tag_of[rid] = tg
                req, m = dv.sched.requests[rid], meta[tg]
                m["rid"] = rid
                st = dv.evicted.get(rid)
                if self.mode in ("elastic", "sens") and st is not None and st["needs"]:   # restored after preemption
                    st["needs"] = False
                    m["kc"], m["S"] = m["n_ctx"], None
                if self.mode == "sens" and m["sens"] is None and req.num_output_tokens >= 1 \
                        and req.num_computed_tokens >= m["n"] and rid in dv.runner.req_states.req_id_to_index \
                        and m["n_ctx"] > 0:
                    m["S"] = dv.scores(rid, m["n_ctx"])
                    m["sens"] = share25(m["S"])
                if self.mode in ("identity", "static") and m["n_ctx"] > 0:
                    self._maybe_evict_static(rid, m)
            for o in outs:
                if o.finished:
                    tg = next((t for t in meta if t in str(o.request_id)), None)
                    if tg is not None:
                        m = meta[tg]
                        m["fin"] = True
                        m["text"] = o.outputs[0].text
                        m["token_ids"] = list(o.outputs[0].token_ids)
                        st = dv.evicted.get(m["rid"])
                        if st is not None:
                            m["preempts"] = st["preempts"]
                        dv.release(m["rid"])
        dv.offset.zero_()
        return [{"text": meta[t]["text"], "token_ids": meta[t]["token_ids"], "n_prompt": meta[t]["n"],
                 "n_ctx": meta[t]["n_ctx"], "kept": (meta[t]["kc"] / meta[t]["n_ctx"]) if meta[t]["n_ctx"] else 1.0,
                 "evictions": meta[t]["evictions"], "preemptions": meta[t]["preempts"]} for t in order]
