"""DIGM as a TensorRT-LLM KV-cache compression method (out-of-tree prototype, TRT-LLM 1.3.0).

DIGM is a context-final, iteration-driven method: when a request's prefill finishes
(`on_context_step_end`), score its prompt tokens by the key norms of one shared layer,
keep `budget` of them (sinks + recent window + DIGM's choice), and compact the cache with
TRT-LLM's algorithm-neutral mover (`kv_cache_compression/compaction.py`). The runtime keeps
the original RoPE positions through `request.py_num_compressed_tokens`.

Wiring for the prototype only: TRT-LLM's config union has no DIGM entry yet, so we pass a
TriAttention config as a carrier (calibration_path="__digm__") and patch the manager factory
to build DIGM instead. The upstream version would add its own config class and factory branch.

Usage (inside trtllm_env, single GPU):
  python3 digm_trtllm_proto.py identity     # keep every prompt token: output must match baseline exactly
  python3 digm_trtllm_proto.py evict 0.25   # keep 25% of a long passkey prompt, check the answer
  python3 digm_trtllm_proto.py trace        # per-step position / retained KV / capacity / history_length table
  DIGM_HISTORY_FIX=0 python3 digm_trtllm_proto.py trace   # same, without the workaround (stock KVCM)
Env: DIGM_LAYER (default 1; DIGM's dev choice for Qwen), DIGM_MODEL (default Qwen/Qwen3-0.6B).
"""
import os
import sys
import time

os.environ.setdefault("TLLM_WORKER_USE_SINGLE_PROCESS", "1")  # executor in this process -> patch applies

import torch
import torch.nn.functional as F

MODEL = os.environ.get("DIGM_MODEL", "Qwen/Qwen3-0.6B")
_L = os.environ.get("DIGM_LAYER")
SCORE_LAYER = int(_L) if _L else None   # None: num_layers // 4, derived from the model at bind time
# DIGM defaults from the kvpress implementation (recent_frac can be overridden for ablations)
N_SINK, RECENT_FRAC, POOL = 4, float(os.environ.get("DIGM_RECENT", "0.25")), 5
CHUNK = int(os.environ.get("DIGM_CHUNK", "8"))   # >1: average scores over fixed chunks, keep whole chunks
MAX_SEQ = int(os.environ.get("DIGM_MAX_SEQ", "8192"))
MEM_FRAC = float(os.environ.get("DIGM_MEM_FRAC", "0.4"))
POLICY = os.environ.get("DIGM_POLICY", "digm")  # "digm" | "window" (control: sinks + most recent only)
DIGM_TAG = "__digm__"
HOOK_MS = []      # (milliseconds, requests evicted) per context-step hook call that evicted something
EVICT_LOG = []    # (request id, prefill tokens, retained tokens, evicted?, recompute replay?) per finished prefill
# What to do when TRT-LLM replays prefill for a recompute-paused request (prompt + generated tokens):
#   "all"  = treat it like any prefill (evict down to the budget; the original prototype behaviour)
#   "skip" = never evict on a replay
#   "prompt" = only the original user prompt is eligible: rescore it, keep the budget from it, and keep every
#              generated token that the replay folded into the prompt (option (b) on issue #23162)
REPLAY_POLICY = os.environ.get("DIGM_REPLAY", "all")
if REPLAY_POLICY not in ("all", "skip", "prompt"):
    raise ValueError(f"DIGM_REPLAY must be all, skip or prompt, got {REPLAY_POLICY!r}")
REPLAY_LOG = []   # per replay: request id, replay length, our recorded first-prefill length, engine fields, overlap
IDENTITY = False  # set by the identity test: budget must equal the engine's prompt length
TRACE = os.environ.get("DIGM_TRACE", "0") == "1"              # print per-step KV bookkeeping (trace mode)
HISTORY_FIX = os.environ.get("DIGM_HISTORY_FIX", "1") != "0"  # 0: show what happens without the workaround


def _ntok(req):
    for f in (lambda: req.get_num_tokens(0), lambda: len(req.get_tokens(0))):
        try:
            return int(f())
        except Exception:
            pass
    return -1


def _int_attr(obj, name):
    try:
        v = getattr(obj, name)
        return int(v() if callable(v) else v)
    except Exception:
        return None


def _trace(event, req, cache, **fields):
    if not TRACE:
        return
    base = dict(req=req.py_request_id, tokens=_ntok(req), compressed=int(getattr(req, "py_num_compressed_tokens", 0)),
                capacity=int(cache.capacity) if cache is not None else -1,
                history=int(cache.history_length) if cache is not None else -1)
    base.update(fields)
    print(f"[TRACE] {event:34s} " + "  ".join(f"{k}={v}" for k, v in base.items()), flush=True)


def digm_keep_indices(keys: torch.Tensor, n_keep: int) -> torch.Tensor:
    """keys: [heads, P, dim] for the scoring layer -> sorted int32 indices of the n_keep kept tokens.
    Same rule as DIGMPress: z-scored mean key norm, keep LOW norms, max-pool 5, sinks + recent pinned."""
    P = keys.shape[1]
    if POLICY == "window":
        return torch.cat([torch.arange(N_SINK), torch.arange(P - (n_keep - N_SINK), P)]).to(
            device=keys.device, dtype=torch.int32)
    n = keys.float().norm(dim=-1).mean(dim=0)                     # [P]
    n = (n - n.mean()) / (n.std() + 1e-6)
    s = F.max_pool1d((-n).view(1, 1, P), POOL, 1, POOL // 2).view(P)
    if CHUNK > 1:
        pad = (-P) % CHUNK
        s = F.pad(s, (0, pad)).view(-1, CHUNK).mean(-1).repeat_interleave(CHUNK)[:P].clone()
    s[:N_SINK] = float("inf")
    s[P - max(int(n_keep * RECENT_FRAC), 1):] = float("inf")
    keep = torch.topk(s, n_keep).indices
    return torch.sort(keep).values.to(torch.int32)


def install_digm():
    import tensorrt_llm._torch.pyexecutor._util as U
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheCompressionManager
    from tensorrt_llm._torch.kv_cache_compression.compaction import build_compaction_params, compact
    from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
        copy_batch_block_offsets_to_device)

    class DIGMCompressionManager(KVCacheCompressionManager):
        """Context-final eviction: one shared keep set per request, applied to every layer and head."""

        def __init__(self, config, *, pretrained_config=None):
            super().__init__(config, pretrained_config=pretrained_config)
            self.budget = int(config.budget)
            self.rounds = 0

        def bind_kv_cache_managers(self, kv_cache_manager, draft_kv_cache_manager=None):
            if draft_kv_cache_manager is not None:
                raise NotImplementedError("DIGM prototype: no speculative decoding")
            super().bind_kv_cache_managers(kv_cache_manager, None)
            m = kv_cache_manager
            if m.enable_block_reuse:
                raise NotImplementedError("DIGM prototype: set enable_block_reuse=False")
            m._digm_hold_history = True
            layers = [int(x) for x in m.pp_layers]
            pc = self.pretrained_config
            cfg = (pc.get_text_config() if hasattr(pc, "get_text_config") else pc).to_dict()
            if any("sliding" in str(t).lower() for t in (cfg.get("layer_types") or [])):
                raise NotImplementedError("DIGM prototype: dense attention only")
            layout = dict(
                layer_pools=[m.get_buffers(l, kv_layout="HND") for l in layers],   # [pages, K/V, H, T, D]
                dense_layers=list(range(len(layers))), swa_layers=[], swa_window=None,
                layer_pool_ids=tuple(int(m.layer_to_pool_mapping_dict[m.layer_offsets[l]]) for l in layers),
            )
            self._layers = layers
            self.score_layer = SCORE_LAYER if SCORE_LAYER is not None else len(layers) // 4
            if not 0 <= self.score_layer < len(layers):
                raise ValueError(f"[DIGM] score layer {self.score_layer} outside 0..{len(layers) - 1}")
            self._layout = layout
            dev = layout["layer_pools"][0].device
            cap = int(m.max_batch_size)
            self._cap = cap
            self._tail_cap = int(m.num_extra_kv_tokens) + int(m._kv_reserve_draft_tokens) + 1
            blocks = int(m.max_blocks_per_seq)          # full page-table width (already 4-aligned)
            shape = (int(m.num_pools), cap, 2, blocks)
            pin = torch.cuda.is_available()
            self._bo_host = torch.empty(shape, dtype=torch.int32, device="cpu", pin_memory=pin)
            self._bo_dev = torch.empty(shape, dtype=torch.int32, device=dev)
            self._ident = torch.arange(cap, dtype=torch.int32, device="cpu", pin_memory=pin)
            self._kept = torch.zeros((cap, self.budget), dtype=torch.int32, device=dev)
            self._src_len = torch.zeros(cap, dtype=torch.int32, device=dev)
            self._dst_base = torch.zeros(cap, dtype=torch.int32, device=dev)     # kept tokens move to 0..budget-1
            self._move_off = torch.zeros(cap + 1, dtype=torch.int32, device=dev)
            self._params = (build_compaction_params(
                layout, block_offsets=self._bo_dev, kept_ordinals=self._kept,
                source_lengths=self._src_len, dense_destination_bases=self._dst_base,
                dense_move_offsets=self._move_off, protected_tail_capacity=self._tail_cap),)
            print(f"[DIGM] bound ({POLICY}, replay {REPLAY_POLICY}, layer {self.score_layer}, chunk {CHUNK}, recent {RECENT_FRAC}): {len(layers)} layers, score layer {self.score_layer}, budget {self.budget}, "
                  f"tail cap {self._tail_cap}, {int(m.tokens_per_block)}-token pages", flush=True)

        def _layer_keys(self, rid: int, P: int) -> torch.Tensor:
            m = self.kv_cache_manager
            pages = m.get_batch_cache_indices([rid], layer_idx=self.score_layer)[0]
            buf = self._layout["layer_pools"][self.score_layer]
            k = buf[torch.as_tensor(pages, device=buf.device, dtype=torch.long), 0]   # [nb, H, T, D]
            H, D = k.shape[1], k.shape[3]
            return k.permute(1, 0, 2, 3).reshape(H, -1, D)[:, :P]

        def on_context_step_end(self, requests, **kwargs):
            # Time the whole hook (scoring + compaction + resize). The engine sends a request's first token
            # before update_resources() runs this hook, so the cost lands on the next step, not on TTFT.
            torch.cuda.synchronize()
            t = time.perf_counter()
            n_before = len(EVICT_LOG)
            self._on_context_step_end(requests, **kwargs)
            torch.cuda.synchronize()
            evicted = sum(1 for e in EVICT_LOG[n_before:] if e[3])
            if evicted:
                HOOK_MS.append(((time.perf_counter() - t) * 1e3, evicted))

        def _on_context_step_end(self, requests, **kwargs):
            m = self.kv_cache_manager
            due = []
            self._prompt_only = []
            for req in requests:
                rid = req.py_request_id
                cache = m.kv_cache_map.get(rid)
                if cache is None or not cache.is_active or getattr(req, "is_dummy", False):
                    continue
                P = int(req.py_prompt_len)
                self._first_len = getattr(self, "_first_len", {})
                replay = rid in self._first_len
                if not replay:
                    self._first_len[rid] = P
                if replay:
                    # After reset_for_recompute() the engine has folded the generated tokens into the prompt.
                    # Record every candidate for the original boundary so we can check which survive the pause.
                    B = self._first_len[rid]
                    eng = {f: _int_attr(req, f) for f in ("orig_prompt_len", "py_orig_prompt_len", "prompt_len")}
                    rec = dict(rid=rid, replay_len=P, first_len=B, **eng)
                    REPLAY_LOG.append(rec)
                    print(f"[DIGM] replay of request {rid}: replay length {P}, first-prefill length {B}, "
                          + ", ".join(f"{k} {v}" for k, v in eng.items()) + f", policy {REPLAY_POLICY}", flush=True)
                    if REPLAY_POLICY == "skip" or (REPLAY_POLICY == "prompt" and B <= self.budget):
                        EVICT_LOG.append((rid, P, P, False, True))
                        continue
                if IDENTITY and P != self.budget:
                    raise RuntimeError(f"[DIGM] identity run needs budget == prompt length, got {self.budget} vs {P}")
                if P < self.budget:            # nothing to evict
                    EVICT_LOG.append((rid, P, P, False, replay))
                    continue
                tail = int(cache.capacity) - P
                _trace("prefill end, before compaction", req, cache, kv_stored=P)
                if not 0 <= tail <= self._tail_cap:
                    raise RuntimeError(f"[DIGM] unexpected tail {tail} (capacity {cache.capacity}, prompt {P})")
                if replay and REPLAY_POLICY == "prompt":
                    self._prompt_only.append((req, cache, P, tail, self._first_len[rid]))
                    continue
                due.append((req, cache, P, tail, replay))
            if self._prompt_only:
                self._compact_prompt_only()
            if not due:
                return
            torch.cuda.synchronize()            # prototype: keep ordering trivially safe
            offs, total = [0], 0
            for i, (req, cache, P, tail, is_replay) in enumerate(due):
                self._kept[i] = digm_keep_indices(self._layer_keys(req.py_request_id, P), self.budget)
                if not is_replay:
                    self._first_keep = getattr(self, "_first_keep", {})
                    self._first_keep[req.py_request_id] = self._kept[i].cpu()
                self._src_len[i] = P
                total += self.budget + tail
                offs.append(total)
            offs += [total] * (self._cap - len(due))
            self._move_off.copy_(torch.tensor(offs, dtype=torch.int32))
            self._src_len[len(due):] = 0
            ids = [d[0].py_request_id for d in due]
            m.index_mapper.gather_k_block_offsets(m.host_kv_cache_block_offsets, self._bo_host, ids,
                                                  self._bo_host.shape[-1])
            stream = torch.cuda.current_stream(self._bo_dev.device)
            copy_batch_block_offsets_to_device(self._bo_host, self._bo_dev, self._ident[:len(ids)],
                                               m.index_scales, m.kv_offset, stream.cuda_stream)
            compact(self._params, len(due))
            torch.cuda.synchronize()
            for req, cache, P, tail, replay in due:
                if int(cache.history_length) > self.budget + tail:
                    raise RuntimeError(f"[DIGM] history {cache.history_length} > new capacity {self.budget + tail}")
                if not cache.resize(self.budget + tail, None):
                    raise RuntimeError(f"[DIGM] resize failed for request {req.py_request_id}")
                req.py_num_compressed_tokens += P - self.budget
                EVICT_LOG.append((req.py_request_id, P, self.budget, True, replay))
                self.rounds += 1
                _trace("after compaction + resize", req, cache, kv_stored=self.budget)
                print(f"[DIGM] request {req.py_request_id}: prompt {P} -> kept {self.budget} "
                      f"(+{tail} tail), freed {P - self.budget} tokens", flush=True)

        def _compact_prompt_only(self):
            """Replay under the "prompt" policy (option (b)). After reset_for_recompute() the replayed prefill is
            [original prompt 0..B) + [tokens generated before the pause B..P). Only [0, B) is eligible: DIGM keeps
            `budget` of it, and everything from B on is kept as the framework's protected tail (the compaction
            kernel copies [valid_len, valid_len + tail) after the kept ordinals). So the keep count stays the
            fixed budget and no per-length kernel variant is needed. One launch per replaying request."""
            m = self.kv_cache_manager
            if not hasattr(self, "_po_params"):
                dev = self._bo_dev.device
                self._po_tail_cap = MAX_SEQ + self._tail_cap
                self._po_kept = torch.zeros((1, self.budget), dtype=torch.int32, device=dev)
                self._po_src = torch.zeros(1, dtype=torch.int32, device=dev)
                self._po_dst = torch.zeros(1, dtype=torch.int32, device=dev)
                self._po_off = torch.zeros(2, dtype=torch.int32, device=dev)
                self._po_params = (build_compaction_params(
                    self._layout, block_offsets=self._bo_dev, kept_ordinals=self._po_kept,
                    source_lengths=self._po_src, dense_destination_bases=self._po_dst,
                    dense_move_offsets=self._po_off, protected_tail_capacity=self._po_tail_cap),)
            torch.cuda.synchronize()
            for req, cache, P, tail, B in self._prompt_only:
                rid = req.py_request_id
                moved_tail = int(cache.capacity) - B           # generated tokens + the engine's own tail slot(s)
                if moved_tail > self._po_tail_cap:
                    raise RuntimeError(f"[DIGM] replay tail {moved_tail} > prompt-policy tail cap {self._po_tail_cap}")
                sel = digm_keep_indices(self._layer_keys(rid, B), self.budget)
                prev = getattr(self, "_first_keep", {}).get(rid)
                overlap = (len(set(sel.cpu().tolist()) & set(prev.tolist())) / len(prev)) if prev is not None else None
                for rec in reversed(REPLAY_LOG):
                    if rec["rid"] == rid:
                        rec["keep_overlap"] = overlap
                        break
                self._po_kept[0] = sel
                self._po_src[0] = B
                self._po_off.copy_(torch.tensor([0, self.budget + moved_tail], dtype=torch.int32))
                m.index_mapper.gather_k_block_offsets(m.host_kv_cache_block_offsets, self._bo_host, [rid],
                                                      self._bo_host.shape[-1])
                stream = torch.cuda.current_stream(self._bo_dev.device)
                copy_batch_block_offsets_to_device(self._bo_host, self._bo_dev, self._ident[:1],
                                                   m.index_scales, m.kv_offset, stream.cuda_stream)
                compact(self._po_params, 1)
                torch.cuda.synchronize()
                new_cap = self.budget + moved_tail
                if int(cache.history_length) > new_cap:
                    raise RuntimeError(f"[DIGM] history {cache.history_length} > new capacity {new_cap}")
                if not cache.resize(new_cap, None):
                    raise RuntimeError(f"[DIGM] resize failed for request {rid}")
                req.py_num_compressed_tokens += B - self.budget
                EVICT_LOG.append((rid, P, self.budget + (P - B), True, True))
                self.rounds += 1
                ov = "n/a" if overlap is None else f"{overlap:.1%}"
                print(f"[DIGM] replay of request {rid} (prompt policy): {P} -> kept {self.budget + P - B} = "
                      f"{self.budget} of the original {B}-token prompt + {P - B} generated; "
                      f"keep-set overlap with first prefill {ov}", flush=True)

        def on_generation_step_begin(self, scheduled_batch, **kwargs):
            if not TRACE:
                return
            self._steps = getattr(self, "_steps", {})
            for req in scheduled_batch.generation_requests:
                k = self._steps.get(req.py_request_id, 0)
                if k < 2:
                    cache = self.kv_cache_manager.kv_cache_map.get(req.py_request_id)
                    n, c = _ntok(req), int(req.py_num_compressed_tokens)
                    _trace(f"decode step {k + 1} begin (after prepare)", req, cache,
                           new_token_rope_pos=n - 1, new_token_physical_slot=n - 1 - c)

        def on_generation_step_end(self, scheduled_batch, **kwargs):
            if not TRACE:
                return
            self._steps = getattr(self, "_steps", {})
            for req in scheduled_batch.generation_requests:
                k = self._steps.get(req.py_request_id, 0)
                if k < 2:
                    cache = self.kv_cache_manager.kv_cache_map.get(req.py_request_id)
                    n, c = _ntok(req), int(req.py_num_compressed_tokens)
                    # the token sampled this step is already appended; its KV is written next step
                    _trace(f"decode step {k + 1} end", req, cache, kv_stored=n - 1 - c)
                self._steps[req.py_request_id] = k + 1

    # KVCM V2's history_length is monotonic and must stay <= capacity. The context update sets it to
    # the prompt length, which blocks shrinking the cache below the prompt (TriAttention never needs to:
    # it only evicts decode tokens). For DIGM-bound managers we leave history at 0 during prefill;
    # with block reuse off and dense attention, history is only a marker (SWA dropping / reuse commit).
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    orig_hist = KVCacheManagerV2._resize_context_history

    def _resize_context_history(self, req, kv_cache, history_length):
        held = HISTORY_FIX and getattr(self, "_digm_hold_history", False)
        if getattr(self, "_digm_hold_history", False):
            _trace("prefill chunk end (KVCM update)", req, kv_cache, chunk_end_pos=history_length,
                   history_update="held at 0 (workaround)" if held else f"set to {history_length} (stock)")
        if held:
            return
        return orig_hist(self, req, kv_cache, history_length)

    KVCacheManagerV2._resize_context_history = _resize_context_history

    original = U.create_kv_cache_compression_manager

    def factory(config, *, model_engine, kv_cache_config, estimating_kv_cache=False):
        if config is not None and getattr(config, "calibration_path", None) == DIGM_TAG:
            return DIGMCompressionManager(config,
                                          pretrained_config=model_engine.model.model_config.pretrained_config)
        return original(config, model_engine=model_engine, kv_cache_config=kv_cache_config,
                        estimating_kv_cache=estimating_kv_cache)

    U.create_kv_cache_compression_manager = factory


def make_llm(budget=None, **overrides):
    from tensorrt_llm import LLM
    from tensorrt_llm.llmapi import KvCacheConfig, TriAttentionKvCacheCompressionConfig
    kw = dict(model=MODEL, backend="pytorch", max_seq_len=MAX_SEQ, max_num_tokens=MAX_SEQ, max_batch_size=4,
              disable_overlap_scheduler=True,
              kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True, enable_block_reuse=False,
                                            free_gpu_memory_fraction=MEM_FRAC))
    kw.update(overrides)
    if budget is not None:
        kw["kv_cache_compression_config"] = TriAttentionKvCacheCompressionConfig(
            budget=budget, beta=1 << 20, calibration_path=DIGM_TAG)
    return LLM(**kw)


def passkey_prompt(n_filler: int, key: str = "68271"):
    filler = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
    half = n_filler // 2
    return (f"There is a pass key hidden inside a lot of irrelevant text. Find it and memorize it.\n"
            f"{filler * half}The pass key is {key}. Remember it. {key} is the pass key.\n"
            f"{filler * (n_filler - half)}What is the pass key? The pass key is"), key


def main():
    from transformers import AutoTokenizer
    from tensorrt_llm import SamplingParams
    mode = sys.argv[1] if len(sys.argv) > 1 else "identity"
    tok = AutoTokenizer.from_pretrained(MODEL)
    sp = SamplingParams(max_tokens=24, temperature=0.0)
    install_digm()

    if mode == "identity":
        global IDENTITY
        IDENTITY = True
        prompt, _ = passkey_prompt(20)
        P = len(tok(prompt)["input_ids"])
        print(f"[DIGM] identity test, prompt {P} tokens", flush=True)
        base = make_llm()
        ref = base.generate([prompt], sp)[0].outputs[0].text
        base.shutdown(); del base; torch.cuda.empty_cache()
        dg = make_llm(budget=P)                     # keep all P tokens: compaction runs but moves nothing
        out = dg.generate([prompt], sp)[0].outputs[0].text
        dg.shutdown()
        print(f"\nbaseline: {ref!r}\nDIGM-id : {out!r}\nIDENTITY {'PASS' if out == ref else 'FAIL'}")
    elif mode == "evict":
        frac = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
        prompt, key = passkey_prompt(120)
        P = len(tok(prompt)["input_ids"])
        budget = max(int(P * frac), 64)
        print(f"[DIGM] evict test, prompt {P} tokens, keep {budget} ({frac:.0%})", flush=True)
        dg = make_llm(budget=budget)
        t = time.time()
        out = dg.generate([prompt], sp)[0].outputs[0].text
        dg.shutdown()
        print(f"\nanswer: {out!r}  ({time.time() - t:.1f}s)\nPASSKEY {'FOUND' if key in out else 'MISSED'}")
    elif mode == "trace":
        # Worked example for the history_length discussion: chunked prefill (512-token chunks), keep 25%,
        # then two decode steps. Run with DIGM_HISTORY_FIX=0 to see the stock behaviour fail.
        global TRACE
        TRACE = True
        prompt, key = passkey_prompt(60)
        P = len(tok(prompt)["input_ids"])
        budget = (P // 4) // 32 * 32
        print(f"[TRACE] prompt {P} tokens, budget {budget}, chunked prefill 512, 32-token pages, "
              f"history fix {'ON' if HISTORY_FIX else 'OFF (stock KVCM)'}", flush=True)
        dg = make_llm(budget=budget, enable_chunked_prefill=True, max_num_tokens=512)
        try:
            out = dg.generate([prompt], SamplingParams(max_tokens=3, temperature=0.0))[0].outputs[0].text
            print(f"[TRACE] output: {out!r}")
        except Exception as e:
            print(f"[TRACE] FAILED: {type(e).__name__}: {e}")
        dg.shutdown()
    else:
        sys.exit("usage: digm_trtllm_proto.py identity | evict [frac] | trace")


if __name__ == "__main__":
    main()
