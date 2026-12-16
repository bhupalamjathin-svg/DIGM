"""DIGMvLLM: real KV eviction inside a running vLLM engine (V1 engine, in-process, single GPU).

After a request's prompt is prefilled, `evict(rid, keep, n)`:
  1. compacts the kept K/V into the first k slots of the request's own blocks (every layer),
  2. scheduler: the request now holds k computed tokens; its tail blocks go back to vLLM's pool
     (through vLLM's evict_token_range_for_request when available, PR #53871),
  3. worker: token counts, prefill/prompt lengths and block-table length move to k,
  4. RoPE: tokens computed from now on keep their ORIGINAL positions via a per-request offset.
On preemption, the original prompt is put back so vLLM recomputes it correctly ("restore").

Tested with vLLM 0.30.0, 0.33.0 and the PR #53871 branch. It touches vLLM internals, so
untested versions may break. Create the LLM with enable_prefix_caching=False and
VLLM_ENABLE_V1_MULTIPROCESSING=0.
"""
from dataclasses import replace

import torch

from .config import DIGMConfig
from .compaction import slots_of, compact
from .selection import perhead_scores as _perhead_scores, select_keep as _select_keep


def relax_kv_memory_check():
    """Allow max_model_len larger than the KV pool (for eviction during chunked prefill).
    Call BEFORE creating the LLM."""
    try:                                                 # vLLM >= 0.33 moved this check to kv_cache_planning
        import vllm.v1.core.kv_cache_planning as kvu
        kvu._check_enough_kv_cache_memory
    except (ImportError, AttributeError):                # vLLM 0.30
        import vllm.v1.core.kv_cache_utils as kvu
    orig = kvu._check_enough_kv_cache_memory

    def relaxed(available_memory, get_needed_memory, max_model_len, estimate_max_model_len):
        if available_memory <= 0:
            return orig(available_memory, get_needed_memory, max_model_len, estimate_max_model_len)
    kvu._check_enough_kv_cache_memory = relaxed


class DIGMvLLM:
    def __init__(self, llm, cfg: DIGMConfig, num_kv_heads: int, head_dim: int):
        self.cfg, self.llm = cfg, llm
        self.engine = llm.llm_engine
        core = self.engine.engine_core.engine_core
        self.core = core
        self.runner = core.model_executor.driver_worker.worker.model_runner
        self.sched = core.scheduler
        self.kvm = self.sched.kv_cache_manager
        if getattr(self.kvm, "enable_caching", False):
            # Compaction changes which tokens a request's blocks hold, but the request keeps its original block
            # hashes. With prefix caching on, a later block could be cached under an earlier position's hash and
            # be reused by an unrelated prompt (see vLLM PR #53871 review). Refuse instead of risking wrong reuse.
            raise ValueError("DIGM evicts tokens from live requests and needs enable_prefix_caching=False; "
                             "create the LLM with digm.runner.make_llm(...) or pass enable_prefix_caching=False.")
        self.mgr = self.kvm.coordinator.single_type_managers[0]
        self.pool = self.kvm.block_pool
        self.kv = self.runner.kv_caches
        self.L, self.H, self.D = len(self.kv), num_kv_heads, head_dim
        shp = tuple(self.kv[0].shape)
        assert len(shp) == 4 and shp[1] == self.H and shp[-1] == 2 * self.D, f"unexpected KV layout {shp}"
        self.BS = shp[2]
        self.dev = self.kv[0].device
        self.use_evict_api = cfg.use_evict_api and hasattr(self.kvm, "evict_token_range_for_request")
        self.evicted = {}            # request_id -> {"orig", "idx", "preempts", "needs"}
        self._install_offset()
        self._install_preempt_restore()

    # ---------------- RoPE: per-request position offset, applied after slot mapping ----------------
    def _install_offset(self):
        self.offset = torch.zeros(self.runner.req_states.max_num_reqs, dtype=torch.int64, device=self.dev)
        orig, offset = self.runner.prepare_attn, self.offset

        def prepare_attn_with_offset(input_batch):
            out = orig(input_batch)                                   # slots + lengths use compact indices
            nr = input_batch.num_reqs
            qsl = input_batch.query_start_loc[: nr + 1].long()
            qlen = qsl[1:] - qsl[:-1]
            tok_req = torch.repeat_interleave(input_batch.idx_mapping[:nr].long(), qlen)
            input_batch.positions[: tok_req.numel()] += offset[tok_req]   # RoPE sees original positions
            return out
        self.runner.prepare_attn = prepare_attn_with_offset

    # ---------------- preemption: vLLM recomputes a preempted request from its token ids ----------------
    def _install_preempt_restore(self):
        orig = self.sched._preempt_request

        def preempt_with_restore(request, timestamp, *a, **kw):
            st = self.evicted.get(request.request_id)
            if st is not None:
                st["preempts"] += 1
                if st["idx"] is not None:
                    self.offset[st["idx"]] = 0                        # worker slot released; new slot starts at 0
                    st["idx"] = None
                if self.cfg.preempt_mode == "restore":
                    outs = list(request._output_token_ids)
                    request._all_token_ids[:] = list(st["orig"]) + outs
                    request.prompt_token_ids = list(st["orig"])
                    request.num_prompt_tokens = len(st["orig"])
                    st["needs"] = True                                # evict again after the re-prefill
            return orig(request, timestamp, *a, **kw)
        self.sched._preempt_request = preempt_with_restore

    # ---------------- helpers ----------------
    def find_rid(self, tag):
        return next((r for r in self.sched.requests if tag in str(r)), None)

    def block_ids(self, rid):
        return list(self.kvm.get_block_ids(rid)[0])

    def ctx_kv_fn(self, rid, n_ctx):
        """layer -> (n_ctx, H, 2D) K/V of the request's first n_ctx tokens."""
        b, o = slots_of(self.block_ids(rid), torch.arange(n_ctx, device=self.dev), self.BS, self.dev)
        return lambda l: self.kv[l][b, :, o, :]

    def select_keep(self, rid, n_ctx, n):
        return _select_keep(self.cfg, self.ctx_kv_fn(rid, n_ctx), n_ctx, n, self.L, self.H, self.D, self.dev)

    def scores(self, rid, n_ctx):
        """(L, H, n_ctx) per-head scores of a request's first n_ctx tokens, stored in half precision like the
        paper script (only for sel="head:<kind>")."""
        S = _perhead_scores(self.cfg, self.ctx_kv_fn(rid, n_ctx), self.L, self.D)
        return S if self.cfg.head_sinks else S.half()

    def release(self, rid):
        """Call when a request finishes: its worker slot's offset goes back to 0."""
        st = self.evicted.get(rid)
        if st is not None and st["idx"] is not None:
            self.offset[st["idx"]] = 0
            st["idx"] = None

    def free_tail_blocks(self, rid, keep_nb):
        """Free a live request's blocks from index keep_nb on. Returns blocks returned to the pool."""
        blocks = self.mgr.req_to_blocks[rid]
        before = self.pool.get_num_free_blocks()
        if self.use_evict_api:
            a, _, _ = self.kvm.evict_token_range_for_request(rid, keep_nb * self.BS, len(blocks) * self.BS)
            assert a == keep_nb * self.BS, (a, keep_nb * self.BS)
        else:
            tail = blocks[keep_nb:]; del blocks[keep_nb:]
            if rid in self.mgr.num_cached_block:
                self.mgr.num_cached_block[rid] = min(self.mgr.num_cached_block[rid], keep_nb)
            self.pool.free_blocks(reversed(tail))
        return self.pool.get_num_free_blocks() - before

    # ---------------- eviction after prefill ----------------
    @torch.no_grad()
    def evict(self, rid, keep, n, use_offset=True):
        """keep = prompt positions to keep (1-D shared set, or (L, H, k) composite). Outputs whose KV is
        already computed (e.g. replayed after a preemption) are always kept."""
        req = self.sched.requests[rid]
        comp = int(req.num_computed_tokens)
        if comp > n:                                                  # keep already-computed outputs, in order
            extra = torch.arange(n, comp, device=self.dev)
            keep = torch.cat([keep, extra]) if keep.dim() == 1 else \
                torch.cat([keep, extra.view(1, 1, -1).expand(keep.shape[0], keep.shape[1], -1)], dim=-1)
        k = int(keep.shape[-1])
        kp = k - max(comp - n, 0)                                     # kept PROMPT tokens
        block_ids = self.block_ids(rid)
        if rid not in self.evicted:
            self.evicted[rid] = {"orig": list(req.prompt_token_ids), "idx": None, "preempts": 0, "needs": False}
        # 1) KV compaction in every layer
        pos0 = compact(self.kv, block_ids, keep, self.BS, self.H, self.dev)
        d = comp - k
        keep_nb = -(-k // self.BS)
        # 2) scheduler: prompt = kept prompt tokens, outputs unchanged, tail blocks freed
        kept_ids = [req._all_token_ids[i] for i in pos0[:kp].tolist()]
        outs = list(req._output_token_ids)
        req._all_token_ids[:] = kept_ids + outs
        if req.prompt_token_ids is not None:
            req.prompt_token_ids = list(kept_ids)                     # rebind: never mutate the caller's list
        req.num_prompt_tokens = kp
        req.num_computed_tokens = comp - d
        freed = self.free_tail_blocks(rid, keep_nb)
        # 3) worker state: every counter shifts by -d
        rs = self.runner.req_states
        idx = rs.req_id_to_index[rid]
        if comp == n:                                                 # first eviction
            rs.num_computed_tokens.gpu[idx] = k
            rs.num_computed_tokens_np[idx] = k
            rs.num_computed_prefill_tokens[idx] = k
            rs.prefill_len.np[idx] = k
        else:                                                         # re-eviction after a restored preemption
            rs.num_computed_tokens.gpu[idx] -= d
            rs.num_computed_tokens_np[idx] -= d
            rs.num_computed_prefill_tokens[idx] -= d
            rs.prefill_len.np[idx] -= d
        rs.prefill_len.copy_to_uva()
        rs.prompt_len.np[idx] = kp; rs.prompt_len.copy_to_uva()
        rs.total_len.gpu[idx] -= d
        rs.max_seq_len[idx] -= d
        row = rs.all_token_ids.gpu[idx]
        row[:kp] = torch.as_tensor(kept_ids, dtype=row.dtype, device=row.device)
        if outs:
            row[kp:kp + len(outs)] = torch.as_tensor(outs, dtype=row.dtype, device=row.device)
        bt = self.runner.block_tables
        bt.num_blocks.np[0, idx] = keep_nb; bt.num_blocks.copy_to_uva()
        # 4) RoPE offset for every token computed from now on (original position = slot + offset)
        self.offset[idx] = (n - kp) if use_offset else 0
        self.evicted[rid]["idx"] = idx; self.evicted[rid]["needs"] = False
        return {"n": n, "k": k, "freed_blocks": freed, "freed_tokens": freed * self.BS, "idx": idx}

    # ---------------- eviction during chunked prefill ----------------
    @torch.no_grad()
    def evict_mid(self, rid, keep):
        """keep = positions among the tokens computed so far (all context). The not-yet-computed rest of the
        prompt stays; positions of everything after keep shift by d (offset += d). Returns d."""
        req = self.sched.requests[rid]
        comp = int(req.num_computed_tokens)
        k = int(keep.shape[-1]); d = comp - k
        if d <= 0:
            return 0
        block_ids = self.block_ids(rid)
        if rid not in self.evicted:
            self.evicted[rid] = {"orig": list(req.prompt_token_ids), "idx": None, "preempts": 0, "needs": False}
        pos0 = compact(self.kv, block_ids, keep, self.BS, self.H, self.dev)
        kept_ids = [req._all_token_ids[i] for i in pos0.tolist()]
        rest = list(req._all_token_ids[comp:])
        req._all_token_ids[:] = kept_ids + rest
        req.prompt_token_ids = kept_ids + rest
        req.num_prompt_tokens = len(kept_ids) + len(rest)
        req.num_computed_tokens = k
        keep_nb = -(-k // self.BS)
        self.free_tail_blocks(rid, keep_nb)
        rs = self.runner.req_states; idx = rs.req_id_to_index[rid]
        rs.num_computed_tokens.gpu[idx] = k
        rs.num_computed_tokens_np[idx] = k
        rs.num_computed_prefill_tokens[idx] = k
        rs.prefill_len.np[idx] -= d; rs.prefill_len.copy_to_uva()
        rs.prompt_len.np[idx] -= d; rs.prompt_len.copy_to_uva()
        rs.total_len.gpu[idx] -= d
        rs.max_seq_len[idx] -= d
        row = rs.all_token_ids.gpu[idx]
        row[:k + len(rest)] = torch.as_tensor(kept_ids + rest, dtype=row.dtype, device=row.device)
        bt = self.runner.block_tables
        bt.num_blocks.np[0, idx] = keep_nb; bt.num_blocks.copy_to_uva()
        self.offset[idx] += d
        self.evicted[rid]["idx"] = idx
        return d

    # ---------------- shrinking a running request (used by the governor) ----------------
    @torch.no_grad()
    def shrink(self, rid, m, new_kc, cache_scores=True):
        """Cut a RUNNING request's context from m["kc"] to new_kc kept tokens. Question tokens and generated
        tokens are kept, and positions stay original (the offset grows). With sel="head:<kind>" and
        cache_scores, the request is scored once and later shrinks reuse the scores (m["S"]).
        m needs n (prompt tokens), n_ctx and kc. Returns the number of blocks given back to vLLM."""
        req = self.sched.requests[rid]
        kc, q = m["kc"], m["n"] - m["n_ctx"]
        kp = kc + q
        if new_kc >= kc or int(req.num_computed_tokens) < kp:
            return 0
        idx = self.runner.req_states.req_id_to_index[rid]
        off_old = int(self.offset[idx])
        use_cache = cache_scores and self.cfg.sel.startswith("head:")
        S = m.get("S")
        if use_cache:
            if S is None or S.shape[-1] != kc:
                S = self.scores(rid, kc)
                m["scored"] = m.get("scored", 0) + 1
            keep_ctx = S.float().topk(new_kc, dim=-1).indices.sort(dim=-1).values     # (L, H, new_kc)
        else:
            cfg = replace(self.cfg, budget=new_kc)
            keep_ctx = _select_keep(cfg, self.ctx_kv_fn(rid, kc), kc, kc, self.L, self.H, self.D, self.dev)
        qpos = torch.arange(kc, kp, device=self.dev)
        keep = torch.cat([keep_ctx, qpos]) if keep_ctx.dim() == 1 else \
            torch.cat([keep_ctx, qpos.view(1, 1, -1).expand(keep_ctx.shape[0], keep_ctx.shape[1], -1)], dim=-1)
        free0 = self.pool.get_num_free_blocks()
        self.evict(rid, keep, kp)                    # sets offset = kp - kept; add what was removed before
        self.offset[self.runner.req_states.req_id_to_index[rid]] += off_old
        m["kc"] = int(keep.shape[-1]) - q
        if use_cache:
            m["S"] = torch.gather(S, -1, keep_ctx)  # scores follow their tokens into the new slots
        return self.pool.get_num_free_blocks() - free0
