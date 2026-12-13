# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Sai Jathin Bhupalam and Naveen N C
"""DEV ablation (seed 1): can DIGM close the gap to ChunkKV when the question is inside the compressed prompt?

Everything runs with the question IN prefill (the TRT-LLM use case). All variants score at ONE layer and share that
score across heads and deeper layers (cheap), unlike SnapKV/ChunkKV, which score every layer.

Variants:
  mix=norm   : current DIGM (key norm only, question-agnostic)
  mix=query  : attention from the last `window` prompt queries at the same single layer (question-aware)
  mix=both   : z(norm score) + z(query score)
  chunk      : 8 or 20 tokens per kept/dropped unit
  layer      : num_layers/4 or num_layers/2
Baselines on the same prompts: full cache, SnapKV, ChunkKV(SnapKV, 20).

  python digm_ablate_q.py --model Qwen/Qwen3-0.6B
  python digm_ablate_q.py --model Qwen/Qwen3-1.7B
"""
import argparse
import itertools
import os
import sys
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import digm_tasks  # noqa: E402
import kvpress  # noqa: E402
from digm_kvpress_compare import answer, make_press  # noqa: E402
from kvpress import ScorerPress, SnapKVPress  # noqa: E402


def _z(x):
    return (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-6)


@dataclass
class DIGMQPress(ScorerPress):
    compression_ratio: float = 0.0
    score_layer: int = 7
    mix: str = "norm"          # norm | query | both
    chunk: int = 8
    recent_frac: float = 0.25
    window: int = 64
    n_sink: int = 4
    pool: int = 5

    def _sc(self, module, hidden_states, keys, kwargs):
        b, _, L, _ = keys.shape
        parts = []
        if self.mix in ("norm", "both"):
            n = keys.float().norm(dim=-1).mean(dim=1, keepdim=True)                 # [b,1,L]
            parts.append(_z(-n))
        if self.mix in ("query", "both"):
            w = min(self.window, L - 1)
            a = SnapKVPress.compute_window_attention(module, hidden_states, keys, w, kwargs["position_embeddings"])
            q = a.float().mean(dim=-2).mean(dim=1, keepdim=True)                     # [b,1,L-w]
            q = F.pad(q, (0, w), value=0.0)                                          # window tokens: pinned as recent anyway
            parts.append(_z(q))
        s = sum(parts)
        s = F.max_pool1d(s.reshape(b, 1, L), self.pool, 1, self.pool // 2).reshape(b, 1, L)
        if self.chunk > 1:
            pad = (-L) % self.chunk
            c = F.pad(s, (0, pad), value=0.0).reshape(b, 1, -1, self.chunk).mean(-1)
            s = c.repeat_interleave(self.chunk, dim=-1)[..., :L]
        return s

    def score(self, module, hidden_states, keys, values, attentions, kwargs):
        layer = getattr(module, "layer_idx", 0)
        if layer <= self.score_layer or getattr(self, "_shared", None) is None:
            s = self._sc(module, hidden_states, keys, kwargs)
            if layer == self.score_layer:
                self._shared = s
        else:
            s = self._shared
        s = s.clone()
        seq = s.shape[-1]
        n_keep = max(int(seq * (1 - self.compression_ratio)), 1)
        s[..., : self.n_sink] = float("inf")
        if self.recent_frac > 0:
            s[..., -max(int(n_keep * self.recent_frac), 1):] = float("inf")
        return s.expand(-1, keys.shape[1], -1)



@dataclass
class DIGMQ1Press(DIGMQPress):
    """DIGM-Q exactly as the TensorRT-LLM version runs it: ONE layer chooses for ALL layers.

    DIGMQPress (above) compresses during prefill, layer by layer, so layers before `score_layer` cannot wait for
    the scoring layer and pick their own tokens. In the engine, compression happens after prefill, so the single
    scoring layer decides the keep set for every layer. This press reproduces that inside kvpress:
      - layers before score_layer: left untouched during prefill (full prefill attention, as in the engine)
      - score_layer: window attention from its last `window` queries -> one keep set, shared by all heads
      - later layers: pruned with that keep set as they finish
      - after the last layer: the earlier layers' cache entries are pruned with the same keep set
    Prefill attention is therefore over the full prompt in every layer, and the cache that decoding sees is the
    one the engine would leave.
    """
    mix: str = "query"

    def _keep_idx(self, module, hidden_states, keys, kwargs):
        s = self._sc(module, hidden_states, keys, kwargs)[:, 0]                       # [b, L]
        seq = s.shape[-1]
        n_keep = max(int(seq * (1 - self.compression_ratio)), 1)
        s = s.clone()
        s[..., : self.n_sink] = float("inf")
        if self.recent_frac > 0:
            s[..., -max(int(n_keep * self.recent_frac), 1):] = float("inf")
        return s.topk(n_keep, dim=-1).indices.sort(dim=-1).values                     # [b, n_keep]

    @staticmethod
    def _take(x, idx):
        return x.gather(2, idx[:, None, :, None].expand(-1, x.shape[1], -1, x.shape[3]))

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        if self.compression_ratio == 0:
            return keys, values
        layer = module.layer_idx
        n_layers = module.config.num_hidden_layers
        if layer < self.score_layer:
            return keys, values
        if layer == self.score_layer:
            self._idx = self._keep_idx(module, hidden_states, keys, kwargs)
        idx = self._idx
        keys, values = self._take(keys, idx), self._take(values, idx)
        if layer == n_layers - 1:
            cache = kwargs["past_key_values"]
            for i in range(self.score_layer):
                cl = cache.layers[i]
                cl.keys, cl.values = self._take(cl.keys, idx), self._take(cl.values, idx)
            self.last_keep = idx                                                      # for tests / inspection
            self._idx = None
        return keys, values


@dataclass
class DIGMQ2Press(DIGMQ1Press):
    """Two-layer DIGM-Q: z-scored window-attention scores of `first_layer` and `score_layer` are averaged, the keep set
    is chosen at `score_layer` and applied to every layer. Still ONE shared keep set; scoring cost ~2x DIGM-Q.
    Found on the audio needle test (Ultravox 1B): layers at 3/8 and 5/8 depth + 10% recent matched SnapKV at 25%."""
    first_layer: int = 4

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        if self.compression_ratio == 0:
            return keys, values
        layer, n_layers = module.layer_idx, module.config.num_hidden_layers
        if layer == self.first_layer:
            self._s_first = self._sc(module, hidden_states, keys, kwargs)[:, 0]
        if layer < self.score_layer:
            return keys, values
        if layer == self.score_layer:
            s = (self._sc(module, hidden_states, keys, kwargs)[:, 0] + self._s_first) / 2
            n_keep = max(int(s.shape[-1] * (1 - self.compression_ratio)), 1)
            s[..., : self.n_sink] = float("inf")
            if self.recent_frac > 0:
                s[..., -max(int(n_keep * self.recent_frac), 1):] = float("inf")
            self._idx = s.topk(n_keep, dim=-1).indices.sort(dim=-1).values
        idx = self._idx
        keys, values = self._take(keys, idx), self._take(values, idx)
        if layer == n_layers - 1:
            cache = kwargs["past_key_values"]
            for i in range(self.score_layer):
                cl = cache.layers[i]
                cl.keys, cl.values = self._take(cl.keys, idx), self._take(cl.values, idx)
            self._idx, self._s_first = None, None
        return keys, values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--lengths", default="2000,4000")
    ap.add_argument("--depths", type=int, default=10)
    ap.add_argument("--keep", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=1, help="DEV seed; the reported test set is seed 0")
    a = ap.parse_args()
    if a.seed == 0:
        sys.exit("seed 0 is the test set; ablate on a different seed")
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    nl = model.config.num_hidden_layers
    cases = digm_tasks.make_cases(tok, "mk", [int(x) for x in a.lengths.split(",")],
                                  digm_tasks.depth_grid(a.depths), seed=a.seed)
    cr = round(1 - a.keep, 4)
    print(f"DEV ablation, question IN prefill: {a.model} ({nl} layers), mk, seed {a.seed}, keep {a.keep}, "
          f"{len(cases)} prompts\n")
    print(f"{'config':46s}{'acc':>8s}{'sec':>7s}", flush=True)

    def row(label, press):
        t = time.time()
        hits = sum(int(c["answer"] in answer(model, tok, c, press, question_in_prefill=True)[0]) for c in cases)
        print(f"{label:46s}{f'{hits}/{len(cases)}':>8s}{time.time() - t:>7.0f}", flush=True)

    row("full cache", None)
    row("snapkv (all layers)", make_press("snapkv", cr))
    row("chunkkv (snapkv all layers, chunk 20)", make_press("chunkkv", cr))
    print("-" * 61)
    for layer, mix, chunk in itertools.product([nl // 4, nl // 2], ["norm", "query", "both"], [8, 20]):
        tag = " (current DIGM)" if (layer, mix, chunk) == (nl // 4, "norm", 8) else ""
        row(f"L{layer} {mix:5s} chunk{chunk:<3d}{tag}",
            DIGMQPress(compression_ratio=cr, score_layer=layer, mix=mix, chunk=chunk))
    print("\nAll DIGM rows: one scoring layer, recent share 0.25, 4 sinks, query window 64.")


if __name__ == "__main__":
    main()
