# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Sai Jathin Bhupalam and Naveen N C
"""DIGM-Q for Hugging Face transformers models, as kvpress presses.

DIGM-Q scores the prompt with the attention of its last `window` queries at ONE middle layer (two layers for
DIGMQ2Press), smooths the score with a max-pool, averages it over chunks of `chunk` tokens, pins `n_sink` sink tokens
and a `recent_frac` share of the budget for the most recent tokens, and keeps the top-scoring chunks. The same keep set
is shared by every head and every layer, so the cost of choosing is one (or two) layers' window attention, not all of
them.

  DIGMQPress   kvpress-native: layers before the scoring layer still choose for themselves during prefill.
  DIGMQ1Press  engine semantics (what the TensorRT-LLM integration does): one layer chooses for ALL layers.
  DIGMQ2Press  two scoring layers averaged (z-scores), one shared keep set; helped on speech models.

Usage (needs kvpress: `pip install kvpress && pip install --no-deps digm-vllm`):

    from kvpress import KVPressTextGenerationPipeline   # or the "kv-press-text-generation" pipeline
    from digm.kvpress_presses import DIGMQ1Press
    n = model.config.num_hidden_layers
    press = DIGMQ1Press(compression_ratio=0.75, score_layer=n // 2)          # keep 25% of the prompt cache
    with press(model):
        out = model(input_ids=prompt_ids, past_key_values=cache)            # compressed during prefill

Research code. Results and their limits: trtllm/README.md, experiments/voice, experiments/diagnosis.
"""
from dataclasses import dataclass

import torch.nn.functional as F
from kvpress import ScorerPress, SnapKVPress

__all__ = ["DIGMQPress", "DIGMQ1Press", "DIGMQ2Press", "patch_kvpress_cache_position"]


def patch_kvpress_cache_position():
    """Newer transformers (about 5.1+) no longer pass `cache_position` to attention layers, which kvpress uses to tell
    prefill from decoding. This rebuilds it from the cache length (prefill: the cache holds exactly this call's tokens).
    Call once before using any press if your kvpress/transformers pair needs it; harmless otherwise."""
    import torch
    from kvpress.presses.base_press import BasePress
    if getattr(BasePress.forward_hook, "_digm_patched", False):
        return
    orig = BasePress.forward_hook

    def forward_hook(self, module, input, kwargs, output):
        if kwargs.get("cache_position") is None:
            kwargs = dict(kwargs)
            hs = kwargs.get("hidden_states", input[0] if input else None)
            q = hs.shape[1]
            cache = kwargs.get("past_key_values")
            n = cache.get_seq_length(module.layer_idx) if cache is not None else q
            kwargs["cache_position"] = torch.arange(n - q, n, device=hs.device)
        return orig(self, module, input, kwargs, output)

    forward_hook._digm_patched = True
    BasePress.forward_hook = forward_hook


def _z(x):
    return (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-6)


@dataclass
class DIGMQPress(ScorerPress):
    compression_ratio: float = 0.0
    score_layer: int = 7
    mix: str = "query"         # query (DIGM-Q) | norm (key-norm DIGM, question-agnostic) | both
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
