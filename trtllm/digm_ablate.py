# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Sai Jathin Bhupalam and Naveen N C
"""DIGM design ablation on DEV prompts (seed 1). Never tune on the test prompts (seed 0).

Variants of the DIGM scoring rule, each measured by accuracy and by how much of the target needle it keeps:
  layer    : which layer's key norms score the tokens (kvpress: layers <= it score themselves, deeper layers share it)
  high     : keep HIGH-norm tokens instead of low-norm ones
  chunk    : average scores over fixed chunks of tokens so whole spans are kept or dropped together
  recent   : share of the kept budget pinned to the most recent tokens
Baselines on the same dev prompts: full cache, StreamingLLM, SnapKV, KeyDiff, ChunkKV(SnapKV).

  python digm_ablate.py                      # default grid, ~10-15 min on Qwen3-0.6B
  python digm_ablate.py --keep 0.5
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
from digm_kvpress_compare import answer  # noqa: E402
from digm_needle_retention import kept_masks, needle_spans  # noqa: E402
from kvpress import ScorerPress  # noqa: E402


@dataclass
class DIGMVariant(ScorerPress):
    compression_ratio: float = 0.0
    score_layer: int = 1
    keep_high: bool = False
    chunk: int = 1
    recent_frac: float = 0.5
    n_sink: int = 4
    pool: int = 5

    def _sc(self, keys):
        n = keys.float().norm(dim=-1).mean(dim=1, keepdim=True)                  # [b, 1, L]
        n = (n - n.mean(-1, keepdim=True)) / (n.std(-1, keepdim=True) + 1e-6)
        n = n if self.keep_high else -n
        b, h, L = n.shape
        s = F.max_pool1d(n.reshape(b * h, 1, L), self.pool, 1, self.pool // 2).reshape(b, h, L)
        if self.chunk > 1:                                                      # whole-chunk decisions
            pad = (-L) % self.chunk
            c = F.pad(s, (0, pad), value=0.0).reshape(b, h, -1, self.chunk).mean(-1)
            s = c.repeat_interleave(self.chunk, dim=-1)[..., :L]
        return s

    def score(self, module, hidden_states, keys, values, attentions, kwargs):
        layer = getattr(module, "layer_idx", 0)
        if layer <= self.score_layer or getattr(self, "_shared", None) is None:
            s = self._sc(keys)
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


def evaluate(model, tok, cases, press, retention=True):
    hits, tgt, hay, full = 0, [], [], 0
    for c in cases:
        text, _, _ = answer(model, tok, c, press)
        hits += int(c["answer"] in text)
        if retention and press is not None and isinstance(press, ScorerPress):
            enc = tok(c["context"], return_offsets_mapping=True, add_special_tokens=False, return_tensors="pt")
            kept = kept_masks(model, enc.input_ids.to(model.device), press).float().mean(dim=(0, 1)).cpu()
            offs = enc.offset_mapping[0]
            is_t = torch.zeros(kept.shape[0], dtype=torch.bool)
            for (i, j, target) in needle_spans(c):
                if target:
                    is_t |= (offs[:, 0] >= i) & (offs[:, 1] <= j)
            tgt.append(kept[is_t].mean().item())
            hay.append(kept[~is_t].mean().item())
            full += int(bool((kept[is_t] > 0.999).all()))
    n = len(cases)
    if not tgt:
        return hits, n, "", "", ""
    return hits, n, f"{sum(tgt) / n:.2f}", f"{sum(hay) / n:.2f}", f"{full}/{n}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--lengths", default="2000,4000")
    ap.add_argument("--depths", type=int, default=10)
    ap.add_argument("--keep", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=1, help="DEV seed; the reported test set is seed 0")
    ap.add_argument("--layers", default="")
    ap.add_argument("--chunks", default="1,8,16")
    ap.add_argument("--recents", default="0.5,0.25")
    a = ap.parse_args()
    if a.seed == 0:
        sys.exit("seed 0 is the test set; ablate on a different seed")
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    nl = model.config.num_hidden_layers
    layers = [int(x) for x in a.layers.split(",")] if a.layers else sorted({1, nl // 4, nl // 2, (3 * nl) // 4})
    lengths = [int(x) for x in a.lengths.split(",")]
    cases = digm_tasks.make_cases(tok, "mk", lengths, digm_tasks.depth_grid(a.depths), seed=a.seed)
    cr = round(1 - a.keep, 4)
    print(f"DEV ablation: {a.model}, mk, seed {a.seed}, lengths {lengths}, keep {a.keep}, {len(cases)} prompts\n")
    print(f"{'config':44s}{'acc':>8s}{'target':>8s}{'hay':>7s}{'whole':>8s}{'sec':>6s}", flush=True)

    def row(label, press, retention=True):
        t = time.time()
        h, n, tg, hy, fu = evaluate(model, tok, cases, press, retention)
        print(f"{label:44s}{f'{h}/{n}':>8s}{tg:>8s}{hy:>7s}{fu:>8s}{time.time() - t:>6.0f}", flush=True)

    row("full cache", None)
    row("streaming", kvpress.StreamingLLMPress(compression_ratio=cr))
    row("snapkv", kvpress.SnapKVPress(compression_ratio=cr))
    if hasattr(kvpress, "KeyDiffPress"):
        row("keydiff", kvpress.KeyDiffPress(compression_ratio=cr))
    if hasattr(kvpress, "ChunkKVPress"):
        row("chunkkv(snapkv, 20)", kvpress.ChunkKVPress(press=kvpress.SnapKVPress(compression_ratio=cr),
                                                        chunk_length=20), retention=False)
    print("-" * 81)
    for layer, high, chunk, recent in itertools.product(layers, [False, True],
                                                        [int(x) for x in a.chunks.split(",")],
                                                        [float(x) for x in a.recents.split(",")]):
        press = DIGMVariant(compression_ratio=cr, score_layer=layer, keep_high=high, chunk=chunk, recent_frac=recent)
        tag = " (current DIGM)" if (layer, high, chunk, recent) == (1, False, 1, 0.5) else ""
        row(f"digm L{layer} {'high' if high else 'low '} chunk{chunk:<3d} recent{recent:g}{tag}", press)
    print("\nacc = answer found; target = share of the target needle's tokens kept (avg over layers/heads);"
          "\nhay = share of other tokens kept; whole = prompts where every layer/head kept the full target needle.")


if __name__ == "__main__":
    main()
