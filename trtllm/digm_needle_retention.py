# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Sai Jathin Bhupalam and Naveen N C
"""Diagnostic: does each press KEEP the needle tokens, or keep them but the model still fails?

For mk prompts at one length, runs prefill with each press, records which tokens each layer/head keeps
(top-k of the press scores, same rule kvpress uses), and reports the fraction of tokens kept for:
  target   = the needle the question asks about
  others   = the 3 distractor needles
  hay      = everything else
Needs digm_kvpress_compare.py and digm_tasks.py in the same folder.
  python digm_needle_retention.py --length 2000 --keep 0.25
"""
import argparse
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import digm_tasks  # noqa: E402
from digm_kvpress_compare import _add_cache_position, _attn_modules, make_press  # noqa: E402


def needle_spans(case):
    """Character spans of the 4 needle sentences in the context; the target is the one the question names."""
    ctx, spans = case["context"], []
    start = 0
    while True:
        i = ctx.find("One of the special magic numbers for ", start)
        if i < 0:
            break
        j = ctx.find(". ", i)
        j = len(ctx) if j < 0 else j + 1
        spans.append((i, j, case["answer"] in ctx[i:j]))
        start = j
    return spans


@torch.no_grad()
def kept_masks(model, ctx_ids, press):
    store = {}
    orig = press.score

    def score(module, hidden_states, keys, values, attentions, kwargs):
        s = orig(module, hidden_states, keys, values, attentions, kwargs)
        store[module.layer_idx] = s.detach().float()
        return s

    press.score = score
    hooks = [m.register_forward_pre_hook(_add_cache_position, with_kwargs=True, prepend=True)
             for m in _attn_modules(model)]
    try:
        with press(model):
            model.model(input_ids=ctx_ids, past_key_values=DynamicCache())
    finally:
        for h in hooks:
            h.remove()
        press.score = orig
    L = ctx_ids.shape[1]
    n_keep = int(L * (1 - press.compression_ratio))
    masks = []
    for layer in sorted(store):
        s = store[layer][0]                                  # [kv_heads, L]
        idx = s.topk(n_keep, dim=-1).indices
        m = torch.zeros_like(s, dtype=torch.bool)
        m.scatter_(1, idx, True)
        masks.append(m)
    return torch.stack(masks)                                # [layers, kv_heads, L]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--length", type=int, default=2000)
    ap.add_argument("--keep", type=float, default=0.25)
    ap.add_argument("--depths", type=int, default=10)
    ap.add_argument("--presses", default="digm,streaming,snapkv,knorm,expected_attention,keydiff")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    cases = digm_tasks.make_cases(tok, "mk", [a.length], digm_tasks.depth_grid(a.depths), seed=0)
    print(f"model {a.model}, mk, len~{a.length}, keep {a.keep}, {len(cases)} prompts")
    print(f"{'press':20s}{'target':>9s}{'others':>9s}{'hay':>9s}{'target fully kept (all layers/heads)':>40s}")
    for name in a.presses.split(","):
        press = make_press(name, round(1 - a.keep, 4))
        if press in (None, "missing"):
            continue
        tgt, oth, hay, full = [], [], [], 0
        for c in cases:
            enc = tok(c["context"], return_offsets_mapping=True, add_special_tokens=False, return_tensors="pt")
            ids, offs = enc.input_ids.cuda(), enc.offset_mapping[0]
            kept = kept_masks(model, ids, press).float().mean(dim=(0, 1)).cpu()   # fraction of (layer, head) keeping each token
            is_t = torch.zeros(ids.shape[1], dtype=torch.bool)
            is_o = torch.zeros_like(is_t)
            for (i, j, target) in needle_spans(c):
                inside = (offs[:, 0] >= i) & (offs[:, 1] <= j)
                (is_t if target else is_o)[inside] = True
            tgt.append(kept[is_t].mean().item())
            oth.append(kept[is_o].mean().item())
            hay.append(kept[~(is_t | is_o)].mean().item())
            full += int(bool((kept[is_t] > 0.999).all()))
        n = len(cases)
        print(f"{name:20s}{sum(tgt) / n:>9.2f}{sum(oth) / n:>9.2f}{sum(hay) / n:>9.2f}{f'{full}/{n}':>40s}")
    print("\nRead: 'target' near 1.0 but low accuracy => the model fails despite keeping the needle;"
          " 'target' near the keep ratio => the press does not find the needle.")


if __name__ == "__main__":
    main()
