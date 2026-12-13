# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Sai Jathin Bhupalam and Naveen N C
"""DIGM-Q+ step 1: find out what DIGM-Q loses on multi-document QA, and whether putting it back fixes the answer.

Setting: Qwen2.5-1.5B-Instruct on LongBench hotpotqa / 2wikimqa / musique (DIGM-Q's weak spot: 23.5 vs SnapKV 26.5
at keep 25%), question in the prompt, keep 25%.

For every example:
  1. full cache, DIGM-Q (one-layer engine version) and SnapKV answers, scored with LongBench's QA F1;
  2. "evidence" = the passages that contain a gold answer string (LongBench does not label evidence, so this is an
     approximation; yes/no answers have no locatable evidence and are skipped for steps 3-4);
  3. how much of the evidence DIGM-Q kept (fraction of evidence tokens in its keep set);
  4. for MISSES (full cache right, DIGM-Q wrong): an ORACLE run that forces the evidence tokens into DIGM-Q's keep set
     and drops the same number of other, lowest-scored tokens. The budget is unchanged.

Reading the result:
  - misses kept little evidence AND the oracle recovers them -> selection is the problem; better scoring can help at
    the same budget (retrieval-head weighting, multi-passage rerank, a second layer).
  - the oracle does NOT recover them -> the budget is the problem; only more memory (e.g. the 4-bit tier) helps.

    python digm_diagnose.py                    # 60 examples per task (~25-40 min on an 8 GB laptop GPU)
    python digm_diagnose.py --n 10 --tasks hotpotqa      # quick check
"""
import argparse
import csv
import json
import os
import re
import string
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "trtllm"))   # DIGM-Q presses (digm_ablate_q.py, digm_kvpress_compare.py)


# ----------------------------------------------------------------------------------------------- LongBench QA F1
# Same normalisation and token F1 as LongBench (THUDM/LongBench metrics.py, as used by kvpress's evaluation).
def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def qa_f1(prediction, ground_truth):
    p, g = normalize_answer(prediction).split(), normalize_answer(ground_truth).split()
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def best_f1(pred, answers):
    return max(qa_f1(pred.lstrip(), a) for a in answers)


# ----------------------------------------------------------------------------------------------- presses
def make_presses(nl, keep):
    from kvpress import SnapKVPress
    from digm_ablate_q import DIGMQ1Press

    @dataclass
    class OracleQ1Press(DIGMQ1Press):
        """DIGM-Q (one layer) with `forced` token positions always kept. Same budget: forced tokens displace the
        lowest-scored others. forced=None behaves exactly like DIGMQ1Press."""
        forced: object = None

        def _keep_idx(self, module, hidden_states, keys, kwargs):
            s = self._sc(module, hidden_states, keys, kwargs)[:, 0].clone()
            seq = s.shape[-1]
            n_keep = max(int(seq * (1 - self.compression_ratio)), 1)
            s[..., : self.n_sink] = float("inf")
            if self.recent_frac > 0:
                s[..., -max(int(n_keep * self.recent_frac), 1):] = float("inf")
            if self.forced is not None and len(self.forced):
                f = torch.as_tensor(self.forced, device=s.device)
                s[..., f[f < seq]] = float("inf")
            return s.topk(n_keep, dim=-1).indices.sort(dim=-1).values

    cr = round(1 - keep, 4)
    digm = OracleQ1Press(compression_ratio=cr, score_layer=nl // 2, chunk=8, recent_frac=0.25)
    snap = SnapKVPress(compression_ratio=cr)
    return digm, snap


def patch_kvpress():
    """transformers >= ~5.1 no longer passes cache_position to attention layers; rebuild it from the cache length."""
    from kvpress.presses.base_press import BasePress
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

    BasePress.forward_hook = forward_hook


# ----------------------------------------------------------------------------------------------- prompt + evidence
PASSAGE_RE = re.compile(r"Passage \d+:\n")


def build_prompt(tok, row, max_context):
    """Chat prompt exactly as kvpress's query-in-context mode builds it: context + question in one user turn, then the
    task's answer prefix. The context is truncated in the middle (LongBench convention) to max_context tokens."""
    ctx = row["context"]
    ids = tok(ctx, add_special_tokens=False)["input_ids"]
    if len(ids) > max_context:
        half = max_context // 2
        ctx = tok.decode(ids[:half]) + tok.decode(ids[-half:])
    user = ctx + row["question"]
    text = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True, tokenize=False)
    text += row["answer_prefix"]
    return text


def evidence_spans(text, answers):
    """Character spans of the passages that contain a gold answer (normalised substring match)."""
    starts = [m.start() for m in PASSAGE_RE.finditer(text)]
    if not starts:
        return []
    ends = starts[1:] + [text.find("Answer the question based on the given passages", starts[-1]) % (len(text) + 1)]
    norm_ans = [normalize_answer(a) for a in answers if normalize_answer(a) not in ("yes", "no", "")]
    spans = []
    for s, e in zip(starts, ends):
        p = normalize_answer(text[s:e])
        if any(a and f" {a} " in f" {p} " for a in norm_ans):
            spans.append((s, e))
    return spans


def tokens_in_spans(offsets, spans):
    out = []
    for i, (a, b) in enumerate(offsets):
        if b > a and any(a < e and b > s for s, e in spans):
            out.append(i)
    return out


# ----------------------------------------------------------------------------------------------- generation
@torch.no_grad()
def answer(model, tok, ids, press, max_new):
    from transformers import DynamicCache
    cache = DynamicCache()
    L = ids.shape[1]
    from contextlib import nullcontext
    with (press(model) if press is not None else nullcontext()):
        try:
            out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        except TypeError:
            out = model(input_ids=ids, past_key_values=cache, use_cache=True)
    stop = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    nxt = out.logits[:, -1].argmax(-1)
    gen = []
    for i in range(max_new):
        if int(nxt) in stop:
            break
        gen.append(int(nxt))
        pos = torch.tensor([[L + i]], device=ids.device)
        out = model(input_ids=nxt[:, None], past_key_values=cache, position_ids=pos, use_cache=True)
        nxt = out.logits[:, -1].argmax(-1)
    return tok.decode(gen, skip_special_tokens=True).strip()


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--tasks", default="hotpotqa,2wikimqa,musique")
    ap.add_argument("--n", type=int, default=60, help="examples per task (first n)")
    ap.add_argument("--keep", type=float, default=0.25)
    ap.add_argument("--max-context", type=int, default=16000)
    ap.add_argument("--output", default=os.path.join(HERE, "diag_results"))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    patch_kvpress()
    dev = a.device
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(dev).eval()
    nl = model.config.num_hidden_layers
    digm, snap = make_presses(nl, a.keep)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    print(f"[diag] {a.model}: {nl} layers, DIGM-Q scoring layer {nl // 2}, keep {a.keep}", flush=True)

    for task in a.tasks.split(","):
        ds = load_dataset("Xnhyacinth/LongBench", data_dir=task, split="test")
        for k, row in enumerate(ds.select(range(min(a.n, len(ds))))):
            text = build_prompt(tok, row, a.max_context)
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            ids = torch.tensor([enc["input_ids"]], device=dev)
            answers = list(row["answers"])
            mx = int(row.get("max_new_tokens") or 32)
            spans = evidence_spans(text, answers)
            ev = tokens_in_spans(enc["offset_mapping"], spans)

            f_full = best_f1(answer(model, tok, ids, None, mx), answers)
            digm.forced, digm.last_keep = None, None
            p_d = answer(model, tok, ids, digm, mx)
            f_d = best_f1(p_d, answers)
            kept = set(digm.last_keep[0].tolist()) if getattr(digm, "last_keep", None) is not None else set()
            cov = (sum(1 for t in ev if t in kept) / len(ev)) if ev else float("nan")
            f_s = best_f1(answer(model, tok, ids, snap, mx), answers)

            miss = f_full >= 0.5 and f_d <= f_full - 0.3
            f_o = float("nan")
            if miss and ev:
                digm.forced = ev
                f_o = best_f1(answer(model, tok, ids, digm, mx), answers)
                digm.forced = None
            rows.append(dict(task=task, idx=k, prompt_tokens=ids.shape[1], evidence_passages=len(spans),
                             evidence_tokens=len(ev), evidence_share=round(len(ev) / ids.shape[1], 3),
                             f1_full=round(f_full, 3), f1_digm=round(f_d, 3), f1_snapkv=round(f_s, 3),
                             digm_evidence_kept=round(cov, 3) if cov == cov else "", miss=int(miss),
                             f1_oracle=round(f_o, 3) if f_o == f_o else "", digm_answer=p_d[:80]))
            r = rows[-1]
            print(f"[diag] {task} #{k}: {r['prompt_tokens']} tok, evidence {r['evidence_passages']} passages "
                  f"({r['evidence_share']:.0%}) | F1 full {r['f1_full']:.2f} digm {r['f1_digm']:.2f} "
                  f"snap {r['f1_snapkv']:.2f} | evidence kept "
                  f"{'-' if r['digm_evidence_kept'] == '' else format(r['digm_evidence_kept'], '.2f')} "
                  f"{'| MISS -> oracle ' + str(r['f1_oracle']) if miss else ''}", flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    with open(out / "diagnose.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def mean(xs):
        xs = [x for x in xs if x != "" and x == x]
        return sum(xs) / len(xs) if xs else float("nan")

    lines = [f"\n=== DIGM-Q diagnosis ({a.model}, keep {a.keep}, question in prompt) ==="]
    lines.append(f"{'task':10s}{'n':>4s}{'full':>7s}{'DIGM-Q':>8s}{'SnapKV':>8s}{'misses':>8s}"
                 f"{'ev kept (hits)':>16s}{'ev kept (misses)':>18s}{'oracle recovers':>17s}")
    for task in a.tasks.split(",") + ["all"]:
        rs = [r for r in rows if task == "all" or r["task"] == task]
        if not rs:
            continue
        hits = [r for r in rs if not r["miss"] and r["f1_full"] >= 0.5]
        misses = [r for r in rs if r["miss"]]
        orc = [r for r in misses if r["f1_oracle"] != ""]
        rec = sum(1 for r in orc if r["f1_oracle"] >= r["f1_full"] - 0.1)
        lines.append(f"{task:10s}{len(rs):>4d}{100 * mean([r['f1_full'] for r in rs]):>7.1f}"
                     f"{100 * mean([r['f1_digm'] for r in rs]):>8.1f}{100 * mean([r['f1_snapkv'] for r in rs]):>8.1f}"
                     f"{len(misses):>8d}{mean([r['digm_evidence_kept'] for r in hits]):>16.2f}"
                     f"{mean([r['digm_evidence_kept'] for r in misses]):>18.2f}{f'{rec}/{len(orc)}':>17s}")
    lines.append("F1 x100 (LongBench QA F1). 'ev kept' = share of evidence-passage tokens in DIGM-Q's keep set. "
                 "'oracle recovers' = misses whose answer comes back when the evidence is forced in at the same budget.")
    text = "\n".join(lines)
    print(text)
    (out / "summary_diagnose.txt").write_text(text + "\n")
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    print(f"\n[diag] done in {(time.time() - t0) / 60:.1f} min; rows in {out / 'diagnose.csv'}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
