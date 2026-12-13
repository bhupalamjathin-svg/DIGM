# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Sai Jathin Bhupalam and Naveen N C
"""LongBench with kvpress's official evaluation pipeline: full KV vs DIGM (key-norm), DIGM-Q (query-aware, one layer;
digm_q1 = exactly one layer choosing for all layers, as in the TensorRT-LLM version),
ChunkKV and SnapKV, with the question inside the compressed prompt (query_aware, the TRT-LLM use case) and after it.

It reuses kvpress/evaluation/evaluate.py unchanged (same datasets, prompts, metrics, sampling), registers the two DIGM
presses, and patches one transformers>=5.1x incompatibility (attention layers no longer receive `cache_position`).

Setup (once):  uv pip install --python ~/vllm_new/bin/python jieba fuzzywuzzy rouge datasets pandas pyyaml
Smoke test:    ~/vllm_new/bin/python digm_longbench.py --kvpress-eval ~/kvpress/evaluation --fraction 0.02 --tasks qasper,trec
Main run:      ~/vllm_new/bin/python digm_longbench.py --kvpress-eval ~/kvpress/evaluation --model Qwen/Qwen3-1.7B
"""
import argparse
import itertools
import json
import os
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = "qasper,multifieldqa_en,hotpotqa,2wikimqa,musique,trec,triviaqa,passage_retrieval_en,lcc"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kvpress-eval", required=True, help="path to kvpress/evaluation (contains evaluate.py)")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--tasks", default=TASKS)
    ap.add_argument("--presses", default="digm_norm,digm_q,chunkkv,snapkv")
    ap.add_argument("--keeps", default="0.25,0.5")
    ap.add_argument("--modes", default="qin,qafter", help="qin = question in the compressed prompt; qafter = appended after")
    ap.add_argument("--fraction", type=float, default=0.2, help="share of each task's samples (same samples for all methods)")
    ap.add_argument("--max-context", type=int, default=16000, help="truncate longer contexts (fits an 8 GB GPU)")
    ap.add_argument("--output", default=os.path.join(HERE, "longbench_results"))
    a = ap.parse_args()

    ev = os.path.abspath(os.path.expanduser(a.kvpress_eval))
    sys.path.insert(0, ev)
    sys.path.insert(0, HERE)
    os.chdir(ev)

    import torch
    from kvpress.presses.base_press import BasePress

    orig_hook = BasePress.forward_hook

    def forward_hook(self, module, input, kwargs, output):
        if kwargs.get("cache_position") is None:      # transformers >= ~5.1x stopped passing it; prefill starts empty
            hs = kwargs.get("hidden_states", input[0] if input else None)
            kwargs = dict(kwargs)
            kwargs["cache_position"] = torch.arange(hs.shape[1], device=hs.device)
        return orig_hook(self, module, input, kwargs, output)

    BasePress.forward_hook = forward_hook

    from transformers import AutoConfig
    import evaluate as kv_eval
    from evaluate_registry import PRESS_REGISTRY
    from digm_ablate_q import DIGMQ1Press, DIGMQ2Press, DIGMQPress
    from digm_kvpress_compare import DIGMPress

    nl = AutoConfig.from_pretrained(a.model).get_text_config().num_hidden_layers
    PRESS_REGISTRY["digm_norm"] = DIGMPress(score_layer=nl // 4, chunk=8, recent_frac=0.25)
    PRESS_REGISTRY["digm_q"] = DIGMQPress(score_layer=nl // 2, mix="query", chunk=8, recent_frac=0.25)
    # digm_q1: the engine's semantics. One layer picks the keep set for every layer after a full prefill
    # (digm_q lets layers before the scoring layer pick their own tokens during prefill).
    PRESS_REGISTRY["digm_q1"] = DIGMQ1Press(score_layer=nl // 2, chunk=8, recent_frac=0.25)
    # Window-128 variants (DIGM-Q+ add-on 1). Same settings as above except the query window; SnapKV gets the same
    # window so the comparison is fair. Default window everywhere else stays 64.
    from kvpress import SnapKVPress
    PRESS_REGISTRY["digm_q_w128"] = DIGMQPress(score_layer=nl // 2, mix="query", chunk=8, recent_frac=0.25, window=128)
    PRESS_REGISTRY["digm_q1_w128"] = DIGMQ1Press(score_layer=nl // 2, chunk=8, recent_frac=0.25, window=128)
    PRESS_REGISTRY["snapkv_w128"] = SnapKVPress(window_size=128)
    # Two-layer DIGM-Q from the audio test: layers at 3/8 and 5/8 of depth, 10% pinned recent (vs 25%).
    PRESS_REGISTRY["digm_q1_r10"] = DIGMQ1Press(score_layer=nl // 2, chunk=8, recent_frac=0.10)
    PRESS_REGISTRY["digm_q2"] = DIGMQ2Press(first_layer=round(3 * nl / 8), score_layer=round(5 * nl / 8), chunk=8,
                                            recent_frac=0.10)
    print(f"[longbench] {a.model}: {nl} layers; digm_norm layer {nl // 4}, digm_q layer {nl // 2}; "
          f"tasks {a.tasks}; fraction {a.fraction}; max context {a.max_context}", flush=True)

    tasks = a.tasks.split(",")
    modes = a.modes.split(",")
    runs = [("no_press", 0.0, m) for m in modes]
    runs += [(p, round(1 - k, 4), m) for p, k, m in itertools.product(a.presses.split(","),
                                                                      [float(x) for x in a.keeps.split(",")], modes)]
    out = Path(a.output).resolve()
    for (press, cr, mode), task in itertools.product(runs, tasks):
        cfg = kv_eval.EvaluationConfig(
            output_dir=str(out), model=a.model, dataset="longbench", data_dir=task, press_name=press,
            compression_ratio=cr, fraction=a.fraction, max_context_length=a.max_context, query_aware=(mode == "qin"),
            model_kwargs={"attn_implementation": "sdpa", "dtype": "bfloat16"})
        print(f"[longbench] {task:22s} {press:10s} keep={1 - cr:.2f} {mode}", flush=True)
        kv_eval.EvaluationRunner(cfg).run_evaluation()
        torch.cuda.empty_cache()

    # Summary table: one row per method/keep/mode, one column per task, plus the average.
    rows = {}
    for d in out.glob("longbench__*"):
        mf = next(iter(sorted(d.rglob("metrics.json"))), None)
        cf = next(iter(sorted(d.rglob("config.yaml"))), None)
        if mf is None or cf is None:
            continue
        import yaml
        c = yaml.safe_load(open(cf))
        if c.get("model") != a.model or abs(c.get("fraction", 1.0) - a.fraction) > 1e-9:
            continue
        m = json.load(open(mf))
        score = m if isinstance(m, (int, float)) else m.get("score", next(iter(m.values())))
        key = (c["press_name"], 1 - c["compression_ratio"] if c["press_name"] != "no_press" else 1.0,
               "qin" if c.get("query_aware") else "qafter")
        rows.setdefault(key, {})[c["data_dir"]] = float(score)
    lines = [f"\n=== LongBench ({a.model}, fraction {a.fraction}, max context {a.max_context}) ===",
             f"{'method':12s}{'keep':>6s}{'mode':>8s}" + "".join(f"{t[:10]:>11s}" for t in tasks) + f"{'avg':>8s}"]
    for key in sorted(rows, key=lambda k: (k[2], k[0] != "no_press", k[0], -k[1])):
        r = rows[key]
        vals = [r.get(t) for t in tasks]
        done = [v for v in vals if v is not None]
        avg = f"{sum(done) / len(done):.1f}" if len(done) == len(tasks) else "n/a"
        lines.append(f"{key[0]:12s}{key[1]:>6.2f}{key[2]:>8s}"
                     + "".join(f"{v:>11.1f}" if v is not None else f"{'-':>11s}" for v in vals) + f"{avg:>8s}")
    text = "\n".join(lines)
    print(text)
    (out / f"summary_{a.model.split('/')[-1]}.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
