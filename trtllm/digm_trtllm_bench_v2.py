# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Sai Jathin Bhupalam and Naveen N C
"""DIGM in TensorRT-LLM: retrieval benchmark v2.

Same engine hook as digm_trtllm_proto.py. Compresses the WHOLE prompt (context + question) at the end of prefill.
Needs digm_trtllm_proto.py and digm_tasks.py in the same folder.

Examples (inside trtllm_env):
  python3 digm_trtllm_bench_v2.py --quick                                  # smoke test, ~5 min
  python3 digm_trtllm_bench_v2.py --task mk 2>&1 | tee bench_v2_mk.log     # main run
  python3 digm_trtllm_bench_v2.py --task mk --recent 0.25,0.5 --policies digm --fracs 0.25   # recent_frac ablation
  # bigger GPU / model (lab PC):
  DIGM_MODEL=Qwen/Qwen3-8B DIGM_MAX_SEQ=16384 python3 digm_trtllm_bench_v2.py --task mk --lengths 4000,8000,15000
"""
import argparse
import csv
import gc
import importlib.util
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
spec = importlib.util.spec_from_file_location("proto", os.path.join(HERE, "digm_trtllm_proto.py"))
proto = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proto)          # sets TLLM_WORKER_USE_SINGLE_PROCESS before TRT-LLM loads
import digm_tasks  # noqa: E402

import torch  # noqa: E402


def floats(s):
    return [float(x) for x in s.split(",") if x]


def ints(s):
    return [int(x) for x in s.split(",") if x]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="mk", choices=list(digm_tasks.TASKS))
    ap.add_argument("--lengths", default="2000,4000,7000")
    ap.add_argument("--depths", type=int, default=10)
    ap.add_argument("--fracs", default="0.25,0.5", help="fraction of prompt tokens kept")
    ap.add_argument("--policies", default="digm,window")
    ap.add_argument("--recent", default="0.5", help="DIGM recent_frac values (ablation)")
    ap.add_argument("--no-full", action="store_true", help="skip the full-cache baseline")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    lengths, fracs, recents = ints(a.lengths), floats(a.fracs), floats(a.recent)
    depths = digm_tasks.depth_grid(a.depths)
    if a.quick:
        lengths, depths, fracs = [2000], [0.1, 0.5, 0.9], [0.25]
    if max(lengths) + 64 > proto.MAX_SEQ:
        sys.exit(f"longest length {max(lengths)} needs DIGM_MAX_SEQ > {max(lengths) + 64} (now {proto.MAX_SEQ})")

    from transformers import AutoTokenizer
    from tensorrt_llm import SamplingParams
    tok = AutoTokenizer.from_pretrained(proto.MODEL)
    sp = SamplingParams(max_tokens=16, temperature=0.0)
    cases = digm_tasks.make_cases(tok, a.task, lengths, depths, seed=a.seed)
    print(f"[bench] model {proto.MODEL}, task {a.task}, {len(cases)} prompts, lengths {lengths}, "
          f"depths {depths}, keep {fracs}", flush=True)
    proto.install_digm()
    rows = []

    def run(label, frac, budget, group, llm):
        t = time.time()
        outs = llm.generate([c["prompt"] for c in group], sp)
        secs = time.time() - t
        hits = 0
        for c, o in zip(group, outs):
            text = o.outputs[0].text
            ok = int(c["answer"] in text)
            hits += ok
            rows.append(dict(task=a.task, model=proto.MODEL, policy=label, keep=frac, budget=budget,
                             length=c["length"], P=c["P"], depth=c["depth"], answer=c["answer"], found=ok,
                             output=text.strip().replace("\n", " ")[:48]))
        print(f"[bench] {label:20s} keep={frac:<5} len~{group[0]['length']}: {hits}/{len(group)} ({secs:.1f}s)",
              flush=True)

    def free(llm):
        llm.shutdown()
        del llm
        gc.collect()
        torch.cuda.empty_cache()

    by_len = {L: [c for c in cases if c["length"] == L] for L in lengths}
    if not a.no_full:
        llm = proto.make_llm()
        for L in lengths:
            run("full", 1.0, 0, by_len[L], llm)
        free(llm)

    configs = []
    for pol in a.policies.split(","):
        if pol == "digm":
            configs += [(f"digm L{proto.SCORE_LAYER if proto.SCORE_LAYER is not None else 'auto'} c{proto.CHUNK} r{r:g}", "digm", r) for r in recents]
        else:
            configs.append((pol, pol, proto.RECENT_FRAC))
    for label, pol, r in configs:
        proto.POLICY, proto.RECENT_FRAC = pol, r
        for frac in fracs:
            for L in lengths:
                budget = int(frac * min(c["P"] for c in by_len[L]))
                llm = proto.make_llm(budget=budget)
                run(label, frac, budget, by_len[L], llm)
                free(llm)

    tag = f"{a.task}_{proto.MODEL.split('/')[-1]}" + ("_quick" if a.quick else "")
    out = os.path.join(HERE, f"bench_v2_{tag}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    labels = (["full"] if not a.no_full else []) + [c[0] for c in configs]
    print(f"\n=== {a.task} accuracy, {proto.MODEL} (found / prompts) ===")
    print(f"{'policy':22s}{'keep':>6s}" + "".join(f"{f'len~{L}':>11s}" for L in lengths) + f"{'total':>10s}")
    for lab in labels:
        for frac in ([1.0] if lab == "full" else fracs):
            sel = [x for x in rows if x["policy"] == lab and x["keep"] == frac]
            cells = [f"{sum(x['found'] for x in sel if x['length'] == L)}/{sum(1 for x in sel if x['length'] == L)}"
                     for L in lengths]
            tot = f"{sum(x['found'] for x in sel)}/{len(sel)}"
            print(f"{lab:22s}{frac:>6.2f}" + "".join(f"{c:>11s}" for c in cells) + f"{tot:>10s}")
    lo = min(fracs)
    comp = [c[0] for c in configs]
    print(f"\n=== by depth, keep {lo}, all lengths ({' | '.join(comp)}) ===")
    for d in depths:
        cells = []
        for lab in comp:
            sel = [x["found"] for x in rows if x["policy"] == lab and x["keep"] == lo and x["depth"] == d]
            cells.append(f"{sum(sel)}/{len(sel)}")
        print(f"depth {d:.3f}: " + " | ".join(cells))
    print(f"\n[bench] wrote {out}")


if __name__ == "__main__":
    main()
