# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Sai Jathin Bhupalam and Naveen N C
"""AIME 2025 in TensorRT-LLM: full KV vs DIGM (end-of-prefill eviction), with eviction statistics.

Same 30 problems kvpress uses (alessiodevoto/aime25), Qwen3 chat template with thinking on, greedy decoding,
scored like kvpress (last \\boxed{} must equal the answer). For every request it records whether the prompt
triggered eviction and how many prompt tokens were retained (DIGM evicts only once, at the end of prefill).

Budgets:
  --budget N        fixed retained-token budget (prompts shorter than N are not evicted)
  --force-keep F    budget = F x the shortest prompt, so every prompt is evicted (stress test)

Example (inside trtllm_env, same folder as digm_trtllm_proto.py):
  DIGM_MODEL=Qwen/Qwen3-1.7B DIGM_MEM_FRAC=0.8 DIGM_MAX_SEQ=20480 python3 digm_trtllm_aime.py --budget 1024 --force-keep 0.5
  DIGM_REPLAY=skip ... python3 digm_trtllm_aime.py --budget 1024 --force-keep 0 --skip-full   # replay policy check
  DIGM_REPLAY=prompt ... python3 digm_trtllm_aime.py --budget 96 --force-keep 0 --skip-full   # option (b): evict prompt only
"""
import argparse
import csv
import faulthandler
import gc
import importlib.util
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("proto", os.path.join(HERE, "digm_trtllm_proto.py"))
proto = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proto)

import torch  # noqa: E402


def extract_boxed(text, last=True):
    marker = "boxed{"
    i = text.rfind(marker) if last else text.find(marker)
    if i == -1:
        return None
    start, depth = i + len(marker), 1
    for j in range(start, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[start:j]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=1024)
    ap.add_argument("--force-keep", type=float, default=0.5, help="0 disables the forced-eviction run")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--limit", type=int, default=0, help="first N problems only (0 = all 30)")
    ap.add_argument("--skip-full", action="store_true", help="skip the full-KV run (reuse an earlier one)")
    a = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer
    from tensorrt_llm import SamplingParams

    ds = load_dataset("alessiodevoto/aime25", split="test").to_pandas()
    if a.limit:
        ds = ds.head(a.limit)
    tok = AutoTokenizer.from_pretrained(proto.MODEL)
    prompts, answers = [], []
    for _, r in ds.iterrows():
        text = (str(r.get("context", "") or "") + str(r.get("question", "") or "")) or str(r.get("problem", ""))
        prompts.append(tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                               tokenize=False, enable_thinking=True))
        answers.append(str(r["answer"]))
    lens = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    print(f"[aime] {proto.MODEL}: {len(prompts)} problems, prompt tokens min {min(lens)} / "
          f"median {sorted(lens)[len(lens) // 2]} / max {max(lens)}; max new tokens {a.max_tokens}", flush=True)
    if a.max_tokens + max(lens) + 64 > proto.MAX_SEQ:
        sys.exit(f"set DIGM_MAX_SEQ >= {a.max_tokens + max(lens) + 64}")

    sp = SamplingParams(max_tokens=a.max_tokens, temperature=0.0)
    proto.install_digm()
    configs = ([] if a.skip_full else [("full", None)]) + [(f"digm budget {a.budget}, replay {proto.REPLAY_POLICY}", a.budget)]
    if a.force_keep > 0:
        configs.append((f"digm forced {a.force_keep:.0%} of shortest", max(int(a.force_keep * min(lens)), 16)))
    rows, summary = [], []
    for label, budget in configs:
        proto.EVICT_LOG.clear()
        proto.REPLAY_LOG.clear()
        llm = proto.make_llm(budget=budget)
        t = time.time()
        # Stall watchdog: every DIGM_STACK_DUMP seconds (default 600) write every thread's Python stack to a
        # file, so a hang shows where the executor is waiting. Each dump appends; the last one is the state.
        dump_every = int(os.environ.get("DIGM_STACK_DUMP", "600"))
        stack_file = None
        if dump_every > 0:
            stack_file = open(os.path.join(os.getcwd(), f"stacks_{label.split(',')[0].replace(' ', '_')}.txt"), "w")
            faulthandler.dump_traceback_later(dump_every, repeat=True, file=stack_file)
        outs = llm.generate(prompts, sp)
        if stack_file is not None:
            faulthandler.cancel_dump_traceback_later()
            stack_file.close()
        secs = time.time() - t
        llm.shutdown()
        del llm
        gc.collect()
        torch.cuda.empty_cache()
        correct = answered = gen = 0
        for i, o in enumerate(outs):
            text = o.outputs[0].text
            ok = extract_boxed(text) == answers[i]
            correct += ok
            answered += "boxed{" in text
            gen += len(o.outputs[0].token_ids)
            rows.append(dict(config=label, problem=i, prompt_tokens=lens[i], correct=int(ok),
                             generated_tokens=len(o.outputs[0].token_ids), boxed=extract_boxed(text)))
        log = [e for e in proto.EVICT_LOG]
        evicted = [e for e in log if e[3]]
        first = [e for e in log if not e[4]]
        replays = [e for e in log if e[4]]
        retained = sum(e[2] for e in log)
        total = sum(e[1] for e in log)
        summary.append(dict(config=label, budget=budget, correct=correct, answered=answered, total=len(prompts),
                            prompts_evicted=len(evicted), prompts_seen=len(log),
                            first_prefills=len(first), first_evicted=sum(e[3] for e in first),
                            replays=len(replays), replays_evicted=sum(e[3] for e in replays),
                            prompt_tokens_retained=retained, prompt_tokens_total=total,
                            mean_generated=round(gen / len(prompts)), seconds=round(secs)))
        # Original-prompt boundary after reset_for_recompute(): which engine field still equals the length we
        # recorded at the request's first prefill?
        rl = list(proto.REPLAY_LOG)
        bmatch = {f: sum(1 for r in rl if r.get(f) == r["first_len"]) for f in ("orig_prompt_len", "py_orig_prompt_len", "prompt_len")}
        ovs = [r["keep_overlap"] for r in rl if r.get("keep_overlap") is not None]
        summary[-1].update(replay_boundary_matches=bmatch, replays_logged=len(rl),
                           keep_overlap_mean=round(sum(ovs) / len(ovs), 4) if ovs else None,
                           keep_overlap_min=round(min(ovs), 4) if ovs else None)
        if rl:
            print(f"[aime] replay boundary: {len(rl)} replays; field == first-prefill length: "
                  + ", ".join(f"{k} {v}/{len(rl)}" for k, v in bmatch.items())
                  + (f"; keep-set overlap mean {sum(ovs) / len(ovs):.1%}, min {min(ovs):.1%}" if ovs else ""), flush=True)
            with open(os.path.join(os.getcwd(), f"replay_log_{label.split(',')[0].replace(' ', '_')}_{proto.REPLAY_POLICY}.json"), "w") as f:
                json.dump(rl, f, indent=1)
        print(f"[aime] {label:34s} correct {correct}/{len(prompts)} (boxed {answered})  "
              f"evicted {len(evicted)}/{len(log)} prefills (first {sum(e[3] for e in first)}/{len(first)}, "
              f"replays {sum(e[3] for e in replays)}/{len(replays)}), retained {retained}/{total} tokens  "
              f"mean output {gen / len(prompts):.0f} tokens  ({secs:.0f}s)", flush=True)

    name = proto.MODEL.split("/")[-1] + f"_replay-{proto.REPLAY_POLICY}_b{a.budget}"
    with open(os.path.join(HERE, f"aime_{name}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(HERE, f"aime_{name}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== AIME 2025, {proto.MODEL}, greedy, max {a.max_tokens} new tokens ===")
    print(f"{'config':40s}{'correct':>9s}{'first evicted':>15s}{'replays evicted':>17s}{'tokens kept':>18s}{'mean out':>10s}")
    for s in summary:
        print(f"{s['config']:40s}{s['correct']:>6d}/{s['total']:<2d}{s['first_evicted']:>10d}/{s['first_prefills']:<4d}"
              f"{s['replays_evicted']:>12d}/{s['replays']:<4d}{s['prompt_tokens_retained']:>10d}/{s['prompt_tokens_total']:<7d}"
              f"{s['mean_generated']:>10d}")


if __name__ == "__main__":
    main()
