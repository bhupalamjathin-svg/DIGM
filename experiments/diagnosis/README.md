# What does DIGM-Q lose on multi-document QA?

`digm_diagnose.py` runs Qwen2.5-1.5B-Instruct on LongBench hotpotqa, 2wikimqa and musique (first 60 examples each),
question in the prompt, context cut in the middle to 16K tokens so the question is always kept. For each example it
scores the full cache, DIGM-Q (one-layer engine version) and SnapKV, finds the passages that contain a gold answer,
measures how much of them DIGM-Q kept, and for clear misses (full cache right, DIGM-Q wrong) forces those passages back
into the keep set at the same budget.

```bash
python digm_diagnose.py                 # keep 25%
python digm_diagnose.py --keep 0.1      # keep 10%
```

## Results (December 2026, RTX 4070 Laptop), LongBench QA F1 x100

| Keep | Full cache | DIGM-Q | SnapKV | Clear misses (of 180) |
|---|---|---|---|---|
| 25% | 31.1 | 29.9 | 30.4 | 4 |
| 10% | 31.1 | 29.6 | 30.8 | 6 |

Per task at 25% (full / DIGM-Q / SnapKV): hotpotqa 37.6 / 38.9 / 37.4, 2wikimqa 37.6 / 34.1 / 37.0, musique
18.0 / 16.6 / 16.7.

**Reading:** with the question always kept, DIGM-Q stays within about 1–1.5 F1 of the full cache and SnapKV even at
10%, and clear misses are rare. Forcing the answer passages back recovered none of the misses, but that test is
limited: multi-hop questions also need "bridge" passages that do not contain the answer text (not detected here), and
at 10% the evidence passages are often larger than the whole budget. An earlier gap on these tasks (DIGM-Q 23.5 vs
SnapKV 26.5 at 25%) was measured with a harness that truncates long prompts at the end. That may have cut the question
off some prompts, which would hurt query-aware scoring; not yet confirmed.
