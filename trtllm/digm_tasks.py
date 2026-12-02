# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Sai Jathin Bhupalam and Naveen N C
"""Shared long-context retrieval tasks for the DIGM benchmarks (TRT-LLM and kvpress use the same prompts).

Each case is a dict with:
  context  : instruction + haystack with the needle(s)   (what a prefill compressor sees in kvpress)
  question : the query appended after the context          (kvpress keeps it uncompressed)
  prompt   : context + question                           (TRT-LLM compresses all of it)
  answer   : the string that must appear in the output
Tasks:
  passkey : one 5-digit key in repetitive filler (easy; the needle stands out)
  mk      : RULER-style multi-key NIAH: varied random sentences, 1 target + 3 distractor
            "special magic number" needles with other names, 7-digit values
"""
import random

FILLER = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
NAMES = ["amber-falcon", "silent-river", "copper-lantern", "velvet-orbit", "granite-heron", "misty-harbor",
         "crimson-atlas", "hollow-pine", "electric-moth", "quiet-summit", "lunar-badger", "rapid-willow",
         "ivory-canyon", "golden-otter", "rusty-comet", "frozen-meadow", "scarlet-reef", "bright-cedar"]
ADJ = ["old", "quiet", "bright", "narrow", "heavy", "ancient", "small", "busy", "distant", "wooden", "rusty",
       "silver", "crowded", "empty", "famous", "hidden", "broken", "fresh", "noisy", "gentle"]
NOUN = ["bridge", "market", "train", "library", "garden", "factory", "river", "tower", "museum", "harbor",
        "school", "bakery", "station", "temple", "village", "workshop", "theater", "castle", "farm", "island"]
PLACE = ["Lisbon", "Nairobi", "Osaka", "Quito", "Tromso", "Hanoi", "Perth", "Cusco", "Tbilisi", "Accra",
         "Kraków", "Leeds", "Hobart", "Mysore", "Bergen", "Porto", "Cebu", "Fez", "Graz", "Salta"]
VERB = ["visited", "painted", "repaired", "described", "photographed", "measured", "cleaned", "studied",
        "sold", "rebuilt", "mapped", "inspected", "opened", "closed", "renamed", "moved"]
WHO = ["a teacher", "two engineers", "a farmer", "the mayor", "a young poet", "three students", "an old sailor",
       "a baker", "the council", "a tourist", "a carpenter", "a nurse", "a historian", "a child"]
WHEN = ["on Monday", "last spring", "in 1987", "after the storm", "before sunrise", "every winter",
        "during the festival", "in the late evening", "two years ago", "at noon"]


def _sentence(r):
    t = r.randrange(4)
    if t == 0:
        return f"The {r.choice(ADJ)} {r.choice(NOUN)} in {r.choice(PLACE)} was {r.choice(VERB)} by {r.choice(WHO)} {r.choice(WHEN)}. "
    if t == 1:
        return f"{r.choice(WHO).capitalize()} {r.choice(VERB)} a {r.choice(ADJ)} {r.choice(NOUN)} near {r.choice(PLACE)}. "
    if t == 2:
        return f"In {r.choice(PLACE)}, the {r.choice(NOUN)} is known for being {r.choice(ADJ)} {r.choice(WHEN)}. "
    return f"Nobody expected the {r.choice(NOUN)} to look so {r.choice(ADJ)} {r.choice(WHEN)}. "


def _tok_len(tok, text):
    return len(tok(text, add_special_tokens=False)["input_ids"])


def _passkey(tok, target_len, depth, r):
    key = str(r.randint(10000, 99999))
    head = "There is a pass key hidden inside a lot of irrelevant text. Find it and memorize it.\n"
    unit = _tok_len(tok, FILLER)
    n = max((target_len - 60) // unit, 2)
    k = int(round(depth * n))
    needle = f"The pass key is {key}. Remember it. {key} is the pass key.\n"
    context = head + FILLER * k + needle + FILLER * (n - k)
    return context, "What is the pass key? The pass key is", key


def _mk(tok, target_len, depth, r):
    head = ("Below is a long text. Hidden in it are some special magic numbers, each for a different name. "
            "Memorize them; you will be asked about one of them.\n")
    sents = [_sentence(r) for _ in range(64)]
    per = max(_tok_len(tok, "".join(sents)) / len(sents), 1.0)
    n = max(int((target_len - 120) / per), 8)
    hay = [_sentence(r) for _ in range(n)]
    names = r.sample(NAMES, 4)
    vals = [str(r.randint(1000000, 9999999)) for _ in names]
    slots = {int(round(depth * n)): 0}                      # target at the controlled depth
    while len(slots) < 4:                                    # 3 distractors at random other depths
        s = r.randrange(n + 1)
        if all(abs(s - x) > n // 20 for x in slots):
            slots[s] = len(slots)
    for pos in sorted(slots, reverse=True):
        i = slots[pos]
        hay.insert(pos, f"One of the special magic numbers for {names[i]} is: {vals[i]}. ")
    question = (f"What is the special magic number for {names[0]} mentioned in the text? "
                f"The special magic number for {names[0]} is:")
    return head + "".join(hay), question, vals[0]


TASKS = {"passkey": _passkey, "mk": _mk}


def make_cases(tok, task, lengths, depths, seed=0):
    r = random.Random(seed)
    cases = []
    for L in lengths:
        for d in depths:
            context, question, answer = TASKS[task](tok, L, d, r)
            context = context.rstrip() + "\n"
            prompt = context + question
            cases.append(dict(task=task, length=L, depth=d, context=context, question=question, prompt=prompt,
                              answer=answer, P=_tok_len(tok, prompt)))
    return cases


def depth_grid(n):
    return [round((i + 0.5) / n, 3) for i in range(n)]
