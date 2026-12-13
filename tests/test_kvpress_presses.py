# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Sai Jathin Bhupalam and Naveen N C
"""CPU check of the DIGM-Q kvpress presses on a tiny random Qwen2 model (needs `pip install kvpress`).

Checks: every layer ends with the same number of tokens (one shared keep set), that number is the requested budget,
and sink tokens are always kept. Skips cleanly when kvpress is not installed (the default CI does not install it).
"""
import sys

try:
    import kvpress  # noqa: F401
except ImportError:
    print("kvpress not installed: skipping DIGM-Q press test")
    sys.exit(0)

import torch
from transformers import DynamicCache, Qwen2Config, Qwen2ForCausalLM

from digm.kvpress_presses import DIGMQ1Press, DIGMQ2Press, DIGMQPress, patch_kvpress_cache_position

torch.manual_seed(0)
patch_kvpress_cache_position()
cfg = Qwen2Config(vocab_size=500, hidden_size=64, intermediate_size=128, num_hidden_layers=8, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=2048)
model = Qwen2ForCausalLM(cfg).eval()
L, keep = 400, 0.25
ids = torch.randint(0, 500, (1, L))
for press in [DIGMQPress(compression_ratio=1 - keep, score_layer=4),
              DIGMQ1Press(compression_ratio=1 - keep, score_layer=4),
              DIGMQ2Press(compression_ratio=1 - keep, first_layer=3, score_layer=5)]:
    cache = DynamicCache()
    with torch.no_grad(), press(model):
        model(input_ids=ids, past_key_values=cache, use_cache=True)
    lens = {cache.get_seq_length(i) for i in range(cfg.num_hidden_layers)}
    assert lens == {int(L * keep)}, (type(press).__name__, lens)
    if hasattr(press, "last_keep") and press.last_keep is not None:
        assert press.last_keep[0, :4].tolist() == [0, 1, 2, 3], "sink tokens must be kept"
    print(f"{type(press).__name__}: every layer keeps {lens.pop()} of {L} tokens")
print("DIGM-Q press test passed")
