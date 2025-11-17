# inference/kv_cache.py
"""
Simple wrapper to manage past_key_values (KV cache) used by HuggingFace transformer models.

past_key_values is a tuple (layer0_k, layer0_v, layer1_k, layer1_v, ...)
For GPT2 and many models HF returns a tuple with shape:
past_key_values[layer] -> (key, value) each with shape [batch, num_heads, seq, head_dim]
"""

from typing import Optional, Tuple
import torch

class KVCache:
    def __init__(self, past: Optional[Tuple] = None):
        """
        Accept an existing past_key_values tuple or initialize empty (None).
        """
        self.past = past  # passthrough; HF API expects `past_key_values` as this tuple

    def get(self):
        return self.past

    def set(self, past_tuple):
        self.past = past_tuple

    def append(self, new_past_tuple):
        """
        For HF models, the model returns new past_key_values for the whole sequence (incremental).
        Usually you just replace the past with the returned one when decoding token-by-token.
        This method kept for API completeness.
        """
        self.past = new_past_tuple

