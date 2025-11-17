# inference/paged_attention.py
"""
Paged attention (toy implementation).

This repo uses HuggingFace model internals (their attention) so implementing a fused paged-attention
kernel is out-of-scope here. Instead, this file contains a small utility to chunk long contexts into blocks
for the purpose of emulating 'paged' attention: we only send relevant recent blocks to the model.

NOTE: Real paged-attention requires modifying attention mechanism or custom kernels (CUDA/Triton).
"""

from typing import List

def select_recent_blocks(input_ids, block_size=64, keep_last_n_blocks=4):
    """
    Keep only last (block_size * keep_last_n_blocks) tokens of each sequence.
    Returns sliced input_ids.
    """
    max_keep = block_size * keep_last_n_blocks
    seq_len = input_ids.shape[-1]
    if seq_len <= max_keep:
        return input_ids
    else:
        return input_ids[:, -max_keep:]

