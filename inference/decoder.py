# inference/decoder.py
import torch
from typing import List, Dict, Optional
from .kv_cache import KVCache
from .model_loader import ModelLoader

class TokenByTokenDecoder:
    def __init__(self, model_loader: ModelLoader, temperature: float = 1.0, top_k: Optional[int]=50):
        self.model_loader = model_loader
        self.model = model_loader.model
        self.tokenizer = model_loader.tokenizer
        self.device = model_loader.device
        self.temperature = temperature
        self.top_k = top_k

    @torch.no_grad()
    def decode_single(self, input_ids: torch.Tensor, max_new_tokens: int = 20):
        """
        Token-by-token generation for a single example. Uses model past_key_values to speed up.
        input_ids: tensor [1, seq_len] on device
        """
        cache = KVCache(None)
        generated = []
        # First forward pass: provide full prefix to obtain past
        outputs = self.model(input_ids=input_ids, use_cache=True)
        logits = outputs.logits  # [1, seq_len, vocab]
        past = outputs.past_key_values
        cache.set(past)
        last_token = input_ids[:, -1:]
        for _ in range(max_new_tokens):
            out = self.model(input_ids=last_token, past_key_values=cache.get(), use_cache=True)
            logits = out.logits[:, -1, :]  # [1, vocab]
            past = out.past_key_values
            cache.set(past)

            # sampling (top-k then greedy)
            logits = logits / max(1e-5, self.temperature)
            if self.top_k is not None and self.top_k > 0:
                topk = torch.topk(logits, self.top_k, dim=-1)
                kth_vals = topk.values[:, -1].unsqueeze(-1)
                logits = torch.where(logits < kth_vals, torch.tensor(-1e10, device=logits.device), logits)

            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # [1,1]
            generated.append(int(next_token.item()))
            last_token = next_token

        return generated

    @torch.no_grad()
    def decode_batch(self, list_input_ids: List[torch.Tensor], max_new_tokens: int = 20):
        """
        Simple dynamic batching: At each step, build a batch of active requests and run forward pass.
        list_input_ids: list of tensors [1, seq_len_i]
        Returns: list of generated token lists (same order)
        """
        # Initialize per-request caches and last_tokens
        batch_size = len(list_input_ids)
        caches = [KVCache(None) for _ in range(batch_size)]
        last_tokens = []
        for i, inp in enumerate(list_input_ids):
            # initial pass to fill caches and get last token
            out = self.model(input_ids=inp, use_cache=True)
            caches[i].set(out.past_key_values)
            last_tokens.append(inp[:, -1:])  # [1,1]

        generated = [[] for _ in range(batch_size)]
        active = [True] * batch_size

        for _ in range(max_new_tokens):
            # Build batch of last tokens and corresponding pasts.
            # NOTE: HuggingFace supports providing past_key_values for the whole batch only if shapes match.
            # Simpler approach: run the model for each example separately (inefficient), OR run combined batch using only last tokens with padded pasts.
            # For clarity, we'll run per-example forward in a small loop (acceptable for demo). Replace with fused batching for production.

            for i in range(batch_size):
                if not active[i]:
                    continue
                out = self.model(input_ids=last_tokens[i], past_key_values=caches[i].get(), use_cache=True)
                logits = out.logits[:, -1, :]
                caches[i].set(out.past_key_values)
                # sampling (greedy)
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
                generated[i].append(int(next_token.item()))
                last_tokens[i] = next_token

        return generated

