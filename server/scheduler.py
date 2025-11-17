# server/scheduler.py
"""
Simple dynamic batching scheduler.

This collects incoming requests into an in-memory queue. Every `tick_ms` milliseconds
it forms a batch of requests up to `max_batch_size` and runs the decoder for those requests.

This is intentionally simple. It demonstrates the batching concept and a place to hook advanced features:
- continuous batching
- soft/hard deadlines
- padding / merging past_key_values
"""

import time
import threading
from typing import List
import torch
from pydantic import BaseModel

class RequestItem(BaseModel):
    request_id: str
    prompt: str
    max_new_tokens: int
    temperature: float
    top_k: int
    submitted_at: float

class Scheduler:
    def __init__(self, decoder, model_loader, tick_ms=10, max_batch_size=8):
        self.decoder = decoder
        self.model_loader = model_loader
        self.tick_ms = tick_ms
        self.max_batch_size = max_batch_size

        self.queue: List[RequestItem] = []
        self.responses = {}  # request_id -> result list
        self.lock = threading.Lock()
        self._running = False
        self.thread = None

    def start(self):
        self._running = True
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self._running = False
        if self.thread:
            self.thread.join(timeout=1.0)

    def submit(self, item: RequestItem):
        with self.lock:
            self.queue.append(item)

    def get_response(self, request_id):
        return self.responses.pop(request_id, None)

    def _run_loop(self):
        while self._running:
            start = time.time()
            to_process = []
            with self.lock:
                if len(self.queue) > 0:
                    # take up to max_batch_size requests in FIFO order
                    take = min(len(self.queue), self.max_batch_size)
                    for _ in range(take):
                        to_process.append(self.queue.pop(0))
            if to_process:
                self._process_batch(to_process)
            elapsed = (time.time() - start) * 1000.0
            sleep_for = max(0, (self.tick_ms - elapsed) / 1000.0)
            time.sleep(sleep_for)

    def _process_batch(self, items: List[RequestItem]):
        # Tokenize prompts to tensors
        toks = []
        for it in items:
            enc = self.model_loader.encode(it.prompt)  # [1, seq]
            toks.append(enc)
        # decode_batch returns list of generated tokens
        generated_token_lists = self.decoder.decode_batch(toks, max_new_tokens=max(it.max_new_tokens for it in items))
        # save responses as decoded text
        for it, tokens in zip(items, generated_token_lists):
            text = self.model_loader.decode(torch.tensor(tokens, device=self.model_loader.device)) if tokens else ""
            self.responses[it.request_id] = text

