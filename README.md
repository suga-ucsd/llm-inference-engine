# LLM Inference Engine

A minimal low-latency LLM inference engine implementing:
- KV-cache
- Paged Attention
- Token-by-token decoding
- Dynamic batching
- FastAPI inference server
- Latency & throughput benchmark suite

## Features
- Loads a small model (GPT-2 / Llama 3 8B Q4_K_M)
- Manual KV-cache implementation
- Streaming token generation
- Custom paged-attention operator
- Batched inference for concurrent requests

## Quickstart
pip install -r requirements.txt
python server/api.py

curl -X POST localhost:8000/generate -d '{"prompt": "Hello"}'

## Benchmarks
python benchmarks/latency_test.py
python benchmarks/throughput_test.py

## Architecture
(inline diagram of model flow)

