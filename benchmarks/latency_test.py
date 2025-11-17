# benchmarks/latency_test.py
import requests
import time

URL = "http://127.0.0.1:8000/generate"

def measure_latency(prompt, runs=10):
    latencies = []
    for _ in range(runs):
        start = time.time()
        r = requests.post(URL, json={"prompt": prompt, "max_new_tokens": 20})
        elapsed = time.time() - start
        latencies.append(elapsed)
        if r.status_code != 200:
            print("Error:", r.status_code, r.text)
    latencies.sort()
    p50 = latencies[len(latencies)//2]
    p90 = latencies[int(len(latencies)*0.9)]
    p99 = latencies[int(len(latencies)*0.99) if len(latencies)>100 else -1]
    print(f"runs={runs} p50={p50:.3f} p90={p90:.3f} p99_est={p99:.3f}")
    return latencies

if __name__ == "__main__":
    measure_latency("Hello world! This is a benchmark.", runs=20)

