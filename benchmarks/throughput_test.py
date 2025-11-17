# benchmarks/throughput_test.py
import requests
import threading
import time

URL = "http://127.0.0.1:8000/generate"

def worker(prompt, results, idx):
    start = time.time()
    r = requests.post(URL, json={"prompt": prompt, "max_new_tokens": 20})
    elapsed = time.time() - start
    results[idx] = elapsed

def run_concurrent(n_clients=16):
    threads = []
    results = [None] * n_clients
    prompt = "Benchmarking concurrent requests. " * 3
    for i in range(n_clients):
        t = threading.Thread(target=worker, args=(prompt, results, i))
        threads.append(t)
        t.start()
    for t in threads:
        t.join()
    print("Finished. stats:")
    print("min", min(results), "max", max(results), "avg", sum(results)/len(results))
    return results

if __name__ == "__main__":
    run_concurrent(8)

