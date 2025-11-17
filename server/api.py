# server/api.py
import uvicorn
from fastapi import FastAPI, BackgroundTasks
import uuid
import time
from ..server.request_schema import GenerateRequest
from ..server.scheduler import Scheduler, RequestItem
from ..inference.model_loader import ModelLoader
from ..inference.decoder import TokenByTokenDecoder

app = FastAPI(title="LLM Inference Engine (toy)")

# Global components
MODEL_NAME = "gpt2"
model_loader = ModelLoader(MODEL_NAME)
decoder = TokenByTokenDecoder(model_loader)
scheduler = Scheduler(decoder=decoder, model_loader=model_loader, tick_ms=15, max_batch_size=8)
scheduler.start()

@app.post("/generate")
async def generate(req: GenerateRequest, background_tasks: BackgroundTasks):
    request_id = str(uuid.uuid4())
    item = RequestItem(
        request_id=request_id,
        prompt=req.prompt,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_k=req.top_k,
        submitted_at=time.time(),
    )
    scheduler.submit(item)

    # Simple busy-wait for result (demo). In production use websockets, SSE, or a callback.
    waited = 0.0
    poll_interval = 0.01
    max_wait = 10.0  # seconds
    while waited < max_wait:
        res = scheduler.get_response(request_id)
        if res is not None:
            return {"request_id": request_id, "text": res}
        await asyncio_sleep(poll_interval)
        waited += poll_interval
    return {"request_id": request_id, "text": "", "status": "timed_out"}

# helper to avoid importing asyncio at module top-level (keeps uvicorn startup fast)
async def asyncio_sleep(sec):
    import asyncio
    await asyncio.sleep(sec)

@app.get("/health")
def health():
    return {"status": "ok"}

if __name__ == "__main__":
    # uvicorn.run("server.api:app", host="0.0.0.0", port=8000, reload=False)
    uvicorn.run("llm_inference_engine.server.api:app", host="0.0.0.0", port=1234)


