from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from .recommender import Recommender
import time

app = FastAPI(title="Reco API", version="1.0.0")

# Initialize once; later we’ll pass real paths/configs
reco = Recommender()

class RecommendRequest(BaseModel):
    query: str
    filters: dict | None = None
    k: int | None = None

@app.get("/health")
def health():
    t0 = time.time()
    return {"status": "ok", "uptime_check_ms": round((time.time()-t0)*1000, 2)}

@app.post("/recommend", dependencies=[Depends(require_api_key)])
async def recommend(req: RecommendRequest):
    try:
        items = reco.recommend(req.query, filters=req.filters, k=req.k)
        return {"items": items}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
# app/api.py 
from fastapi import FastAPI, Depends
from app.auth import require_api_key
...

    ...


# app/auth.py
import os
from fastapi import Header, HTTPException

API_KEY = os.getenv("API_KEY")
async def require_api_key(x_api_key: str = Header(None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(401, "invalid API key")
