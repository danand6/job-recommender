from __future__ import annotations
from typing import Any, Dict, List, Optional
import os
import time
import pandas as pd
import numpy as np

import faiss
from sentence_transformers import SentenceTransformer

# --- add near the top ---
import os, pathlib
def _maybe_download_from_s3():
    """
    If /data files are missing and S3 env vars are set,
    download catalog/index from S3 into /data.
    """
    bucket = os.getenv("S3_DATA_BUCKET")
    prefix = os.getenv("S3_DATA_PREFIX", "reco")
    if not bucket:
        return

    data_dir = pathlib.Path("/data")
    data_dir.mkdir(parents=True, exist_ok=True)

    need = []
    want = [
        ("catalog.parquet", data_dir / "catalog.parquet"),
        ("index.faiss",     data_dir / "index.faiss"),
        ("index.idmap.parquet", data_dir / "index.idmap.parquet"),
    ]
    for key, dest in want:
        if not dest.exists():
            need.append((key, dest))
    if not need:
        return  # already present

    import boto3
    s3 = boto3.client("s3")
    for key, dest in need:
        s3_key = f"{prefix}/{key}"
        try:
            print(f"[boot] downloading s3://{bucket}/{s3_key} -> {dest}")
            s3.download_file(bucket, s3_key, str(dest))
        except Exception as e:
            print(f"[boot] skip {key}: {e}")

def _py(v):
    import numpy as _np
    import pandas as _pd
    # numpy / pandas scalars → native python
    if isinstance(v, (_np.integer,)):
        return int(v)
    if isinstance(v, (_np.floating,)):
        return float(v)
    if isinstance(v, (_np.bool_,)):
        return bool(v)
    # pandas NA handling
    if v is None or (isinstance(v, float) and _np.isnan(v)):
        return None
    return v


CATALOG_COL_TEXT = os.getenv("CATALOG_COL_TEXT", "text")   # change if your column is different
CATALOG_COL_ID   = os.getenv("CATALOG_COL_ID", "id")
CATALOG_COL_TTL  = os.getenv("CATALOG_COL_TTL", "title")
CATALOG_COL_URL  = os.getenv("CATALOG_COL_URL", "url")

def _norm(a: np.ndarray) -> np.ndarray:
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)

class Recommender:
    """
    Loads (or builds) a FAISS index over your catalog.
    Expects a Parquet at /data/catalog.parquet with columns:
      id (str/int), title (str), text (str) [used for embedding], url (optional)
    Configure names via env vars above if needed.
    """
    def __init__(
        self,
        index_path: str = "/data/index.faiss",
        catalog_path: str = "/data/catalog.parquet",
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        top_n: int = 50,
        k: int = 10,
        batch_size: int = 128,
    ):
        t0 = time.time()
        self.index_path = index_path
        self.catalog_path = catalog_path
        self.top_n = top_n
        self.k = k
        self.batch_size = batch_size

        # 1) Load catalog
        if not os.path.exists(self.catalog_path):
            raise FileNotFoundError(f"Catalog not found at {self.catalog_path}. "
                                    f"Mount it with -v $PWD/data:/data and ensure catalog.parquet exists.")
        # at the very beginning of __init__
        _maybe_download_from_s3()

        self.catalog = pd.read_parquet(self.catalog_path)

        # Sanity: ensure required cols exist
        needed = {CATALOG_COL_ID, CATALOG_COL_TEXT}
        missing = needed - set(self.catalog.columns)
        if missing:
            raise ValueError(f"Catalog missing required columns: {missing}. "
                             f"Present: {list(self.catalog.columns)}")

        # 2) Load model
        self.model = SentenceTransformer(model_name)

        # 3) Load or build FAISS
        if os.path.exists(self.index_path):
            self.index = faiss.read_index(self.index_path)
            # Load id mapping (for reproducible ids)
            map_path = self._idmap_path()
            if os.path.exists(map_path):
                self.id_map = pd.read_parquet(map_path)
            else:
                # fallback: assume row order
                self.id_map = self.catalog[[CATALOG_COL_ID]].reset_index(drop=True)
        else:
            self._build_faiss_index()

        self.dim = self.index.d  # embedding dimension
        self._log(f"Ready in {time.time()-t0:.2f}s | catalog={len(self.catalog)} items, dim={self.dim}")

    def _idmap_path(self) -> str:
        return os.path.splitext(self.index_path)[0] + ".idmap.parquet"

    def _embed_texts(self, texts: List[str]) -> np.ndarray:
        embs = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i+self.batch_size]
            embs.append(self.model.encode(batch, convert_to_numpy=True, normalize_embeddings=True))
        return np.vstack(embs)

    def _build_faiss_index(self):
        self._log("Building FAISS index (first run)…")
        texts = self.catalog[CATALOG_COL_TEXT].astype(str).tolist()
        embs = self._embed_texts(texts)  # normalized

        dim = embs.shape[1]
        index = faiss.IndexFlatIP(dim)   # cosine via dot on normalized vectors
        index.add(embs.astype(np.float32))
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        faiss.write_index(index, self.index_path)
        self.index = index

        # persist id mapping aligned to row order
        self.id_map = self.catalog[[CATALOG_COL_ID]].reset_index(drop=True)
        self.id_map.to_parquet(self._idmap_path(), index=False)
        self._log(f"FAISS built and saved to {self.index_path}")

    def recommend(
        self,
        query: str,
        filters: Optional[Dict[str, Any]] = None,
        k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Returns top-k items with basic metadata.
        Filters: optional dict like {"field": "value"} (exact match). Expand as needed.
        """
        k = k or self.k
        # quick filtering (pre-filter catalog; for large corpora, prebuild per-segment indexes instead)
        if filters:
            mask = np.ones(len(self.catalog), dtype=bool)
            for key, val in filters.items():
                if key in self.catalog.columns:
                    mask &= (self.catalog[key] == val)
            candidates = self.catalog[mask].reset_index(drop=True)
            # If filtered set is small and we can’t search only them with FAISS easily,
            # just do global ANN and filter results after; simple path here:
        else:
            candidates = None  # using global index

        # embed query
        qvec = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
        topN = max(self.top_n, k)
        scores, idxs = self.index.search(qvec, topN)  # inner product on normalized → cosine
        idxs = idxs[0].tolist()
        scores = scores[0].tolist()

        # map to catalog rows
        rows = []
        for rank, (i, s) in enumerate(zip(idxs, scores)):
            # if using filtered subset, skip items outside filter
            if candidates is not None:
                # map global row i to ID and check filter
                item_id = self.id_map.iloc[i][CATALOG_COL_ID]
                crow = self.catalog.loc[self.catalog[CATALOG_COL_ID] == item_id]
                if crow.empty or not crow.index.any():
                    continue
                crow = crow.iloc[0]
            else:
                crow = self.catalog.iloc[i]

            
            item_id = _py(crow.get(CATALOG_COL_ID, ""))
            title   = crow.get(CATALOG_COL_TTL, "")
            url     = crow.get(CATALOG_COL_URL, None)

            rows.append({
                "id": item_id if item_id is not None else "",
                "title": "" if title is None else str(title),
                "score": float(s),
                "url": None if url is None else str(url),
            })

            if len(rows) >= k:
                break

        return rows

    def _log(self, msg: str):
        print(f"[Recommender] {msg}", flush=True)
