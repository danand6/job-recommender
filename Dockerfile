# # --- builder: install torch CPU first, then the rest (no wheels) ---
#     FROM python:3.11-slim AS builder
#     WORKDIR /build
#     COPY requirements.txt .
#     RUN pip install --upgrade pip
#     # Force CPU-only Torch and lock the resolver to it
#     RUN pip install --no-cache-dir torch==2.3.1+cpu -f https://download.pytorch.org/whl/torch_stable.html
#     # Now install everything else; pip will keep the installed torch and NOT fetch CUDA
#     RUN pip install --no-cache-dir -r requirements.txt
    
#     # --- runtime image ---
#     FROM python:3.11-slim
#     ENV PYTHONUNBUFFERED=1 PORT=8080
#     WORKDIR /app
    
#     # FAISS needs libgomp
#     RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates && \
#         rm -rf /var/lib/apt/lists/*
    
#     # Copy Python runtime from builder (includes torch + all deps)
#     COPY --from=builder /usr/local/lib/python3.11 /usr/local/lib/python3.11
#     COPY --from=builder /usr/local/bin /usr/local/bin
    
#     # App code
#     COPY app ./app
#     COPY multiple_recommend.py ./multiple_recommend.py
    
#     # Bake in a small dataset for demo
#     RUN mkdir -p /data
#     COPY catalog_sample.parquet /data/catalog.parquet
    
#     EXPOSE 8080
#     # 1 worker keeps first boot simple; you can bump later
#     CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]

# --- builder ---
    FROM python:3.11-slim AS builder
    WORKDIR /build
    COPY requirements.txt .
    RUN pip install --upgrade pip
    RUN pip install --no-cache-dir torch==2.3.1+cpu -f https://download.pytorch.org/whl/torch_stable.html
    RUN pip install --no-cache-dir -r requirements.txt
    
    # --- runtime ---
    FROM python:3.11-slim
    ENV PYTHONUNBUFFERED=1 PORT=8080
    WORKDIR /app
    RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates && rm -rf /var/lib/apt/lists/*
    COPY --from=builder /usr/local/lib/python3.11 /usr/local/lib/python3.11
    COPY --from=builder /usr/local/bin /usr/local/bin
    COPY app ./app
    COPY multiple_recommend.py ./multiple_recommend.py
    RUN mkdir -p /data
    COPY catalog_sample.parquet /data/catalog.parquet
    EXPOSE 8080
    CMD ["uvicorn","app.api:app","--host","0.0.0.0","--port","8080","--workers","1"]
    