# Job Recommender API (FastAPI + FAISS + SBERT)

A semantic job recommendation service. Containerized with Docker, deployable to AWS App Runner via ECR. Uses Sentence-Transformers for embeddings and FAISS for ANN search.

## ✨ Features
- `/recommend` endpoint (FastAPI) returning top-K similar jobs
- FAISS vector index for fast lookups
- SBERT embeddings (CPU-only PyTorch)
- Dockerized; one-click deploy to AWS App Runner (ECR image)
- Optional S3 bootstrap for catalog + prebuilt FAISS index

## 🧱 Stack
FastAPI · faiss-cpu · sentence-transformers · pandas · pyarrow · Docker · AWS ECR · AWS App Runner · S3

## 🚀 Quickstart (local)
```bash
docker build -t reco:local .
docker run --rm -p 8080:8080 reco:local
# health
curl -s localhost:8080/health
# recommend
curl -s -X POST localhost:8080/recommend -H 'content-type: application/json' \
  -d '{"query":"machine learning engineer fintech","k":5}'
