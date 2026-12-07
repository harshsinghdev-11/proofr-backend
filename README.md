---
title: Proofr Backend
emoji: 🤝
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
python_version: "3.12"
startup_duration_timeout: 30m
short_description: Match CV PDFs to startup founders via MongoDB
---

# Proofr Backend

> **Note:** This repository contains the backend code that talks to the client. For the founder-email pipeline, visit https://github.com/harshsinghdev-11/proofr-assignement-emailengine.

Simple Gradio + MongoDB backend that matches a user's PDF CV to startup founders and drafts personalized outreach emails.

## Workflow

1. **Upload CV (PDF):** `/match_cv` reads the PDF with `pymupdf4llm` and extracts `education`, `companies`, `skills`, and `interests`.
2. **Embed Profile:** `sentence-transformers/all-MiniLM-L6-v2` turns the CV text into a 384-dim vector and saves the profile to MongoDB (`userProfiles`).
3. **Find & Rank Founders:** Searches MongoDB `founders` using Atlas `$vectorSearch` (with automatic `find()` fallback) and scores each founder by **75% fact overlap + 25% semantic similarity**.
4. **Draft Email:** `/draft_email` uses `Qwen/Qwen2.5-0.5B-Instruct` on ZeroGPU to write a short personalized email grounded in shared facts and the founder's profile.

## Setup

### Run locally (`uv`)

```bash
cd proofr-backend
uv sync
cp .env.example .env   # add your MONGO_URI and MONGO_DB_NAME=proofr
uv run python app.py
```

Seed demo emails and missing founder embeddings in MongoDB (one-time):

```bash
uv run python scripts/seed_demo_emails.py
```

### Deploy on Hugging Face Spaces (ZeroGPU)

1. Create a **Gradio** Space with **ZeroGPU (`zero-a10g`)** hardware (free tier).
2. Add **Space Settings → Secrets**:
   - `MONGO_URI` (required)
   - `MONGO_DB_NAME` (default `proofr`)
3. Upload `proofr-backend/` (`.huggingfaceignore` skips `.venv`, `.env`, `tests`, and `scripts`).
4. The Space installs `requirements.txt` and runs `app.py`.



## RAG Evaluation Results

Tested with real `all-MiniLM-L6-v2` embeddings and MongoDB `founders` (4 founder profiles, 384-dim normalized vectors):

| Check | Result |
|---|---|
| Offline unit & regression tests (`uv run pytest`) | **15 / 15 passed** |
| Live Top-1 Accuracy (4 persona CVs) | **4 / 4 (100%)** |
| Mean Reciprocal Rank (MRR) | **1.000** |
| MongoDB Vector Search | **Atlas `$vectorSearch` active** |
| Warm query speed | **~0.8–1.0s per CV** |

Re-run anytime:

```bash
uv run pytest -v
uv run python scripts/eval_rag_pipeline.py
```
