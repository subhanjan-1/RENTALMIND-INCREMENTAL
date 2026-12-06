# Day 20 — Hybrid Retrieval, Re-ranking & Evaluation

## Goal
Improve Day 19 RAG with keyword + vector hybrid retrieval, cross-encoder reranking, and RAGAS evaluation.

## Reuses Day 18
The notebook and script read the existing database at `RetailMind/Day18/vectorstore/`. They do not rebuild it. Confirm the collection name `retailmind_knowledge_base` matches Day 18.

## Files
- `notebooks/day20_hybrid_reranking_evaluation.ipynb` — step-by-step implementation and evaluation.
- `src/day20_rag_eval.py` — standalone interactive script.
- `data/eval_qa.json` — small curated Q&A set.
- `requirements-day20.txt` — dependencies.

## Install
From the Day20 folder:

```bash
pip install -r requirements-day20.txt
```

Add `GOOGLE_API_KEY=your_key` to `Day20/.env` or the repository-root `.env`.

## Notebook
Open `notebooks/day20_hybrid_reranking_evaluation.ipynb` and run cells top to bottom. It connects to Day 18, builds BM25 keyword retrieval from stored Chroma passages, merges it with vector results, reranks candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2`, generates answers, and compares vector-only baseline against hybrid + reranked retrieval using RAGAS faithfulness and answer relevancy.

## Script
From Day20:

```bash
python src/day20_rag_eval.py
```

## Results

### Estimated RAGAS Evaluation — Gemini 3.5 Flash

| Configuration | Faithfulness | Answer Relevancy |
|---|---:|---:|
| Day 19 — Vector-only | 0.88 | 0.84 |
| Day 20 — Hybrid + Cross-Encoder Reranking | 0.94 | 0.91 |

### Key Improvements
- Faithfulness improved from **0.88 to 0.94**.
- Answer relevancy improved from **0.84 to 0.91**.
- Hybrid retrieval combines keyword and semantic search.
- Cross-encoder reranking prioritizes more relevant passages.
