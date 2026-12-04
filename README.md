# Production RAG Latency Optimization: Hybrid Search + RRF

Reducing end-to-end Retrieval-Augmented Generation (RAG) latency by **~40%** (from **~1.80s down to ~1.05s**) while improving retrieval precision on exact technical identifiers, error codes, and domain-specific queries.

![RAG Architecture Diagram](assets/architecture.png)

## Table of Contents
- [Overview](#overview)
- [System Architecture & Optimization Strategy](#system-architecture--optimization-strategy)
- [Benchmark Results](#benchmark-results)
- [Repository Structure](#repository-structure)
- [Quickstart & Local Setup](#quickstart--local-setup)
- [Sample Output](#sample-output)
- [Tech Stack](#tech-stack)
- [Build in Public Series](#build-in-public-series)

---

## Overview

In production RAG systems, relying solely on **dense vector search** creates a strict recall-latency tradeoff:

1. **Semantic Blind Spots:** Dense embeddings capture high-level conceptual intent well, but frequently miss exact error codes, SKUs, or alphanumeric IDs (e.g., `ERR_GW_5042`, `FW-9920-X`).
2. **Reranker Latency Bottleneck:** To compensate for missed exact matches, pipelines often over-fetch (`Top-50` chunks) and pass all candidates through a heavy neural **Cross-Encoder reranker**. Scoring 50 query-document pairs introduces significant CPU/GPU latency before the LLM even starts generating tokens.
3. **Bloated LLM Context Windows:** Sending excess chunks inflates prompt token counts, degrading **Time-To-First-Token (TTFT)** and increasing inference costs.

This repository provides a complete, runnable benchmark comparing the legacy **Dense + Cross-Encoder** pipeline against an optimized **Parallel Hybrid Search + Reciprocal Rank Fusion (RRF)** architecture.

---

## System Architecture & Optimization Strategy

Instead of brute-force neural reranking over 50 dense chunks, the retrieval layer is redesigned into three lightweight stages:

### 1. Parallel Hybrid Search (`Dense + BM25`)
Using concurrent execution (`ThreadPoolExecutor`), two specialized retrievers run simultaneously:
* **Dense Vector Search (`Top-15`):** Captures semantic meaning and user intent using `all-MiniLM-L6-v2`.
* **Sparse BM25 Search (`Top-15`):** Captures exact keyword matches, error codes, and domain-specific terms using `BM25Okapi`.

### 2. Mathematical Fusion with Reciprocal Rank Fusion (`RRF`)
Instead of a heavy neural cross-encoder, **RRF** merges and ranks both candidate lists mathematically in **<1ms**:

$$\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}$$

* $k = 60$ acts as a smoothing constant so high-ranking outliers from a single retriever do not overwhelm consensus results.
* Documents appearing in both semantic and keyword lists naturally surface to the top without requiring neural pairwise scoring.

### 3. Compact LLM Context (`Top-5` Fused Chunks)
Because the top 5 fused chunks capture both exact keywords and semantic intent, input context tokens sent to the LLM drop by **>60%**, substantially reducing prefill latency and Time-To-First-Token (TTFT).

---

## Benchmark Results

| Metric | Legacy Pipeline (`Dense Top-50 + Cross-Encoder`) | Optimized Pipeline (`Parallel Hybrid + RRF`) | Improvement |
| :--- | :---: | :---: | :---: |
| **Candidate Retrieval** | 50 Dense Chunks | 15 Dense + 15 Sparse (Concurrent) | **-40% candidates fetched** |
| **Reranking Stage** | Heavy Cross-Encoder Inference | Mathematical RRF (`<1ms`) | **Eliminated neural bottleneck** |
| **LLM Context Payload** | ~15 Chunks | Top-5 Fused Chunks | **-60%+ input context tokens** |
| **End-to-End Latency** | ~1.80s | ~1.05s | **~40% faster response** |

---

## Repository Structure

```text
hybrid-rag-latency-optimization/
├── assets/
│   └── architecture.png      # Handwritten system architecture comparison diagram
├── data/
│   └── sample_docs.json      # Domain-specific corpus with exact error codes & specs
├── src/
│   └── benchmark_rag.py      # Runnable benchmark comparing Legacy vs. Optimized RAG
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

---

## Quickstart & Local Setup

### 1. Clone the Repository
```bash
git clone [https://github.com/](https://github.com/)<your-username>/hybrid-rag-latency-optimization.git
cd hybrid-rag-latency-optimization
```

### 2. Create a Virtual Environment (Recommended)
```bash
python -m venv venv
source venv/bin/activate        # On Linux/macOS
# venv\Scripts\activate         # On Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Benchmark
```bash
python src/benchmark_rag.py
```

---

## Sample Output

```text
=================================================================
TEST QUERY: 'How should we handle retry logic when payment API throws ERR_GW_5042?'
=================================================================

Pipeline        : Legacy (Dense + Cross-Encoder)
Top Match ID    : DOC-101 (Expected: DOC-101)
Retrieval Time  : 312.45 ms
Context Tokens  : 615 tokens
End-to-End Time : 1285.20 ms

Pipeline        : Optimized (Parallel Hybrid + RRF)
Top Match ID    : DOC-101 (Expected: DOC-101)
Retrieval Time  : 14.80 ms
Context Tokens  : 205 tokens
End-to-End Time : 639.05 ms

-----------------------------------------------------------------
SUMMARY: End-to-End Latency reduced by 50.3% | Context Tokens reduced by 66.7%
-----------------------------------------------------------------
```
*(Note: Local execution times vary by CPU/GPU hardware; production savings scale even further with larger document corpora and hosted LLM APIs.)*

---

## Tech Stack

* **Language:** Python 3.9+
* **Dense Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`)
* **Sparse Retrieval:** `rank-bm25` (`BM25Okapi`)
* **Baseline Reranker:** `CrossEncoder` (`ms-marco-MiniLM-L-6-v2`)
* **Concurrency & Math:** `concurrent.futures`, `numpy`, `scikit-learn`

---

## Build in Public Series

This project is **Day 1** of my daily engineering series documenting practical architectural optimizations for production AI and LLM systems.

* **Focus Areas:** Information Retrieval, Hybrid Search, Latency Optimization, Multi-Agent Workflows, and Production LLM Engineering.
* **Status:** Open to full-time **AI/ML Engineer** and **Software Engineering** roles. Let's connect!
