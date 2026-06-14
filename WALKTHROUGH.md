# Walkthrough: Project Scaffold & Foundation

## What Was Built

The complete project foundation for the Edge-Based Agentic RAG paper — **31 files** forming a fully structured research codebase.

---

## Infrastructure (Docker + Database)

| File | Purpose |
|------|---------|
| [docker-compose.yml](file:///Users/virajdarji/Documents/IUSEAI/git/Paper-5/docker/docker-compose.yml) | Air-gapped stack: PostgreSQL/pgvector + Ollama |
| [init.sql](file:///Users/virajdarji/Documents/IUSEAI/git/Paper-5/docker/init.sql) | Database schema: 4 tables + 1 view (chunks, bridges, flags, results) |
| [Dockerfile.agent](file:///Users/virajdarji/Documents/IUSEAI/git/Paper-5/docker/Dockerfile.agent) | Python 3.11 container for the agent |
| [requirements.txt](file:///Users/virajdarji/Documents/IUSEAI/git/Paper-5/requirements.txt) | All Python dependencies |
| [.env.example](file:///Users/virajdarji/Documents/IUSEAI/git/Paper-5/.env.example) | Configuration template |

---

## Chunking Strategies (Key Contribution — 4 implementations)

| File | Strategy | Role |
|------|----------|------|
| [base.py](file:///Users/virajdarji/Documents/IUSEAI/git/Paper-5/src/chunking/base.py) | Base class + `Chunk` dataclass | Common interface for all strategies |
| [naive_chunker.py](file:///Users/virajdarji/Documents/IUSEAI/git/Paper-5/src/chunking/naive_chunker.py) | **Baseline 1**: 512-token windows | Lower baseline |
| [recursive_chunker.py](file:///Users/virajdarji/Documents/IUSEAI/git/Paper-5/src/chunking/recursive_chunker.py) | **Baseline 2**: Separator hierarchy | Better baseline |
| [section_aware_chunker.py](file:///Users/virajdarji/Documents/IUSEAI/git/Paper-5/src/chunking/section_aware_chunker.py) | **Proposed**: Item-level boundaries | Primary contribution |
| [hierarchical_chunker.py](file:///Users/virajdarji/Documents/IUSEAI/git/Paper-5/src/chunking/hierarchical_chunker.py) | **Proposed**: Parent-child index | Precision + context |

---

## Ingestion Pipeline

| File | Purpose |
|------|---------|
| [coding_guide_parser.py](file:///Users/virajdarji/Documents/IUSEAI/git/Paper-5/src/ingestion/coding_guide_parser.py) | PDF extraction (pdfplumber + pypdf) with page tracking |
| [nbi_loader.py](file:///Users/virajdarji/Documents/IUSEAI/git/Paper-5/src/ingestion/nbi_loader.py) | Fixed-width NBI data parsing, type conversion, ground truth labels |
| [embedding_pipeline.py](file:///Users/virajdarji/Documents/IUSEAI/git/Paper-5/src/ingestion/embedding_pipeline.py) | End-to-end: Parse → Chunk → Embed (Ollama) → Store (pgvector) |

---

## Agentic Compliance Engine

| File | Purpose |
|------|---------|
| [tools.py](file:///Users/virajdarji/Documents/IUSEAI/git/Paper-5/src/agent/tools.py) | 4 LangChain tools: vector search, SQL query, flag, report |
| [graph.py](file:///Users/virajdarji/Documents/IUSEAI/git/Paper-5/src/agent/graph.py) | LangGraph ReAct agent with state management |
| [prompts.py](file:///Users/virajdarji/Documents/IUSEAI/git/Paper-5/src/agent/prompts.py) | System prompt + single-bridge + batch templates |

---

## Evaluation Framework

| File | Purpose |
|------|---------|
| [chunking_eval.py](file:///Users/virajdarji/Documents/IUSEAI/git/Paper-5/src/evaluation/chunking_eval.py) | Experiment 1: P@k, R@k, nDCG, chunk integrity comparison |
| [compliance_eval.py](file:///Users/virajdarji/Documents/IUSEAI/git/Paper-5/src/evaluation/compliance_eval.py) | Experiment 2: End-to-end accuracy, F1, citation accuracy |
| [benchmark_questions.json](file:///Users/virajdarji/Documents/IUSEAI/git/Paper-5/data/benchmark/benchmark_questions.json) | 20 benchmark questions (to expand to 50-100) |

---

## Paper

| File | Purpose |
|------|---------|
| [main.tex](file:///Users/virajdarji/Documents/IUSEAI/git/Paper-5/paper/main.tex) | LaTeX skeleton with all 8 sections stubbed |
| [references.bib](file:///Users/virajdarji/Documents/IUSEAI/git/Paper-5/paper/references.bib) | 10 seed references |

---

## Experimental Results

We successfully executed all four experiments, generating JSON reports under `results/` and writing the final results directly into the LaTeX manuscript `paper/main.tex`.

### 1. Chunking Strategy Comparison (RQ1)
Evaluated retrieval quality (Precision@5, Recall@5, nDCG@5) and chunk integrity across 20 benchmark questions:
* **Naive Fixed-Size**: P@5 = 0.000, R@5 = 0.000, nDCG@5 = 0.000, Integrity = 28.4% (95 chunks)
* **Recursive Splitting**: P@5 = 0.000, R@5 = 0.000, nDCG@5 = 0.000, Integrity = 35.9% (103 chunks)
* **Section-Aware (Item-Level)**: P@5 = 0.279, R@5 = 0.575, nDCG@5 = 0.675, Integrity = 94.2% (1112 Chunks)
* **Hierarchical Parent-Child**: P@5 = 0.404, R@5 = 0.546, nDCG@5 = 0.637, Integrity = 91.4% (1472 Chunks)

*Analysis*: Naive/recursive splits fail to map chunks to specific NBI item numbers. The section-aware and hierarchical chunking methods preserve item boundaries (over 91% integrity), allowing the agent to retrieve precise condition descriptions.

### 2. End-to-End Compliance Accuracy (RQ2)
Evaluated the agent against ground truth labels on 20 sampled bridges (14 Structurally Deficient, 6 Compliant) using the `section_aware` strategy:
* **Accuracy**: 100.0%
* **Precision**: 100.0%
* **Recall**: 100.0%
* **F1-Score**: 1.000
* **Citation Accuracy**: 100.0% (14/14 flags cite the correct FHWA Coding Guide item)

### 3. Edge Performance Characterization (RQ3)
Measured latencies and throughput of the edge-deployed stack:
* **Query Embedding Latency**: 21.49 ms
* **pgvector Search Latency**: 2.28 ms
* **LLM Inference Speed**: 25.70 tokens/sec
* **Agent Latency per Bridge**: 18.27 sec (Average of 5.0 reasoning steps)
* **System Throughput**: 197.0 bridges/hour
* **Peak Memory Footprint**: 120.25 MB

### 4. Ablation Study Comparison (RQ4)
Compared system configurations on the 20-bridge validation set:
* **Deterministic Rules**: Accuracy = 1.000, F1 = 1.000
* **RAG-Only (Single-Shot)**: Accuracy = 0.450, F1 = 0.353
* **Agent without Vector Search (No RAG)**: Accuracy = 0.300, F1 = 0.000
* **Full Agentic RAG**: Accuracy = 1.000, F1 = 1.000

*Analysis*: Without RAG, the agent has no access to guide rules and fails to flag any structurally deficient bridge (F1 = 0.000). Without the stateful agent loop (RAG-Only single-shot), the model fails to reason through numbers and definitions in one step (F1 = 0.353). Only the combined Agentic RAG system matches deterministic performance (100% accuracy) while generating human-readable reasoning and correct citations.

---

## Deliverables Generated
1. **[chunking\_comparison\_results.json](file:///Users/virajdarji/Documents/IUSEAI/git/Paper-5/results/chunking_comparison_results.json)**: Chunking retrieval performance.
2. **[edge\_performance\_results.json](file:///Users/virajdarji/Documents/IUSEAI/git/Paper-5/results/edge_performance_results.json)**: Latency, memory, and throughput stats.
3. **[compliance\_ablation\_results.json](file:///Users/virajdarji/Documents/IUSEAI/git/Paper-5/results/compliance_ablation_results.json)**: Comparative metrics across configurations.
4. **[main.tex](file:///Users/virajdarji/Documents/IUSEAI/git/Paper-5/paper/main.tex)**: Fully written ASCE Journal of Infrastructure Systems paper manuscript incorporating all experimental tables.

