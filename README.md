# Edge-Based Agentic RAG for National Bridge Inspection Standards

> A fully air-gapped compliance agent that uses local PGVector to store embeddings of the official FHWA Coding Guide and cross-references tabular bridge data against federal safety definitions to autonomously flag non-compliant structures.

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                   Edge Device                        │
│                                                     │
│  ┌──────────────┐    ┌──────────────────────────┐   │
│  │   Ollama     │    │    PostgreSQL + pgvector  │   │
│  │  ┌────────┐  │    │  ┌────────────────────┐  │   │
│  │  │ LLM    │  │    │  │ coding_guide_chunks│  │   │
│  │  │(Llama3)│  │    │  │   (text + vectors) │  │   │
│  │  ├────────┤  │    │  ├────────────────────┤  │   │
│  │  │Embedder│  │    │  │   nbi_bridges      │  │   │
│  │  │(nomic) │  │    │  │   (tabular data)   │  │   │
│  │  └────────┘  │    │  └────────────────────┘  │   │
│  └──────┬───────┘    └───────────┬──────────────┘   │
│         │                        │                   │
│  ┌──────┴────────────────────────┴──────────────┐   │
│  │          Agentic Compliance Engine            │   │
│  │          (LangGraph / ReAct Loop)             │   │
│  │                                               │   │
│  │  Tools:                                       │   │
│  │   🔍 search_coding_guide → Vector Search      │   │
│  │   📊 query_bridge_data   → SQL Query          │   │
│  │   🚩 flag_noncompliant   → Record Violation   │   │
│  │   📝 generate_report     → Compliance Report  │   │
│  └───────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────┘
```

## 🔬 Research Contributions

1. **First air-gapped agentic RAG system** for FHWA bridge inspection compliance
2. **Section-aware chunking methodology** for hierarchically structured regulatory documents
3. **Autonomous compliance flagging** cross-referencing regulatory text with tabular inspection data
4. **Edge deployment characterization** on resource-constrained hardware

## 📦 Prerequisites

- Docker & Docker Compose
- Python 3.11+
- ~16 GB RAM (for Ollama + PostgreSQL)
- ~10 GB disk space (models + data)

## 🚀 Quick Start

### 1. Start the infrastructure

```bash
cd docker
docker compose up -d
```

### 2. Pull the models (one-time)

```bash
# Embedding model (~274 MB)
docker exec fhwa-ollama ollama pull nomic-embed-text

# LLM (~4.7 GB)
docker exec fhwa-ollama ollama pull llama3:8b
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Ingest the Coding Guide

```bash
python -m src.ingestion.embedding_pipeline \
    --pdf data/coding_guide/coding_guide.pdf \
    --strategy section_aware
```

### 5. Load NBI data

```bash
python -m src.ingestion.nbi_loader \
    --file data/nbi/DE24.txt \
    --year 2024
```

### 6. Run compliance checks

```bash
python -m src.agent.main \
    --state DE \
    --experiment-id exp_01
```

## 📊 Experiments

### Chunking Strategy Comparison
```bash
python -m src.evaluation.chunking_eval \
    --benchmark data/benchmark/benchmark_questions.json
```

### Compliance Accuracy Evaluation
```bash
python -m src.evaluation.compliance_eval \
    --ground-truth data/ground_truth/de_ground_truth.csv
```

## 📁 Project Structure

```
Paper-5/
├── paper/              # LaTeX manuscript
├── data/               # Data files
│   ├── coding_guide/   # FHWA Coding Guide (PDF + parsed)
│   ├── nbi/            # NBI bridge data files
│   ├── benchmark/      # Evaluation question set
│   └── ground_truth/   # Compliance labels
├── src/
│   ├── chunking/       # 4 chunking strategy implementations
│   ├── ingestion/      # PDF parsing, NBI loading, embedding
│   ├── agent/          # LangGraph compliance agent
│   ├── evaluation/     # Experiment scripts
│   └── utils/          # Config, database utilities
├── docker/             # Docker Compose stack
├── notebooks/          # Analysis & visualization
└── requirements.txt
```

## 📝 Target Venues

- **ASCE Journal of Infrastructure Systems** (primary)
- **ACL/EMNLP Workshop** (secondary — NLP methodology focus)

## 📄 License

Research code — see paper for citation information.
