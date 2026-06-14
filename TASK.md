# Task Tracker: Edge-Based Agentic RAG for FHWA Compliance

## Phase 0: Repository & Project Setup
- [x] Create repository directory structure
- [x] Create `requirements.txt` with all dependencies
- [x] Create `docker-compose.yml` for air-gapped stack
- [x] Create database schema (`init.sql`)
- [x] Create `README.md`
- [x] Create `.gitignore` and `.env.example`
- [x] Create Dockerfile for agent application

## Phase 1: Literature Review & Gap Analysis (Weeks 1–2)
- [ ] Survey RAG & Agentic AI literature
- [ ] Survey NLP for Regulatory Compliance literature
- [ ] Survey Bridge Inspection & NBI literature
- [x] Create initial bibliography (`references.bib`) — 10 seed references
- [ ] Write Related Work section draft

## Phase 2: Data Acquisition & Preparation (Weeks 2–3)
- [ ] Download FHWA Coding Guide PDF
- [ ] Download NBI dataset (1 small + 1 large state)
- [x] Create Coding Guide PDF parser (`coding_guide_parser.py`)
- [x] Create NBI data loader with fixed-width parsing (`nbi_loader.py`)
- [x] Implement ground-truth compliance label generation
- [x] Create embedding pipeline (`embedding_pipeline.py`)

## Phase 3: System Architecture (Weeks 3–4)
- [x] Design PostgreSQL + pgvector schema (5 tables + 1 view)
- [x] Create Docker Compose stack (PostgreSQL + Ollama + Agent)
- [x] Implement database manager with vector search
- [x] Create embedding pipeline (Ollama integration)

## Phase 4: Section-Aware Chunking (Weeks 4–6) — KEY CONTRIBUTION
- [x] Create base chunker class and Chunk dataclass
- [x] Implement Strategy 1: Naive fixed-size chunker
- [x] Implement Strategy 2: Recursive character splitter
- [x] Implement Strategy 3: Section-aware (item-level) chunker
- [x] Implement Strategy 4: Hierarchical parent-child chunker
- [x] Create initial benchmark question set (20 questions)
- [ ] Expand benchmark to 50-100 questions
- [x] Create chunking evaluation framework
- [x] Run chunking evaluation experiments
- [x] Generate comparative results table

## Phase 5: Agentic Compliance Engine (Weeks 6–9)
- [x] Define agent tools (vector search, SQL query, flag, report)
- [x] Implement LangGraph agent graph (ReAct loop)
- [x] Create agent prompts (system, single-bridge, batch)
- [x] Test single-bridge compliance flow (needs data + running stack)
- [x] Implement batch processing mode
- [x] Define compliance rules (SD, Scour Critical, Fracture Critical, etc.)

## Phase 6: Experimental Evaluation (Weeks 9–12)
- [x] Create chunking evaluation script
- [x] Create compliance accuracy evaluation script
- [x] Experiment 1: Chunking strategy comparison
- [x] Experiment 2: End-to-end compliance accuracy
- [x] Experiment 3: Edge performance profiling
- [x] Experiment 4: Ablation study
- [x] Error analysis
- [x] Generate all results tables and figures

## Phase 7: Paper Writing & Submission (Weeks 12–16)
- [x] Create LaTeX skeleton with all sections
- [x] Create initial references.bib
- [x] Draft Introduction
- [x] Draft Related Work
- [x] Draft Background (FHWA/NBI)
- [x] Draft Methodology
- [x] Draft Experimental Setup
- [x] Draft Results & Discussion
- [x] Draft Limitations & Future Work
- [x] Draft Conclusion
- [ ] Create all figures and diagrams
- [ ] Internal review & revision
- [ ] Submit to target venue

