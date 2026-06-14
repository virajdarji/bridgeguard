# Edge-Based Agentic RAG for National Bridge Inspection Standards

## Research Plan for Publication

A fully air-gapped compliance agent that uses local PGVector to store embeddings of the official FHWA Coding Guide and cross-references tabular bridge data against federal safety definitions to autonomously flag non-compliant structures.

---

## Why This Paper Is Novel

There is **no direct prior work** combining:
1. Air-gapped / edge-deployed RAG for regulatory compliance in civil infrastructure
2. Vector search over the FHWA Coding Guide (a structured, numbered regulatory document)
3. Tabular NBI data querying against retrieved regulatory definitions
4. Autonomous compliance flagging via an agentic loop
5. Section-aware chunking as a methodological contribution for structured regulatory documents

This positions the paper at the intersection of **NLP/IR** (RAG, chunking, retrieval) and **Civil Engineering** (bridge safety, FHWA compliance) — a gap no existing work fills.

---

## Phase 1: Literature Review & Gap Analysis (Weeks 1–2)

### 1.1 Core Literature Streams

You need to survey **three distinct bodies of work** and show how your paper bridges them:

| Stream | What to Survey | Key Search Terms |
|--------|----------------|------------------|
| **RAG & Agentic AI** | RAG architectures, ReAct framework, tool-augmented LLMs, agentic RAG, multi-step reasoning | "retrieval augmented generation", "agentic RAG", "ReAct agent", "tool-use LLM" |
| **NLP for Regulatory Compliance** | AI for building codes, legal document QA, compliance automation, structured document understanding | "regulatory compliance NLP", "building code AI", "legal document RAG" |
| **Bridge Inspection & NBI** | NBI data analysis, bridge condition prediction, ML for infrastructure, FHWA coding standards | "National Bridge Inventory machine learning", "bridge condition rating prediction", "FHWA coding guide" |

### 1.2 Key Papers to Locate

- Lewis et al. (2020) — Original RAG paper
- Yao et al. (2023) — ReAct: Synergizing Reasoning and Acting
- Gao et al. (2024) — RAG survey paper
- Any papers applying LLMs/NLP to building codes (IBC) or infrastructure standards
- Papers on NBI data analysis and bridge deterioration modeling
- Papers on document chunking strategies (especially for structured/legal documents)

### 1.3 Deliverable

> [!IMPORTANT]
> Write a **Related Work** section organized into three subsections:
> 1. RAG and Agentic Architectures
> 2. NLP for Regulatory Compliance in Civil Engineering
> 3. Bridge Inspection Data and the National Bridge Inventory
> 
> End with a clear **gap statement** showing no prior work combines air-gapped RAG + structured regulatory document retrieval + tabular bridge data + autonomous compliance flagging.

---

## Phase 2: Data Acquisition & Preparation (Weeks 2–3)

### 2.1 FHWA Coding Guide (Regulatory Corpus)

**Source:** The *Recording and Coding Guide for the Structure Inventory and Appraisal of the Nation's Bridges* (FHWA)

- Download the official PDF from [FHWA Bridge website](https://www.fhwa.dot.gov/bridge/mtguide.pdf) or related FHWA pages
- Also obtain the newer **Specifications for the National Bridge Inventory (SNBI)** documents for reference
- The Coding Guide contains ~130+ data items with numbered definitions, condition rating scales, coding instructions, tables, and cross-references

**Key sections to focus on for compliance rules:**

| NBI Item | Description | Compliance Relevance |
|----------|-------------|---------------------|
| Item 58 | Deck Condition | Rating ≤ 4 → Structurally Deficient |
| Item 59 | Superstructure Condition | Rating ≤ 4 → Structurally Deficient |
| Item 60 | Substructure Condition | Rating ≤ 4 → Structurally Deficient |
| Item 62 | Culvert Condition | Rating ≤ 4 → Structurally Deficient |
| Item 67 | Structural Evaluation | Appraisal rating for sufficiency |
| Item 71 | Waterway Adequacy | Flood/scour risk |
| Item 36 | Traffic Safety Features | Guardrails, transitions, terminals |
| Item 41 | Structure Open/Posted/Closed | Operational status |
| Item 70 | Bridge Posting | Load posting requirements |

### 2.2 National Bridge Inventory Dataset (Tabular Data)

**Source:** [FHWA NBI Download Page](https://www.fhwa.dot.gov/bridge/nbi/ascii.cfm)

- Download the latest annual NBI dataset (fixed-width ASCII files, one per state)
- Alternatively, use the [NTAD/BTS portal](https://geospatial-bts-dot.hub.arcgis.com/) for CSV-formatted data
- **Scope decision:** Use a representative subset (e.g., 2–3 states with diverse bridge inventories) for experiments

**Data preparation steps:**
1. Parse fixed-width ASCII into structured CSV/Parquet format using the FHWA Record Format specification
2. Map column positions to NBI Item numbers using the data dictionary
3. Clean and validate — handle missing values, invalid codes
4. Load into PostgreSQL for the tabular query tool
5. Compute ground-truth compliance labels (e.g., Structurally Deficient = min(Item58, Item59, Item60, Item62) ≤ 4)

### 2.3 Deliverable

> [!TIP]
> Create a `data/` directory with:
> - `coding_guide/` — parsed Coding Guide text (Markdown or JSON with section structure preserved)
> - `nbi/` — cleaned tabular NBI data
> - `ground_truth/` — manually labeled compliance flags for evaluation

---

## Phase 3: System Architecture Design (Weeks 3–4)

### 3.1 Air-Gapped Stack

The entire system must run **without internet access**. All components are local:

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
│  │   🔍 vector_search(query) → Coding Guide     │   │
│  │   📊 sql_query(query) → NBI tabular data     │   │
│  │   🚩 flag_noncompliant(bridge, reason)       │   │
│  │   📝 generate_report(findings)               │   │
│  └───────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────┘
```

### 3.2 Component Selection

| Component | Choice | Rationale |
|-----------|--------|-----------|
| **LLM** | Llama 3 8B (via Ollama) | Best open-weight model at edge-viable size; strong instruction following |
| **Embedding Model** | nomic-embed-text (via Ollama) | 274 MB, 8192-token context, excellent retrieval quality |
| **Vector Store** | PostgreSQL + pgvector | ACID-compliant, stores vectors + relational data in one DB, HNSW indexing |
| **Agent Framework** | LangGraph | Stateful agent graphs, explicit tool routing, better than bare ReAct for reproducibility |
| **Orchestration** | Docker Compose | Packages Ollama + PostgreSQL + agent app for reproducible edge deployment |

### 3.3 Agent Tool Definitions

Define **four tools** the agent can invoke:

1. **`search_coding_guide(query: str, top_k: int = 5) → List[Chunk]`**
   - Embeds the query using nomic-embed-text
   - Performs cosine similarity search over pgvector
   - Returns top-k chunks with metadata (section number, item number, page)

2. **`query_bridge_data(sql: str) → DataFrame`**
   - Executes a read-only SQL query against the NBI PostgreSQL table
   - Returns tabular results (bridge records, condition ratings, etc.)

3. **`flag_noncompliant(bridge_id: str, items: dict, reason: str) → None`**
   - Records a compliance flag with the bridge identifier, violated items, and reasoning
   - Writes to a `compliance_flags` table

4. **`generate_report(bridge_ids: List[str]) → str`**
   - Aggregates all flags for specified bridges
   - Generates a structured compliance report with citations to Coding Guide sections

### 3.4 Deliverable

> [!IMPORTANT]
> Produce an **architecture diagram** (for the paper) and the corresponding `docker-compose.yml` that brings up the full stack.

---

## Phase 4: Section-Aware Chunking (Weeks 4–6) — METHODOLOGICAL CONTRIBUTION

> [!CAUTION]
> This is the **most important methodological contribution** of the paper. Naive paragraph splitting will break across the Coding Guide's numbered item structures. A section-aware approach is what reviewers will evaluate most closely.

### 4.1 The Problem

The FHWA Coding Guide has a very specific structure:
- **Items** are numbered (e.g., "Item 58 — Deck")
- Each item contains: description, coding instructions, condition rating scale (0–9), tables, cross-references to other items
- Tables define valid code values and their meanings
- Some items span multiple pages
- Cross-references (e.g., "See Item 60") create semantic dependencies

**Naive chunking fails because:**
- Fixed-size splitting (e.g., 512 tokens) will split a rating scale mid-definition (e.g., separating "Rating 4" from its description)
- Paragraph-level splitting will detach tables from their parent item
- Neither preserves the hierarchical structure (Item → Sub-section → Table → Row)

### 4.2 Proposed Chunking Strategies to Compare

Design and implement **four chunking strategies**, then empirically compare them:

#### Strategy 1: Naive Fixed-Size (Baseline)
- Split the entire document into 512-token chunks with 50-token overlap
- No awareness of document structure
- **Expected weakness:** Breaks across item boundaries, splits tables

#### Strategy 2: Recursive Character Splitting
- Use LangChain's `RecursiveCharacterTextSplitter` with separators `["\n\n", "\n", " "]`
- Respects paragraph boundaries but not item/section boundaries
- **Expected weakness:** Still splits within items

#### Strategy 3: Section-Aware (Item-Level) Chunking ⭐
- **Parse the Coding Guide into a structured tree:**
  ```
  Document
  ├── Item 1 (Structure Number)
  │   ├── Description
  │   ├── Coding Instructions
  │   └── Table (valid codes)
  ├── Item 2 (District)
  │   ├── Description
  │   └── Coding Instructions
  ...
  ├── Item 58 (Deck)
  │   ├── Description
  │   ├── Condition Rating Scale (0-9)
  │   └── Cross-references
  ```
- **Chunking rule:** Each Item becomes one chunk (or is split only at sub-section boundaries if it exceeds the max token limit)
- **Metadata attached to each chunk:**
  - `item_number`: e.g., "58"
  - `item_name`: e.g., "Deck"
  - `section_type`: e.g., "condition_rating", "coding_instruction", "table"
  - `cross_references`: e.g., ["Item 59", "Item 60"]
- **Implementation:** Regex-based parser detecting "Item XX" headers, table boundaries, and numbered subsections

#### Strategy 4: Hierarchical Parent-Child Chunking
- Build on Strategy 3 but implement a two-level index:
  - **Child chunks:** Fine-grained (e.g., individual rating definitions within an item)
  - **Parent chunks:** Full item text
- **Retrieval:** Search over child chunks for precision, but return the parent chunk to the LLM for full context
- **Metadata:** Same as Strategy 3, plus `parent_chunk_id` linkage

### 4.3 Chunking Evaluation Metrics
For each strategy, measure:

| Metric | How to Measure |
|--------|---------------|
| **Retrieval Precision@k** | For a set of compliance questions, what fraction of top-k retrieved chunks contain the correct Item? |
| **Retrieval Recall@k** | For a set of compliance questions, how many of the relevant Items appear in top-k? |
| **Chunk Integrity** | % of chunks that do NOT split across Item boundaries (manual audit of 100 random chunks) |
| **Cross-Reference Preservation** | % of chunks where a cross-referenced Item is also retrievable within top-k |
| **LLM Answer Accuracy** | End-to-end: given a compliance question + retrieved chunks, does the LLM answer correctly? |

### 4.4 Evaluation Question Set

Create a benchmark of **50–100 compliance questions** spanning:
- Simple lookup: "What does a Deck condition rating of 3 mean?"
- Cross-reference: "If a bridge has a Substructure rating of 4, is it Structurally Deficient?"
- Multi-item: "What conditions make a bridge eligible for the Highway Bridge Program?"
- Tabular: "What are the valid codes for Item 43 (Structure Type)?"
- Reasoning: "A bridge has Deck=6, Superstructure=4, Substructure=7. What is its compliance status?"

### 4.5 Deliverable

> [!IMPORTANT]
> This phase produces:
> 1. A custom parser for the FHWA Coding Guide structure
> 2. Four chunking implementations
> 3. A benchmark question set with gold answers
> 4. Comparative results table (the centerpiece of the paper's evaluation)

---

## Phase 5: Agentic Compliance Engine (Weeks 6–9)

### 5.1 Agent Architecture (ReAct + LangGraph)

Implement the compliance agent as a **stateful graph** with the following nodes:

```mermaid
graph TD
    A[Receive Bridge ID / Batch] --> B{Plan Inspection}
    B --> C[Retrieve Relevant Coding Guide Sections]
    C --> D[Query Bridge Data from NBI]
    D --> E{Reason Over Data + Regulations}
    E -->|Need More Info| C
    E -->|Need More Data| D
    E -->|Compliance Determined| F[Flag Non-Compliant / Mark Compliant]
    F --> G[Generate Report with Citations]
    G --> H[Return Results]
```

### 5.2 Agent Workflow (Single Bridge)

The agent's reasoning trace for a single bridge should look like:

```
THOUGHT: I need to check bridge #12345 for compliance. Let me first 
         retrieve the definition of "Structurally Deficient" from the 
         Coding Guide.

ACTION: search_coding_guide("structurally deficient definition condition rating")

OBSERVATION: [Chunk from Item 58-60 definitions, stating SD = any of 
             Items 58/59/60/62 rated ≤ 4]

THOUGHT: Now I need the actual condition ratings for bridge #12345.

ACTION: query_bridge_data("SELECT item_58, item_59, item_60, item_62 
                           FROM nbi_bridges WHERE bridge_id = '12345'")

OBSERVATION: item_58=6, item_59=3, item_60=7, item_62=N

THOUGHT: Item 59 (Superstructure) has a rating of 3, which is ≤ 4. 
         According to the Coding Guide, this makes the bridge 
         Structurally Deficient. Let me verify what rating 3 means.

ACTION: search_coding_guide("Item 59 Superstructure condition rating 3 
                             definition")

OBSERVATION: [Chunk: "Rating 3 - Serious condition. Loss of section, 
             deterioration..."]

THOUGHT: Confirmed. Bridge #12345 is Structurally Deficient due to 
         Item 59 = 3 (Serious condition).

ACTION: flag_noncompliant(bridge_id="12345", 
                           items={"59": 3}, 
                           reason="Superstructure rated 3 (Serious) — 
                                   Structurally Deficient per FHWA 
                                   definition (≤ 4)")
```

### 5.3 Batch Processing Mode

For the experiment, the agent processes **all bridges in a state's NBI dataset**:
1. Iterate over bridge records
2. For each bridge, run the agentic loop
3. Collect all flags
4. Compare against ground-truth labels

### 5.4 Compliance Rules to Implement

Start with these core compliance checks (expandable):

| Rule | Logic | Source |
|------|-------|--------|
| Structurally Deficient | min(Item58, Item59, Item60, Item62) ≤ 4 | 23 CFR 490.409 |
| Functionally Obsolete (legacy) | Appraisal ratings (Items 67–72) ≤ 3 | FHWA Coding Guide |
| Scour Critical | Item 113 ≤ 3 | FHWA Coding Guide |
| Fracture Critical | Item 92A = "Y" and no current inspection | FHWA Coding Guide |
| Load Posting Required | Item 70 indicates posting needed | FHWA Coding Guide |
| Bridge Closed | Item 41 = "K" | FHWA Coding Guide |

### 5.5 Deliverable

> [!IMPORTANT]
> Working agentic system that can:
> - Accept a bridge ID or batch of bridges
> - Autonomously retrieve relevant regulations
> - Query the tabular NBI data
> - Reason over the combination
> - Flag non-compliant structures with citations
> - Generate a structured compliance report

---

## Phase 6: Experimental Evaluation (Weeks 9–12)

### 6.1 Research Questions

Structure your experiments around these RQs:

- **RQ1:** How does section-aware chunking compare to naive strategies for regulatory document retrieval?
- **RQ2:** Can an agentic RAG system accurately identify non-compliant bridges autonomously?
- **RQ3:** What is the performance overhead of running this system on edge hardware (air-gapped)?
- **RQ4:** How does the system's accuracy compare to deterministic rule-based compliance checking?

### 6.2 Experiment 1: Chunking Strategy Comparison (RQ1)

| Configuration | Chunking | Embedding Model | Vector DB |
|---------------|----------|-----------------|-----------|
| Baseline-1 | Naive 512-token | nomic-embed-text | pgvector |
| Baseline-2 | Recursive splitting | nomic-embed-text | pgvector |
| **Proposed-1** | Section-aware | nomic-embed-text | pgvector |
| **Proposed-2** | Hierarchical parent-child | nomic-embed-text | pgvector |

**Metrics:** Precision@5, Recall@5, nDCG@5, Chunk Integrity, Cross-Reference Preservation

### 6.3 Experiment 2: End-to-End Compliance Accuracy (RQ2)

- **Dataset:** NBI data for 2–3 states (thousands of bridges)
- **Ground truth:** Deterministic compliance labels computed from raw NBI data
- **Metrics:**

| Metric | Definition |
|--------|-----------|
| **Accuracy** | % of bridges correctly classified as compliant/non-compliant |
| **Precision** | Of bridges flagged non-compliant, how many truly are? |
| **Recall** | Of truly non-compliant bridges, how many were flagged? |
| **F1 Score** | Harmonic mean of precision and recall |
| **Citation Accuracy** | % of flags that cite the correct Coding Guide section |
| **Reasoning Faithfulness** | Manual evaluation: does the agent's reasoning trace correctly follow the regulatory logic? |

### 6.4 Experiment 3: Edge Performance Profiling (RQ3)

Measure on representative hardware (e.g., a workstation simulating edge constraints, or actual edge device like Intel NUC / Raspberry Pi 5):

| Metric | What to Measure |
|--------|----------------|
| **Latency per bridge** | Time from input to compliance flag |
| **Throughput** | Bridges processed per hour |
| **Memory footprint** | Peak RAM usage during operation |
| **Disk footprint** | Total size of deployed system (models + DB + code) |
| **CPU/GPU utilization** | During embedding generation and LLM inference |
| **Startup time** | Cold start of the full Docker stack |

### 6.5 Experiment 4: Ablation Study (RQ4)

Compare the agentic approach against:

| System | Description |
|--------|-------------|
| **Rule-based** | Hard-coded Python rules (if Item58 ≤ 4: flag) — no LLM |
| **RAG-only (no agent)** | Single-shot: retrieve + generate answer, no tool loop |
| **Agent without vector search** | Agent uses only SQL queries, no Coding Guide retrieval |
| **Full agentic system** | All tools + section-aware chunking |

**Purpose:** Demonstrate that the agentic loop adds value beyond simple RAG, and that vector search over the Coding Guide adds value beyond hard-coded rules (especially for complex, multi-item compliance checks).

### 6.6 Deliverable

> [!IMPORTANT]
> Produce:
> - 4–5 results tables
> - Statistical significance tests (McNemar's test for classification comparisons)
> - Agent reasoning trace examples (qualitative analysis)
> - Performance profiling charts
> - Error analysis: what types of compliance checks does the agent get wrong and why?

---

## Phase 7: Paper Writing & Submission (Weeks 12–16)

### 7.1 Paper Structure

| Section | Content | Approx. Pages |
|---------|---------|---------------|
| **Abstract** | Problem, method, key results (300 words max) | — |
| **1. Introduction** | Bridge safety problem, FHWA context, why AI, contributions | 1.5 |
| **2. Related Work** | RAG architectures, NLP for compliance, NBI data analysis | 2 |
| **3. Background** | FHWA Coding Guide structure, NBI dataset, compliance definitions | 1 |
| **4. Methodology** | Section-aware chunking, agent architecture, tool definitions | 3 |
| **5. Experimental Setup** | Datasets, metrics, hardware, configurations | 1.5 |
| **6. Results & Discussion** | Chunking comparison, compliance accuracy, edge performance, ablation | 3 |
| **7. Limitations & Future Work** | Hallucination risks, scalability, SNBI transition | 0.5 |
| **8. Conclusion** | Summary of contributions | 0.5 |
| **References** | ~40–50 references | 2 |

### 7.2 Target Venues (Ranked by Fit)

| Venue | Type | Why It Fits | Timeline |
|-------|------|-------------|----------|
| **ASCE Journal of Infrastructure Systems** | Journal | Perfect domain match: infrastructure + AI + compliance | Rolling submissions, ~6 month review |
| **ACL/EMNLP Workshop** (e.g., NLP4DH, RegNLP) | Workshop | Methodological contribution (chunking + agentic RAG) for NLP audience | Annual deadlines (usually June/Sept) |
| **AAAI Workshop on AI for Infrastructure** | Workshop | AI + infrastructure intersection | Annual (usually Nov deadline) |
| **Transportation Research Record (TRR)** | Journal | Established transportation research venue | Rolling submissions |
| **Automation in Construction** | Journal | AI + civil engineering, high impact | Rolling submissions |

### 7.3 Contribution Claims

Frame your contributions as:

1. **First air-gapped agentic RAG system for FHWA bridge inspection compliance** — no prior work exists in this specific intersection
2. **Section-aware chunking methodology** for hierarchically structured regulatory documents, with empirical comparison against baselines
3. **Autonomous compliance flagging** that cross-references regulatory text with tabular inspection data via multi-step agentic reasoning
4. **Edge deployment characterization** demonstrating feasibility of running the complete stack on resource-constrained hardware
5. **Open-source reproducibility** — release code, chunking implementations, and evaluation benchmark

### 7.4 ASCE-Specific Formatting

If targeting ASCE Journal of Infrastructure Systems:
- Use author-date citation style
- Double-spaced, single-column for submission
- SI units throughout
- Abstract ≤ 300 words, single paragraph, no references/figures
- Embed figures and tables inline
- LaTeX template available via ASCE Overleaf

---

## Open Questions

> [!IMPORTANT]
> **Q1: Scope of NBI Data** — Which states should we use for experiments? Options:
> - A small state (e.g., Delaware — ~900 bridges) for rapid iteration
> - A large state (e.g., Texas — ~55,000 bridges) for scale demonstration
> - Multiple states for geographic diversity
> 
> **Recommendation:** Start with 1 small + 1 large state for development and testing, then add a third for final evaluation.

> [!IMPORTANT]
> **Q2: LLM Model Size** — Llama 3 8B is the recommended edge model, but should we also benchmark against:
> - Llama 3 70B (to show accuracy ceiling if compute were unlimited)
> - Mistral 7B (alternative edge-viable model)
> - Phi-3 Mini (even smaller edge model)
> 
> **Recommendation:** Primary experiments with Llama 3 8B; secondary comparison with 1–2 alternatives to show model sensitivity.

> [!WARNING]
> **Q3: SNBI Transition** — FHWA is transitioning from the legacy Coding Guide to the new Specifications for the National Bridge Inventory (SNBI). Should the paper:
> - Focus solely on the legacy Coding Guide (more data available, widely used)
> - Include a discussion section on SNBI readiness
> - Implement dual-mode support
> 
> **Recommendation:** Primary work on legacy Coding Guide (proven, stable), with a discussion section acknowledging SNBI transition and explaining how the architecture supports migration.

> [!IMPORTANT]
> **Q4: Human Evaluation** — For reasoning faithfulness and citation accuracy, should we:
> - Self-evaluate (faster but less credible)
> - Recruit domain experts (civil engineers / bridge inspectors)
> - Use a hybrid approach
> 
> **Recommendation:** Hybrid — self-label most, recruit 1–2 civil engineering collaborators for validation of a subset.

> [!IMPORTANT]
> **Q5: Primary Target Venue** — Should we target:
> - ASCE Journal of Infrastructure Systems (journal, longer timeline, higher prestige in civil engineering)
> - ACL/EMNLP workshop (faster turnaround, NLP audience appreciates chunking contribution)
> - Both (submit a workshop paper first, then expand to journal)
> 
> **Recommendation:** Workshop paper first (shorter, focused on chunking + agentic architecture), then expand to full journal paper with complete evaluation.

---

## Timeline Summary

```
Week  1-2:  ████████ Literature Review & Gap Analysis
Week  2-3:  ████████ Data Acquisition & Preparation
Week  3-4:  ████████ System Architecture & Stack Setup
Week  4-6:  ████████████ Section-Aware Chunking (KEY CONTRIBUTION)
Week  6-9:  ████████████████ Agentic Compliance Engine
Week  9-12: ████████████████ Experimental Evaluation
Week 12-14: ████████████ Paper Draft (v1)
Week 14-15: ████████ Revision & Internal Review
Week 15-16: ████████ Submission
```

**Total estimated timeline: ~16 weeks (4 months)**

---

## Repository Structure

```
Paper-5/
├── paper/
│   ├── main.tex                    # LaTeX manuscript
│   ├── references.bib              # Bibliography
│   ├── figures/                    # Architecture diagrams, charts
│   └── tables/                     # Results tables
├── data/
│   ├── coding_guide/               # Parsed FHWA Coding Guide
│   ├── nbi/                        # NBI tabular datasets
│   ├── benchmark/                  # Evaluation question set
│   └── ground_truth/               # Compliance labels
├── src/
│   ├── chunking/                   # 4 chunking strategy implementations
│   │   ├── naive_chunker.py
│   │   ├── recursive_chunker.py
│   │   ├── section_aware_chunker.py
│   │   └── hierarchical_chunker.py
│   ├── ingestion/                  # Document parsing & embedding pipeline
│   │   ├── coding_guide_parser.py
│   │   ├── nbi_loader.py
│   │   └── embedding_pipeline.py
│   ├── agent/                      # Agentic compliance engine
│   │   ├── tools.py                # Tool definitions
│   │   ├── graph.py                # LangGraph agent graph
│   │   └── prompts.py              # System/tool prompts
│   ├── evaluation/                 # Experiment scripts
│   │   ├── chunking_eval.py
│   │   ├── compliance_eval.py
│   │   ├── performance_profiler.py
│   │   └── ablation.py
│   └── utils/                      # Shared utilities
├── docker/
│   ├── docker-compose.yml          # Full stack deployment
│   ├── Dockerfile.agent            # Agent application
│   └── init.sql                    # Database schema
├── notebooks/                      # Analysis & visualization
│   ├── eda_nbi.ipynb
│   ├── chunking_analysis.ipynb
│   └── results_visualization.ipynb
├── requirements.txt
└── README.md
```
