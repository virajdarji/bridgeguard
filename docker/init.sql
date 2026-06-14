-- ===================================================
-- FHWA Compliance Database Schema
-- Edge-Based Agentic RAG System
-- ===================================================
-- This script runs automatically on first PostgreSQL
-- startup via docker-entrypoint-initdb.d.
-- ===================================================

-- Enable pgvector extension for vector similarity search
CREATE EXTENSION IF NOT EXISTS vector;

-- ===================================================
-- Table: coding_guide_chunks
-- Stores parsed and embedded chunks from the FHWA
-- Recording and Coding Guide. Each chunk has its
-- text content, structural metadata, and a vector
-- embedding for similarity search.
-- ===================================================
CREATE TABLE coding_guide_chunks (
    id              SERIAL PRIMARY KEY,
    
    -- Content
    chunk_text      TEXT NOT NULL,
    
    -- Structural metadata (section-aware chunking)
    item_number     VARCHAR(10),          -- e.g., "58", "59", "60"
    item_name       VARCHAR(255),         -- e.g., "Deck", "Superstructure"
    section_type    VARCHAR(50),          -- e.g., "description", "condition_rating", "coding_instruction", "table"
    parent_chunk_id INTEGER REFERENCES coding_guide_chunks(id),  -- For hierarchical chunking
    
    -- Document position
    page_start      INTEGER,
    page_end        INTEGER,
    
    -- Cross-references to other items
    cross_references TEXT[],              -- e.g., ARRAY['Item 59', 'Item 60']
    
    -- Chunking strategy used (for experiments)
    chunking_strategy VARCHAR(50) NOT NULL,  -- "naive", "recursive", "section_aware", "hierarchical"
    
    -- Vector embedding (nomic-embed-text produces 768-dim vectors)
    embedding       vector(768),
    
    -- Metadata
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    token_count     INTEGER
);

-- HNSW index for fast approximate nearest neighbor search
-- Using cosine distance (appropriate for normalized embeddings)
CREATE INDEX idx_chunks_embedding_hnsw 
    ON coding_guide_chunks 
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Index for filtering by chunking strategy during experiments
CREATE INDEX idx_chunks_strategy ON coding_guide_chunks(chunking_strategy);

-- Index for filtering by item number
CREATE INDEX idx_chunks_item ON coding_guide_chunks(item_number);


-- ===================================================
-- Table: nbi_bridges
-- Stores parsed National Bridge Inventory data.
-- Column names follow the NBI Item numbering system.
-- Only includes items relevant to compliance checking.
-- ===================================================
CREATE TABLE nbi_bridges (
    id                  SERIAL PRIMARY KEY,
    
    -- Identification (Items 1-8)
    state_code          VARCHAR(3),           -- Item 1: State Code
    structure_number    VARCHAR(25) NOT NULL,  -- Item 8: Structure Number (unique per state)
    
    -- Location (Items 9-17)
    facility_carried    VARCHAR(50),           -- Item 6A: Features Intersected
    county_code         VARCHAR(5),            -- Item 3: County Code
    latitude            DOUBLE PRECISION,      -- Item 16: Latitude
    longitude           DOUBLE PRECISION,      -- Item 17: Longitude
    
    -- Classification (Items 26-44)
    functional_class    VARCHAR(2),            -- Item 26: Functional Classification
    year_built          INTEGER,               -- Item 27: Year Built
    lanes_on            INTEGER,               -- Item 28A: Lanes On Structure
    adt                 INTEGER,               -- Item 29: Average Daily Traffic
    design_load         VARCHAR(5),            -- Item 31: Design Load
    structure_type_main VARCHAR(5),            -- Item 43A: Structure Type (Main)
    structure_type_appr VARCHAR(5),            -- Item 43B: Structure Type (Approach)
    
    -- Operational Status
    open_posted_closed  VARCHAR(1),            -- Item 41: Structure Open/Posted/Closed
    
    -- Condition Ratings (Items 58-62) — CRITICAL FOR COMPLIANCE
    deck_cond           VARCHAR(1),            -- Item 58: Deck Condition (0-9, N)
    superstructure_cond VARCHAR(1),            -- Item 59: Superstructure Condition (0-9, N)
    substructure_cond   VARCHAR(1),            -- Item 60: Substructure Condition (0-9, N)
    channel_cond        VARCHAR(1),            -- Item 61: Channel Condition (0-9, N)
    culvert_cond        VARCHAR(1),            -- Item 62: Culvert Condition (0-9, N)
    
    -- Appraisal Ratings (Items 67-72)
    structural_eval     VARCHAR(1),            -- Item 67: Structural Evaluation
    deck_geometry       VARCHAR(1),            -- Item 68: Deck Geometry
    underclearance      VARCHAR(1),            -- Item 69: Underclearance
    bridge_posting      VARCHAR(1),            -- Item 70: Bridge Posting
    waterway_adequacy   VARCHAR(1),            -- Item 71: Waterway Adequacy
    approach_alignment  VARCHAR(1),            -- Item 72: Approach Roadway Alignment
    
    -- Safety Features (Item 36)
    bridge_railings     VARCHAR(1),            -- Item 36A: Bridge Railings
    transitions         VARCHAR(1),            -- Item 36B: Transitions
    approach_guardrail  VARCHAR(1),            -- Item 36C: Approach Guardrail
    approach_guardrail_ends VARCHAR(1),        -- Item 36D: Approach Guardrail Ends
    
    -- Inspection
    inspection_date     VARCHAR(4),            -- Item 90: Inspection Date (MMYY)
    
    -- Special Designations
    scour_critical      VARCHAR(1),            -- Item 113: Scour Critical Bridges
    fracture_critical   VARCHAR(1),            -- Item 92A: Fracture Critical Details
    
    -- Sufficiency Rating
    sufficiency_rating  DOUBLE PRECISION,      -- Item 68: Sufficiency Rating (0-100)
    
    -- Source metadata
    data_year           INTEGER,               -- Year of NBI data
    state_name          VARCHAR(50),
    
    -- Timestamps
    loaded_at           TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Index for fast lookup by structure number
CREATE UNIQUE INDEX idx_bridges_structure ON nbi_bridges(state_code, structure_number);

-- Index for condition-based queries
CREATE INDEX idx_bridges_conditions ON nbi_bridges(deck_cond, superstructure_cond, substructure_cond, culvert_cond);

-- Index for state-level queries
CREATE INDEX idx_bridges_state ON nbi_bridges(state_code);


-- ===================================================
-- Table: compliance_flags
-- Stores compliance violations flagged by the agent.
-- Each row represents one flagged issue for one bridge.
-- ===================================================
CREATE TABLE compliance_flags (
    id                  SERIAL PRIMARY KEY,
    
    -- Bridge reference
    bridge_id           INTEGER REFERENCES nbi_bridges(id),
    structure_number    VARCHAR(25) NOT NULL,
    state_code          VARCHAR(3),
    
    -- Violation details
    rule_name           VARCHAR(100) NOT NULL,   -- e.g., "Structurally Deficient"
    violated_items      JSONB NOT NULL,           -- e.g., {"59": "3"} — items and their values
    severity            VARCHAR(20),              -- "critical", "warning", "info"
    
    -- Agent reasoning
    agent_reasoning     TEXT,                     -- Full reasoning trace from the agent
    cited_sections      TEXT[],                   -- Coding Guide sections cited
    
    -- Verification
    is_correct          BOOLEAN,                  -- Ground truth comparison (NULL until evaluated)
    ground_truth_label  VARCHAR(100),             -- Expected compliance status
    
    -- Experiment metadata
    experiment_id       VARCHAR(100),             -- Which experiment run produced this flag
    chunking_strategy   VARCHAR(50),              -- Which chunking was used
    model_name          VARCHAR(100),             -- Which LLM was used
    
    -- Timestamps
    flagged_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    verified_at         TIMESTAMP
);

-- Index for experiment-level queries
CREATE INDEX idx_flags_experiment ON compliance_flags(experiment_id);

-- Index for bridge-level queries
CREATE INDEX idx_flags_bridge ON compliance_flags(structure_number, state_code);


-- ===================================================
-- Table: evaluation_results
-- Stores aggregate evaluation metrics per experiment.
-- ===================================================
CREATE TABLE evaluation_results (
    id                  SERIAL PRIMARY KEY,
    
    experiment_id       VARCHAR(100) NOT NULL,
    experiment_type     VARCHAR(50),              -- "chunking", "compliance", "ablation", "performance"
    
    -- Configuration
    chunking_strategy   VARCHAR(50),
    model_name          VARCHAR(100),
    dataset_scope       VARCHAR(100),             -- e.g., "Delaware", "Texas", "multi-state"
    
    -- Retrieval metrics (for chunking experiments)
    precision_at_5      DOUBLE PRECISION,
    recall_at_5         DOUBLE PRECISION,
    ndcg_at_5           DOUBLE PRECISION,
    chunk_integrity     DOUBLE PRECISION,         -- % chunks not split across items
    crossref_preservation DOUBLE PRECISION,       -- % cross-refs preserved
    
    -- Compliance metrics
    accuracy            DOUBLE PRECISION,
    precision_score     DOUBLE PRECISION,
    recall_score        DOUBLE PRECISION,
    f1_score            DOUBLE PRECISION,
    citation_accuracy   DOUBLE PRECISION,
    
    -- Performance metrics
    avg_latency_ms      DOUBLE PRECISION,         -- Per bridge
    throughput_per_hour  DOUBLE PRECISION,
    peak_memory_mb      DOUBLE PRECISION,
    disk_footprint_gb   DOUBLE PRECISION,
    
    -- Metadata
    num_bridges         INTEGER,
    num_questions       INTEGER,
    run_timestamp       TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    notes               TEXT
);

CREATE INDEX idx_eval_experiment ON evaluation_results(experiment_id);


-- ===================================================
-- View: bridge_compliance_summary
-- Convenient view for quick compliance status overview
-- ===================================================
CREATE VIEW bridge_compliance_summary AS
SELECT 
    b.state_code,
    b.structure_number,
    b.facility_carried,
    b.year_built,
    b.deck_cond,
    b.superstructure_cond,
    b.substructure_cond,
    b.culvert_cond,
    CASE 
        WHEN LEAST(
            NULLIF(b.deck_cond, 'N')::INTEGER,
            NULLIF(b.superstructure_cond, 'N')::INTEGER,
            NULLIF(b.substructure_cond, 'N')::INTEGER,
            NULLIF(b.culvert_cond, 'N')::INTEGER
        ) <= 4 THEN 'Structurally Deficient'
        WHEN LEAST(
            NULLIF(b.deck_cond, 'N')::INTEGER,
            NULLIF(b.superstructure_cond, 'N')::INTEGER,
            NULLIF(b.substructure_cond, 'N')::INTEGER,
            NULLIF(b.culvert_cond, 'N')::INTEGER
        ) >= 7 THEN 'Good'
        ELSE 'Fair'
    END AS condition_category,
    b.scour_critical,
    b.sufficiency_rating,
    COUNT(cf.id) AS num_flags
FROM nbi_bridges b
LEFT JOIN compliance_flags cf ON b.structure_number = cf.structure_number 
    AND b.state_code = cf.state_code
GROUP BY b.id;
