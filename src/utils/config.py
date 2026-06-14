"""
Configuration module for the FHWA Compliance Agent.
Centralizes all settings loaded from environment variables.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


@dataclass
class DatabaseConfig:
    """PostgreSQL + pgvector configuration."""
    url: str = os.getenv("DATABASE_URL", "postgresql://fhwa_agent:bridge_compliance_2024@localhost:5432/fhwa_compliance")
    pool_size: int = int(os.getenv("DB_POOL_SIZE", "5"))
    max_overflow: int = int(os.getenv("DB_MAX_OVERFLOW", "10"))


@dataclass
class OllamaConfig:
    """Local LLM and embedding model configuration."""
    base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    llm_model: str = os.getenv("LLM_MODEL", "llama3:8b")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
    embedding_dimension: int = int(os.getenv("EMBEDDING_DIMENSION", "768"))
    request_timeout: int = int(os.getenv("OLLAMA_TIMEOUT", "120"))


@dataclass
class AgentConfig:
    """Agentic compliance engine configuration."""
    top_k_retrieval: int = int(os.getenv("TOP_K_RETRIEVAL", "5"))
    max_agent_steps: int = int(os.getenv("MAX_AGENT_STEPS", "10"))
    batch_size: int = int(os.getenv("BATCH_SIZE", "50"))
    default_chunking_strategy: str = os.getenv("DEFAULT_CHUNKING_STRATEGY", "section_aware")


@dataclass
class PathConfig:
    """Project directory paths."""
    project_root: Path = Path(__file__).parent.parent.parent
    data_dir: Path = field(default=None)
    coding_guide_dir: Path = field(default=None)
    nbi_dir: Path = field(default=None)
    benchmark_dir: Path = field(default=None)
    ground_truth_dir: Path = field(default=None)
    results_dir: Path = field(default=None)

    def __post_init__(self):
        self.data_dir = self.project_root / "data"
        self.coding_guide_dir = self.data_dir / "coding_guide"
        self.nbi_dir = self.data_dir / "nbi"
        self.benchmark_dir = self.data_dir / "benchmark"
        self.ground_truth_dir = self.data_dir / "ground_truth"
        self.results_dir = self.project_root / "results"
        # Ensure directories exist
        for d in [self.coding_guide_dir, self.nbi_dir, self.benchmark_dir,
                  self.ground_truth_dir, self.results_dir]:
            d.mkdir(parents=True, exist_ok=True)


@dataclass
class Config:
    """Root configuration container."""
    db: DatabaseConfig = field(default_factory=DatabaseConfig)
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    paths: PathConfig = field(default_factory=PathConfig)
    log_level: str = os.getenv("LOG_LEVEL", "INFO")


# Singleton configuration instance
config = Config()
