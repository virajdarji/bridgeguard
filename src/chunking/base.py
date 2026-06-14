"""
Abstract base class for all chunking strategies.
Ensures consistent output format across strategies.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional
import tiktoken


@dataclass
class Chunk:
    """Represents a single document chunk with metadata."""

    # Content
    text: str

    # Structural metadata
    item_number: Optional[str] = None       # NBI item number (e.g., "58")
    item_name: Optional[str] = None         # Item name (e.g., "Deck")
    section_type: Optional[str] = None      # "description", "condition_rating", "table", etc.
    cross_references: List[str] = field(default_factory=list)

    # Hierarchical
    parent_chunk_id: Optional[int] = None   # For parent-child strategies

    # Position
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    char_start: Optional[int] = None        # Character offset in source document
    char_end: Optional[int] = None

    # Computed
    token_count: Optional[int] = None
    chunk_index: Optional[int] = None       # Order within the document

    # Strategy identifier
    chunking_strategy: str = "unknown"

    def to_dict(self) -> dict:
        """Convert to dict for database insertion."""
        return {
            "chunk_text": self.text,
            "item_number": self.item_number,
            "item_name": self.item_name,
            "section_type": self.section_type,
            "cross_references": self.cross_references if self.cross_references else None,
            "parent_chunk_id": self.parent_chunk_id,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "token_count": self.token_count,
            "chunking_strategy": self.chunking_strategy,
            "embedding": None,  # Filled later by embedding pipeline
        }


class BaseChunker(ABC):
    """
    Abstract base for all chunking strategies.

    Subclasses implement `chunk()` which takes raw document text
    and returns a list of Chunk objects.
    """

    def __init__(self, max_tokens: int = 512, overlap_tokens: int = 50):
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self._tokenizer = tiktoken.get_encoding("cl100k_base")

    @property
    @abstractmethod
    def strategy_name(self) -> str:
        """Return the strategy identifier string."""
        ...

    @abstractmethod
    def chunk(self, text: str, metadata: Optional[dict] = None) -> List[Chunk]:
        """
        Split document text into chunks.

        Args:
            text: Full document text.
            metadata: Optional metadata dict (e.g., page mappings).

        Returns:
            List of Chunk objects with metadata filled in.
        """
        ...

    def count_tokens(self, text: str) -> int:
        """Count tokens using the tiktoken tokenizer."""
        return len(self._tokenizer.encode(text))

    def _assign_token_counts(self, chunks: List[Chunk]) -> List[Chunk]:
        """Compute token counts for all chunks."""
        for chunk in chunks:
            chunk.token_count = self.count_tokens(chunk.text)
            chunk.chunking_strategy = self.strategy_name
        return chunks

    def _assign_indices(self, chunks: List[Chunk]) -> List[Chunk]:
        """Assign sequential chunk indices."""
        for i, chunk in enumerate(chunks):
            chunk.chunk_index = i
        return chunks
