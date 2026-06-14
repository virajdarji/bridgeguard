"""
Strategy 1: Naive Fixed-Size Chunking (Baseline)

Splits the document into fixed-size token chunks with overlap.
No awareness of document structure — serves as the lower baseline
to demonstrate why section-aware chunking is needed.

Expected weaknesses:
- Breaks across NBI Item boundaries
- Splits tables and rating scales mid-definition
- Loses structural context (item numbers, section types)
"""

from typing import List, Optional

from src.chunking.base import BaseChunker, Chunk


class NaiveChunker(BaseChunker):
    """
    Fixed-size chunking with token-level overlap.
    
    This is the simplest possible chunking strategy:
    split the text into chunks of `max_tokens` tokens, with
    `overlap_tokens` overlap between consecutive chunks.
    """

    def __init__(self, max_tokens: int = 512, overlap_tokens: int = 50):
        super().__init__(max_tokens=max_tokens, overlap_tokens=overlap_tokens)

    @property
    def strategy_name(self) -> str:
        return "naive"

    def chunk(self, text: str, metadata: Optional[dict] = None) -> List[Chunk]:
        """
        Split text into fixed-size token chunks.

        Args:
            text: Full document text.
            metadata: Optional; not used by naive chunker.

        Returns:
            List of Chunk objects with no structural metadata.
        """
        tokens = self._tokenizer.encode(text)
        chunks = []
        start = 0

        while start < len(tokens):
            end = min(start + self.max_tokens, len(tokens))
            chunk_tokens = tokens[start:end]
            chunk_text = self._tokenizer.decode(chunk_tokens)

            chunk = Chunk(
                text=chunk_text,
                # No structural metadata — that's the point of this baseline
                item_number=None,
                item_name=None,
                section_type=None,
                cross_references=[],
                chunking_strategy=self.strategy_name,
            )
            chunks.append(chunk)

            # Advance with overlap
            start += self.max_tokens - self.overlap_tokens
            if start >= len(tokens):
                break

        chunks = self._assign_token_counts(chunks)
        chunks = self._assign_indices(chunks)

        return chunks
