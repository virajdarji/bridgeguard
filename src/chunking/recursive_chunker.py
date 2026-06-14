"""
Strategy 2: Recursive Character Splitting (Baseline)

Uses a hierarchy of separators to split text at natural boundaries:
double newlines → single newlines → spaces. Better than naive
fixed-size but still unaware of the Coding Guide's item structure.

Expected weaknesses:
- Respects paragraph boundaries but not Item boundaries
- Can still split within an Item's content
- No structural metadata attached
"""

from typing import List, Optional

from src.chunking.base import BaseChunker, Chunk


class RecursiveChunker(BaseChunker):
    """
    Recursive character splitting with separator hierarchy.

    Mimics LangChain's RecursiveCharacterTextSplitter logic:
    tries to split on double-newlines first, then single newlines,
    then spaces, to keep semantically related text together.
    """

    def __init__(
        self,
        max_tokens: int = 512,
        overlap_tokens: int = 50,
        separators: Optional[List[str]] = None,
    ):
        super().__init__(max_tokens=max_tokens, overlap_tokens=overlap_tokens)
        self.separators = separators or ["\n\n\n", "\n\n", "\n", ". ", " ", ""]

    @property
    def strategy_name(self) -> str:
        return "recursive"

    def chunk(self, text: str, metadata: Optional[dict] = None) -> List[Chunk]:
        """
        Recursively split text using separator hierarchy.

        Args:
            text: Full document text.
            metadata: Optional; not used by recursive chunker.

        Returns:
            List of Chunk objects with minimal metadata.
        """
        raw_chunks = self._recursive_split(text, self.separators)

        # Merge small chunks and split oversized ones
        merged = self._merge_chunks(raw_chunks)

        chunks = []
        for i, chunk_text in enumerate(merged):
            chunk = Chunk(
                text=chunk_text.strip(),
                item_number=None,
                item_name=None,
                section_type=None,
                cross_references=[],
                chunking_strategy=self.strategy_name,
            )
            chunks.append(chunk)

        # Remove empty chunks
        chunks = [c for c in chunks if c.text.strip()]

        chunks = self._assign_token_counts(chunks)
        chunks = self._assign_indices(chunks)

        return chunks

    def _recursive_split(self, text: str, separators: List[str]) -> List[str]:
        """
        Split text using the first separator that produces segments.
        Recursively apply to segments that are still too long.
        """
        if not text.strip():
            return []

        # Base case: text fits in one chunk
        if self.count_tokens(text) <= self.max_tokens:
            return [text]

        # Try each separator in order
        for sep in separators:
            if sep == "":
                # Last resort: character-level split via token chunking
                return self._token_split(text)

            if sep in text:
                segments = text.split(sep)
                result = []
                for segment in segments:
                    if self.count_tokens(segment) <= self.max_tokens:
                        result.append(segment)
                    else:
                        # Recursively split with remaining separators
                        remaining_seps = separators[separators.index(sep) + 1:]
                        result.extend(self._recursive_split(segment, remaining_seps))
                return result

        # Fallback to token-level splitting
        return self._token_split(text)

    def _token_split(self, text: str) -> List[str]:
        """Fall back to token-level splitting for text that can't be split by separators."""
        tokens = self._tokenizer.encode(text)
        chunks = []
        start = 0
        while start < len(tokens):
            end = min(start + self.max_tokens, len(tokens))
            chunk_text = self._tokenizer.decode(tokens[start:end])
            chunks.append(chunk_text)
            start += self.max_tokens - self.overlap_tokens
            if start >= len(tokens):
                break
        return chunks

    def _merge_chunks(self, segments: List[str]) -> List[str]:
        """
        Merge small consecutive segments that together fit within max_tokens.
        This prevents having many tiny chunks.
        """
        merged = []
        current = ""

        for segment in segments:
            segment = segment.strip()
            if not segment:
                continue

            candidate = (current + "\n\n" + segment).strip() if current else segment

            if self.count_tokens(candidate) <= self.max_tokens:
                current = candidate
            else:
                if current:
                    merged.append(current)
                # Check if segment itself needs splitting
                if self.count_tokens(segment) > self.max_tokens:
                    sub_chunks = self._token_split(segment)
                    merged.extend(sub_chunks)
                    current = ""
                else:
                    current = segment

        if current:
            merged.append(current)

        return merged
