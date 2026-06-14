"""
Strategy 4: Hierarchical Parent-Child Chunking — PROPOSED METHOD

Builds on the section-aware chunker (Strategy 3) with a two-level index:
  - Child chunks: Fine-grained (individual rating definitions, sub-sections)
  - Parent chunks: Full Item text

Retrieval strategy:
  1. Search over child chunks for high-precision matching
  2. When a child matches, also return its parent chunk to the LLM
     for full contextual understanding

This addresses the precision-vs-context tradeoff:
  - Small chunks → better retrieval precision (less noise)
  - Large chunks → better LLM comprehension (full context)
  - Parent-child → both benefits simultaneously

Expected advantages:
  - Highest retrieval precision (searching small, specific chunks)
  - Full context for LLM reasoning (parent chunk provides the bigger picture)
  - All metadata from section-aware chunking is preserved
"""

from typing import List, Optional, Dict

from loguru import logger

from src.chunking.base import BaseChunker, Chunk
from src.chunking.section_aware_chunker import (
    SectionAwareChunker,
    RATING_PATTERN,
    CROSS_REF_PATTERN,
)


class HierarchicalChunker(BaseChunker):
    """
    Two-level hierarchical chunker: parent Items + child sub-sections.

    Produces two types of chunks:
    1. Parent chunks: Full Item text (for context delivery to LLM)
    2. Child chunks: Individual sub-sections/rating definitions
       (for precise retrieval matching)

    Child chunks carry a `parent_chunk_id` reference.
    At retrieval time, the system searches children but returns
    the corresponding parent to the LLM.
    """

    def __init__(
        self,
        max_parent_tokens: int = 2048,
        max_child_tokens: int = 256,
        overlap_tokens: int = 0,
    ):
        super().__init__(max_tokens=max_child_tokens, overlap_tokens=overlap_tokens)
        self.max_parent_tokens = max_parent_tokens
        self.max_child_tokens = max_child_tokens
        # Use section-aware chunker for initial parsing
        self._section_chunker = SectionAwareChunker(max_tokens=max_parent_tokens)

    @property
    def strategy_name(self) -> str:
        return "hierarchical"

    def chunk(self, text: str, metadata: Optional[dict] = None) -> List[Chunk]:
        """
        Create hierarchical parent-child chunks.

        Args:
            text: Full Coding Guide text.
            metadata: Optional page mapping metadata.

        Returns:
            List of Chunks — both parent and child chunks interleaved.
            Parent chunks have section_type="parent".
            Child chunks have parent_chunk_id set.
        """
        # Step 1: Parse items using the section-aware parser
        items = self._section_chunker._parse_items(text)
        logger.info(f"Hierarchical chunker: parsed {len(items)} Items")

        all_chunks = []
        parent_index = 0  # Track parent chunk indices for ID assignment

        for item in items:
            # Create parent chunk (full Item text)
            parent_text = item["content"]
            cross_refs = item.get("cross_references", [])

            # If parent is too large, split at sub-section level
            # but each split still acts as a "parent"
            parent_segments = self._split_if_oversized(parent_text, self.max_parent_tokens)

            for seg_text in parent_segments:
                parent_chunk = Chunk(
                    text=seg_text,
                    item_number=item["number"],
                    item_name=item["name"],
                    section_type="parent",
                    cross_references=cross_refs,
                    chunking_strategy=self.strategy_name,
                )
                all_chunks.append(parent_chunk)
                parent_idx = len(all_chunks) - 1  # Index in the list (not DB ID yet)

                # Create child chunks from this parent
                children = self._create_children(
                    seg_text, item, cross_refs, parent_idx
                )
                all_chunks.extend(children)

        all_chunks = self._assign_token_counts(all_chunks)
        all_chunks = self._assign_indices(all_chunks)

        num_parents = sum(1 for c in all_chunks if c.section_type == "parent")
        num_children = len(all_chunks) - num_parents
        logger.info(
            f"Hierarchical chunking: {num_parents} parent chunks, "
            f"{num_children} child chunks ({len(all_chunks)} total)"
        )

        return all_chunks

    def _create_children(
        self, parent_text: str, item: Dict, cross_refs: List[str], parent_idx: int
    ) -> List[Chunk]:
        """
        Create fine-grained child chunks from a parent's text.

        Children are created from:
        1. Individual condition rating definitions (e.g., "9 - Excellent condition")
        2. Paragraph-level splits for description text
        3. Table rows (if detectable)
        """
        children = []

        # Try to extract individual rating definitions
        ratings = list(RATING_PATTERN.finditer(parent_text))
        if len(ratings) >= 3:
            # Group consecutive ratings and include surrounding context
            for i, match in enumerate(ratings):
                rating_num = match.group(1)
                rating_desc = match.group(2).strip()

                # Build child text with item context prefix
                child_text = (
                    f"Item {item['number']} ({item['name']}) — "
                    f"Condition Rating {rating_num}: {rating_desc}"
                )

                child = Chunk(
                    text=child_text,
                    item_number=item["number"],
                    item_name=item["name"],
                    section_type=f"rating_{rating_num}",
                    cross_references=cross_refs,
                    parent_chunk_id=parent_idx,  # Temporary index; updated after DB insert
                    chunking_strategy=self.strategy_name,
                )
                children.append(child)

            # Also create a child for the description text (before ratings)
            first_rating_pos = ratings[0].start()
            desc_text = parent_text[:first_rating_pos].strip()
            if desc_text and self.count_tokens(desc_text) > 20:
                child = Chunk(
                    text=desc_text,
                    item_number=item["number"],
                    item_name=item["name"],
                    section_type="description",
                    cross_references=cross_refs,
                    parent_chunk_id=parent_idx,
                    chunking_strategy=self.strategy_name,
                )
                children.append(child)

            # After-ratings text (coding instructions, notes)
            last_rating_end = ratings[-1].end()
            after_text = parent_text[last_rating_end:].strip()
            if after_text and self.count_tokens(after_text) > 20:
                child = Chunk(
                    text=after_text,
                    item_number=item["number"],
                    item_name=item["name"],
                    section_type="coding_instruction",
                    cross_references=cross_refs,
                    parent_chunk_id=parent_idx,
                    chunking_strategy=self.strategy_name,
                )
                children.append(child)

        else:
            # No rating scale — split into paragraph-level children
            paragraphs = parent_text.split("\n\n")
            current_child = ""

            for para in paragraphs:
                para = para.strip()
                if not para:
                    continue

                candidate = (current_child + "\n\n" + para) if current_child else para

                if self.count_tokens(candidate) <= self.max_child_tokens:
                    current_child = candidate
                else:
                    if current_child and self.count_tokens(current_child) > 20:
                        child = Chunk(
                            text=current_child,
                            item_number=item["number"],
                            item_name=item["name"],
                            section_type="description",
                            cross_references=cross_refs,
                            parent_chunk_id=parent_idx,
                            chunking_strategy=self.strategy_name,
                        )
                        children.append(child)
                    current_child = para

            if current_child and self.count_tokens(current_child) > 20:
                child = Chunk(
                    text=current_child,
                    item_number=item["number"],
                    item_name=item["name"],
                    section_type="description",
                    cross_references=cross_refs,
                    parent_chunk_id=parent_idx,
                    chunking_strategy=self.strategy_name,
                )
                children.append(child)

        return children

    def _split_if_oversized(self, text: str, max_tokens: int) -> List[str]:
        """Split text into segments if it exceeds max_tokens."""
        if self.count_tokens(text) <= max_tokens:
            return [text]

        # Split at double-newline boundaries
        paragraphs = text.split("\n\n")
        segments = []
        current = ""

        for para in paragraphs:
            candidate = (current + "\n\n" + para).strip() if current else para
            if self.count_tokens(candidate) <= max_tokens:
                current = candidate
            else:
                if current:
                    segments.append(current)
                current = para

        if current:
            segments.append(current)

        return segments
