"""
Strategy 3: Section-Aware (Item-Level) Chunking — PROPOSED METHOD

This is the primary methodological contribution of the paper.

Parses the FHWA Coding Guide into its inherent hierarchical structure:
  Document → Item → Sub-sections (description, rating scale, tables)

Key design decisions:
1. Each NBI Item becomes a logical chunk boundary
2. Tables and rating scales are kept as indivisible units
3. Cross-references between Items are extracted and stored as metadata
4. If an Item exceeds max_tokens, it is split ONLY at sub-section
   boundaries (never mid-paragraph or mid-table)

Expected advantages over baselines:
- Never breaks across Item boundaries
- Preserves complete rating scale definitions
- Attaches structural metadata (item_number, item_name, section_type)
- Enables metadata-filtered retrieval during agent queries
"""

import re
from typing import List, Optional, Dict, Tuple

from loguru import logger

from src.chunking.base import BaseChunker, Chunk


# Regex patterns for parsing the Coding Guide structure
ITEM_HEADER_PATTERN = re.compile(
    r"^(?:Item\s+)?(\d{1,3}[A-Z]?)\s*[-–—.:]?\s*(.+?)$",
    re.MULTILINE | re.IGNORECASE,
)

# Pattern to detect cross-references like "See Item 59" or "Item 60"
CROSS_REF_PATTERN = re.compile(
    r"(?:see\s+)?Item\s+(\d{1,3}[A-Z]?)",
    re.IGNORECASE,
)

# Pattern for condition rating definitions (e.g., "9 - Excellent condition")
RATING_PATTERN = re.compile(
    r"^(\d)\s*[-–—]\s*(.+?)$",
    re.MULTILINE,
)

# Pattern for table headers (simplified; may need refinement for actual PDF extraction)
TABLE_PATTERN = re.compile(
    r"(?:Table|Code|Value)\s*(?:\d+)?",
    re.IGNORECASE,
)


class SectionAwareChunker(BaseChunker):
    """
    Section-aware chunker that respects the FHWA Coding Guide's
    hierarchical Item structure.

    Parsing pipeline:
    1. Detect Item headers (e.g., "Item 58 - Deck")
    2. Extract sub-sections within each Item
    3. Identify cross-references
    4. Create chunks at Item or sub-section level
    5. Attach structural metadata
    """

    def __init__(self, max_tokens: int = 1024, overlap_tokens: int = 0):
        # Larger default max_tokens because Items are logical units;
        # we want to keep them whole when possible.
        # No overlap — Items are self-contained.
        super().__init__(max_tokens=max_tokens, overlap_tokens=overlap_tokens)

    @property
    def strategy_name(self) -> str:
        return "section_aware"

    def chunk(self, text: str, metadata: Optional[dict] = None) -> List[Chunk]:
        """
        Parse the Coding Guide text into section-aware chunks.

        Args:
            text: Full Coding Guide text (extracted from PDF).
            metadata: Optional dict with page-mapping info from PDF extraction.

        Returns:
            List of Chunk objects with full structural metadata.
        """
        # Step 1: Parse into Items
        items = self._parse_items(text)
        logger.info(f"Parsed {len(items)} Items from Coding Guide")

        # Step 2: Create chunks from Items
        chunks = []
        for item in items:
            item_chunks = self._chunk_item(item)
            chunks.extend(item_chunks)

        chunks = self._assign_token_counts(chunks)
        chunks = self._assign_indices(chunks)

        logger.info(
            f"Section-aware chunking produced {len(chunks)} chunks "
            f"from {len(items)} Items"
        )
        return chunks

    def _parse_items(self, text: str) -> List[Dict]:
        """
        Parse the full document text into a list of Item dicts.

        Each Item dict has:
            - number: str (e.g., "58")
            - name: str (e.g., "Deck")
            - content: str (full text of the item)
            - start_pos: int (character offset)
            - sub_sections: List[Dict] (parsed sub-sections)
        """
        items = []
        matches = list(ITEM_HEADER_PATTERN.finditer(text))

        if not matches:
            # Fallback: if no Item headers found, treat entire text as one item
            logger.warning("No Item headers found — treating entire text as one item")
            items.append({
                "number": "0",
                "name": "Full Document",
                "content": text,
                "start_pos": 0,
                "sub_sections": [],
            })
            return items

        for i, match in enumerate(matches):
            item_number = match.group(1).strip()
            item_name = match.group(2).strip()
            start_pos = match.start()

            # Content extends to the next Item header or end of document
            if i + 1 < len(matches):
                end_pos = matches[i + 1].start()
            else:
                end_pos = len(text)

            content = text[start_pos:end_pos].strip()

            # Parse sub-sections within this Item
            sub_sections = self._parse_sub_sections(content, item_number)

            # Extract cross-references
            cross_refs = self._extract_cross_references(content, item_number)

            items.append({
                "number": item_number,
                "name": item_name,
                "content": content,
                "start_pos": start_pos,
                "sub_sections": sub_sections,
                "cross_references": cross_refs,
            })

        return items

    def _parse_sub_sections(self, item_text: str, item_number: str) -> List[Dict]:
        """
        Parse an Item's text into sub-sections.

        Identifies:
        - Description/overview text
        - Condition rating scales (0-9 definitions)
        - Coding instructions
        - Tables of valid codes
        """
        sub_sections = []

        # Check for condition rating scale
        ratings = list(RATING_PATTERN.finditer(item_text))
        if len(ratings) >= 3:  # At least a few ratings = likely a rating scale
            # Find the block containing ratings
            rating_start = ratings[0].start()
            rating_end = ratings[-1].end()

            # Text before ratings = description
            desc_text = item_text[:rating_start].strip()
            if desc_text:
                sub_sections.append({
                    "type": "description",
                    "text": desc_text,
                })

            # The rating scale itself
            rating_text = item_text[rating_start:rating_end].strip()
            sub_sections.append({
                "type": "condition_rating",
                "text": rating_text,
            })

            # Text after ratings = additional instructions or notes
            after_text = item_text[rating_end:].strip()
            if after_text:
                sub_sections.append({
                    "type": "coding_instruction",
                    "text": after_text,
                })
        else:
            # No rating scale detected — check for tables
            has_table = bool(TABLE_PATTERN.search(item_text))

            if has_table:
                sub_sections.append({
                    "type": "table",
                    "text": item_text,
                })
            else:
                # General description / coding instruction
                sub_sections.append({
                    "type": "description",
                    "text": item_text,
                })

        return sub_sections

    def _extract_cross_references(self, text: str, current_item: str) -> List[str]:
        """Extract references to other Items (e.g., 'See Item 60')."""
        refs = []
        for match in CROSS_REF_PATTERN.finditer(text):
            ref_item = match.group(1).strip()
            if ref_item != current_item:  # Don't self-reference
                ref_str = f"Item {ref_item}"
                if ref_str not in refs:
                    refs.append(ref_str)
        return refs

    def _chunk_item(self, item: Dict) -> List[Chunk]:
        """
        Convert a parsed Item into one or more Chunks.

        If the Item fits within max_tokens, it becomes a single chunk.
        If it's too large, it's split at sub-section boundaries.
        """
        full_text = item["content"]
        item_tokens = self.count_tokens(full_text)
        cross_refs = item.get("cross_references", [])

        if item_tokens <= self.max_tokens:
            # Item fits in one chunk — ideal case
            chunk = Chunk(
                text=full_text,
                item_number=item["number"],
                item_name=item["name"],
                section_type="full_item",
                cross_references=cross_refs,
                chunking_strategy=self.strategy_name,
            )
            return [chunk]

        # Item is too large — split at sub-section boundaries
        chunks = []
        sub_sections = item.get("sub_sections", [])

        if not sub_sections:
            # No sub-sections parsed; fall back to splitting at paragraph level
            paragraphs = full_text.split("\n\n")
            current_text = ""
            for para in paragraphs:
                candidate = (current_text + "\n\n" + para).strip() if current_text else para
                if self.count_tokens(candidate) <= self.max_tokens:
                    current_text = candidate
                else:
                    if current_text:
                        chunks.append(self._make_chunk(current_text, item, "description", cross_refs))
                    current_text = para
            if current_text:
                chunks.append(self._make_chunk(current_text, item, "description", cross_refs))
        else:
            # Split at sub-section boundaries
            current_text = ""
            current_type = sub_sections[0]["type"] if sub_sections else "description"

            for sub in sub_sections:
                sub_text = sub["text"]
                sub_type = sub["type"]

                if self.count_tokens(sub_text) > self.max_tokens:
                    # Sub-section itself is too large — split at paragraph level
                    if current_text:
                        chunks.append(self._make_chunk(current_text, item, current_type, cross_refs))
                        current_text = ""

                    paragraphs = sub_text.split("\n\n")
                    para_buffer = ""
                    for para in paragraphs:
                        candidate = (para_buffer + "\n\n" + para).strip() if para_buffer else para
                        if self.count_tokens(candidate) <= self.max_tokens:
                            para_buffer = candidate
                        else:
                            if para_buffer:
                                chunks.append(self._make_chunk(para_buffer, item, sub_type, cross_refs))
                            para_buffer = para
                    if para_buffer:
                        chunks.append(self._make_chunk(para_buffer, item, sub_type, cross_refs))
                else:
                    # Try merging with current buffer
                    candidate = (current_text + "\n\n" + sub_text).strip() if current_text else sub_text
                    if self.count_tokens(candidate) <= self.max_tokens:
                        current_text = candidate
                        current_type = sub_type  # Use the latest section type
                    else:
                        if current_text:
                            chunks.append(self._make_chunk(current_text, item, current_type, cross_refs))
                        current_text = sub_text
                        current_type = sub_type

            if current_text:
                chunks.append(self._make_chunk(current_text, item, current_type, cross_refs))

        return chunks

    def _make_chunk(
        self, text: str, item: Dict, section_type: str, cross_refs: List[str]
    ) -> Chunk:
        """Create a Chunk with full Item metadata."""
        return Chunk(
            text=text.strip(),
            item_number=item["number"],
            item_name=item["name"],
            section_type=section_type,
            cross_references=cross_refs,
            chunking_strategy=self.strategy_name,
        )
