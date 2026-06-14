"""
Chunking strategies package for the FHWA Coding Guide.

This package implements four chunking strategies for comparative evaluation:
1. Naive fixed-size chunking (baseline)
2. Recursive character splitting (baseline)
3. Section-aware item-level chunking (proposed)
4. Hierarchical parent-child chunking (proposed)

Each strategy produces chunks with consistent metadata for fair comparison.
"""

from src.chunking.naive_chunker import NaiveChunker
from src.chunking.recursive_chunker import RecursiveChunker
from src.chunking.section_aware_chunker import SectionAwareChunker
from src.chunking.hierarchical_chunker import HierarchicalChunker

__all__ = [
    "NaiveChunker",
    "RecursiveChunker",
    "SectionAwareChunker",
    "HierarchicalChunker",
]


def get_chunker(strategy: str, **kwargs):
    """Factory function to get a chunker by strategy name."""
    chunkers = {
        "naive": NaiveChunker,
        "recursive": RecursiveChunker,
        "section_aware": SectionAwareChunker,
        "hierarchical": HierarchicalChunker,
    }
    if strategy not in chunkers:
        raise ValueError(f"Unknown chunking strategy: {strategy}. Choose from {list(chunkers.keys())}")
    return chunkers[strategy](**kwargs)
