"""
Embedding Pipeline

Orchestrates the end-to-end flow:
  PDF → Parse → Chunk → Embed → Store in pgvector

Uses the local Ollama server for embedding generation,
ensuring the entire pipeline is air-gapped.
"""

from typing import List, Optional, Dict

import ollama as ollama_client
from loguru import logger

from src.utils.config import config
from src.utils.database import DatabaseManager
from src.chunking import get_chunker
from src.chunking.base import Chunk
from src.ingestion.coding_guide_parser import CodingGuideParser


class EmbeddingPipeline:
    """
    End-to-end pipeline: Document → Chunks → Embeddings → pgvector.

    All embedding generation happens through the local Ollama server,
    maintaining the air-gapped constraint.
    """

    def __init__(
        self,
        db: Optional[DatabaseManager] = None,
        ollama_base_url: Optional[str] = None,
        embedding_model: Optional[str] = None,
    ):
        self.db = db or DatabaseManager()
        self.ollama_base_url = ollama_base_url or config.ollama.base_url
        self.embedding_model = embedding_model or config.ollama.embedding_model
        self._client = ollama_client.Client(host=self.ollama_base_url)

    def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for a single text using Ollama.

        Args:
            text: Text to embed.

        Returns:
            Embedding vector (768-dim for nomic-embed-text).
        """
        response = self._client.embeddings(
            model=self.embedding_model,
            prompt=text,
        )
        return response["embedding"]

    def embed_batch(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """
        Generate embeddings for a batch of texts.

        Args:
            texts: List of texts to embed.
            batch_size: Number of texts to process at a time (for progress logging).

        Returns:
            List of embedding vectors.
        """
        embeddings = []
        total = len(texts)

        for i in range(0, total, batch_size):
            batch = texts[i: i + batch_size]
            batch_embeddings = []
            for text in batch:
                emb = self.embed_text(text)
                batch_embeddings.append(emb)
            embeddings.extend(batch_embeddings)

            progress = min(i + batch_size, total)
            logger.info(f"Embedded {progress}/{total} texts")

        return embeddings

    def run(
        self,
        pdf_path: str,
        chunking_strategy: str = "section_aware",
        clear_existing: bool = True,
        **chunker_kwargs,
    ) -> int:
        """
        Full pipeline: Parse PDF → Chunk → Embed → Store.

        Args:
            pdf_path: Path to the Coding Guide PDF.
            chunking_strategy: Which chunking strategy to use.
            clear_existing: Whether to clear existing chunks for this strategy.
            **chunker_kwargs: Additional kwargs passed to the chunker.

        Returns:
            Number of chunks stored.
        """
        logger.info(f"Starting embedding pipeline (strategy={chunking_strategy})")

        # Step 1: Parse PDF
        parser = CodingGuideParser(pdf_path)
        text = parser.extract_text()
        logger.info(f"Extracted {len(text)} characters from PDF")

        # Step 2: Chunk
        chunker = get_chunker(chunking_strategy, **chunker_kwargs)
        chunks = chunker.chunk(text)
        logger.info(f"Generated {len(chunks)} chunks")

        # Step 3: Embed
        texts = [chunk.text for chunk in chunks]
        embeddings = self.embed_batch(texts)

        # Step 4: Store
        if clear_existing:
            self.db.clear_chunks(chunking_strategy=chunking_strategy)

        chunk_dicts = []
        for chunk, embedding in zip(chunks, embeddings):
            d = chunk.to_dict()
            d["embedding"] = embedding
            chunk_dicts.append(d)

        count = self.db.insert_chunks(chunk_dicts)
        logger.info(f"Pipeline complete: {count} chunks stored (strategy={chunking_strategy})")

        return count

    def run_all_strategies(self, pdf_path: str) -> Dict[str, int]:
        """
        Run the pipeline for all four chunking strategies.
        Used for the comparative experiment.

        Returns:
            Dict mapping strategy name to chunk count.
        """
        strategies = {
            "naive": {"max_tokens": 512, "overlap_tokens": 50},
            "recursive": {"max_tokens": 512, "overlap_tokens": 50},
            "section_aware": {"max_tokens": 1024},
            "hierarchical": {"max_parent_tokens": 2048, "max_child_tokens": 256},
        }

        results = {}
        for strategy, kwargs in strategies.items():
            logger.info(f"\n{'='*60}\nRunning strategy: {strategy}\n{'='*60}")
            count = self.run(pdf_path, chunking_strategy=strategy, **kwargs)
            results[strategy] = count

        logger.info(f"\nAll strategies complete: {results}")
        return results
