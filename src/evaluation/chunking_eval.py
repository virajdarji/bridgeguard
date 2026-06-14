"""
Chunking Strategy Evaluation (Experiment 1)

Compares the four chunking strategies on retrieval quality metrics:
- Precision@k, Recall@k, nDCG@k
- Chunk Integrity (% of chunks not split across Item boundaries)
- Cross-Reference Preservation
- End-to-end LLM answer accuracy

Uses a benchmark question set with gold-standard answers.
"""

import sys
from pathlib import Path

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from dataclasses import dataclass
import json
import time
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
from loguru import logger
from sklearn.metrics import ndcg_score

from src.utils.config import config
from src.utils.database import DatabaseManager
from src.ingestion.embedding_pipeline import EmbeddingPipeline


@dataclass
class BenchmarkQuestion:
    """A benchmark question with gold-standard answers."""
    question: str
    gold_item_numbers: List[str]   # Expected Item numbers in results
    gold_answer: str               # Expected answer text
    question_type: str             # "simple_lookup", "cross_reference", "multi_item", "reasoning"
    difficulty: str                # "easy", "medium", "hard"


def load_benchmark(filepath: str | Path) -> List[Dict]:
    """Load benchmark questions from a JSON file."""
    filepath = Path(filepath)
    with open(filepath) as f:
        questions = json.load(f)
    logger.info(f"Loaded {len(questions)} benchmark questions from {filepath.name}")
    return questions


def evaluate_retrieval(
    db: DatabaseManager,
    embedder: EmbeddingPipeline,
    questions: List[Dict],
    chunking_strategy: str,
    top_k: int = 5,
) -> Dict[str, float]:
    """
    Evaluate retrieval quality for a given chunking strategy.

    Args:
        db: Database manager with loaded chunks.
        embedder: Embedding pipeline for query encoding.
        questions: Benchmark questions with gold item numbers.
        chunking_strategy: Which strategy's chunks to search.
        top_k: Number of results to evaluate.

    Returns:
        Dict of metric names to values.
    """
    precisions = []
    recalls = []
    ndcg_scores_list = []
    latencies = []

    for q in questions:
        query = q["question"]
        gold_items = set(q["gold_item_numbers"])

        # Time the retrieval
        start = time.time()
        query_embedding = embedder.embed_text(query)
        results = db.vector_search(
            query_embedding=query_embedding,
            top_k=top_k,
            chunking_strategy=chunking_strategy,
        )
        latency = time.time() - start
        latencies.append(latency)

        # Extract retrieved item numbers
        retrieved_items = set()
        for r in results:
            if r.get("item_number"):
                retrieved_items.add(r["item_number"])

        # Precision@k: fraction of retrieved that are relevant
        if retrieved_items:
            precision = len(gold_items & retrieved_items) / len(retrieved_items)
        else:
            precision = 0.0
        precisions.append(precision)

        # Recall@k: fraction of relevant that are retrieved
        if gold_items:
            recall = len(gold_items & retrieved_items) / len(gold_items)
        else:
            recall = 1.0  # No gold items = vacuously correct
        recalls.append(recall)

        # nDCG@k: position-aware ranking quality
        if gold_items and results:
            relevance = [1 if r.get("item_number") in gold_items else 0 for r in results]
            ideal = sorted(relevance, reverse=True)
            if sum(ideal) > 0:
                ndcg = ndcg_score([ideal], [relevance])
            else:
                ndcg = 0.0
            ndcg_scores_list.append(ndcg)

    metrics = {
        "precision_at_k": np.mean(precisions),
        "recall_at_k": np.mean(recalls),
        "ndcg_at_k": np.mean(ndcg_scores_list) if ndcg_scores_list else 0.0,
        "avg_latency_ms": np.mean(latencies) * 1000,
        "median_latency_ms": np.median(latencies) * 1000,
        "num_questions": len(questions),
    }

    logger.info(
        f"Retrieval evaluation ({chunking_strategy}): "
        f"P@{top_k}={metrics['precision_at_k']:.3f}, "
        f"R@{top_k}={metrics['recall_at_k']:.3f}, "
        f"nDCG@{top_k}={metrics['ndcg_at_k']:.3f}"
    )

    return metrics


def evaluate_chunk_integrity(
    db: DatabaseManager,
    chunking_strategy: str,
) -> Dict[str, float]:
    """
    Evaluate chunk integrity — what fraction of chunks
    do NOT split across NBI Item boundaries.

    For section-aware and hierarchical chunking, this should be ~100%.
    For naive and recursive, it will be lower.
    """
    # Get all chunks for this strategy
    with db.conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, chunk_text, item_number, chunking_strategy, token_count
            FROM coding_guide_chunks
            WHERE chunking_strategy = %s
            """,
            (chunking_strategy,),
        )
        chunks = cur.fetchall()

    total_chunks = len(chunks)
    if total_chunks == 0:
        return {"chunk_integrity": 0.0, "total_chunks": 0}

    # For section-aware/hierarchical: check if item_number is set
    # (null item_number means we couldn't assign the chunk to an Item)
    chunks_with_item = sum(1 for c in chunks if c[2] is not None)

    # For naive/recursive: estimate by checking if chunk text contains
    # multiple "Item XX" headers (indicating cross-boundary splitting)
    import re
    item_pattern = re.compile(r"Item\s+\d{1,3}", re.IGNORECASE)
    multi_item_chunks = 0
    for c in chunks:
        text = c[1]
        item_matches = item_pattern.findall(text)
        unique_items = set(item_matches)
        if len(unique_items) > 1:
            multi_item_chunks += 1

    integrity = 1.0 - (multi_item_chunks / total_chunks) if total_chunks > 0 else 0.0

    metrics = {
        "chunk_integrity": integrity,
        "total_chunks": total_chunks,
        "chunks_with_item_metadata": chunks_with_item,
        "multi_item_chunks": multi_item_chunks,
        "avg_token_count": np.mean([c[4] for c in chunks if c[4]]) if chunks else 0,
    }

    logger.info(
        f"Chunk integrity ({chunking_strategy}): {integrity:.1%} "
        f"({multi_item_chunks} multi-item chunks out of {total_chunks})"
    )

    return metrics


def run_chunking_comparison(
    db: DatabaseManager,
    embedder: EmbeddingPipeline,
    benchmark_path: str | Path,
    top_k: int = 5,
) -> Dict[str, Dict[str, float]]:
    """
    Run the full chunking strategy comparison experiment.

    Returns:
        Dict mapping strategy names to their metric dictionaries.
    """
    questions = load_benchmark(benchmark_path)
    strategies = ["naive", "recursive", "section_aware", "hierarchical"]

    all_results = {}

    for strategy in strategies:
        logger.info(f"\n{'='*50}\nEvaluating strategy: {strategy}\n{'='*50}")

        # Retrieval metrics
        retrieval_metrics = evaluate_retrieval(
            db, embedder, questions, strategy, top_k
        )

        # Chunk integrity
        integrity_metrics = evaluate_chunk_integrity(db, strategy)

        # Combine
        combined = {**retrieval_metrics, **integrity_metrics}
        all_results[strategy] = combined

    # Log comparison table
    logger.info("\n\n" + "=" * 80)
    logger.info("CHUNKING STRATEGY COMPARISON RESULTS")
    logger.info("=" * 80)
    header = f"{'Strategy':<20} {'P@5':<8} {'R@5':<8} {'nDCG@5':<8} {'Integrity':<10} {'Chunks':<8}"
    logger.info(header)
    logger.info("-" * 80)
    for strategy, metrics in all_results.items():
        row = (
            f"{strategy:<20} "
            f"{metrics.get('precision_at_k', 0):<8.3f} "
            f"{metrics.get('recall_at_k', 0):<8.3f} "
            f"{metrics.get('ndcg_at_k', 0):<8.3f} "
            f"{metrics.get('chunk_integrity', 0):<10.1%} "
            f"{metrics.get('total_chunks', 0):<8}"
        )
        logger.info(row)

    return all_results


if __name__ == "__main__":
    import sys
    
    project_root = Path(__file__).resolve().parent.parent.parent
    
    logger.info("Initializing Database Manager...")
    db = DatabaseManager()
    
    logger.info("Initializing Embedding Pipeline...")
    embedder = EmbeddingPipeline(db=db)
    
    benchmark_path = project_root / "data/benchmark/benchmark_questions.json"
    if not benchmark_path.exists():
        logger.error(f"Benchmark file not found at: {benchmark_path}")
        sys.exit(1)
        
    logger.info("Starting chunking comparison...")
    results = run_chunking_comparison(db, embedder, benchmark_path, top_k=5)
    
    output_dir = project_root / "results"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "chunking_comparison_results.json"
    
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved results to {output_path}")

