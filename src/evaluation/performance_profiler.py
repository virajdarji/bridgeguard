"""
Performance Profiling (Experiment 3)

Measures latency, throughput, and hardware footprints of the Edge-Based compliance agent.
"""

import sys
import time
import json
import resource
from pathlib import Path
from typing import Dict, Any, List

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from loguru import logger
import numpy as np
import ollama

from src.utils.database import DatabaseManager
from src.ingestion.embedding_pipeline import EmbeddingPipeline
from src.agent.graph import ComplianceAgent

def profile_embedding(pipeline: EmbeddingPipeline, num_runs: int = 50) -> Dict[str, float]:
    """Measure embedding latency for a typical query."""
    test_query = "What is the condition rating threshold for structurally deficient bridges?"
    latencies = []
    
    # Warmup
    pipeline.embed_text(test_query)
    
    for _ in range(num_runs):
        start = time.time()
        pipeline.embed_text(test_query)
        latencies.append(time.time() - start)
        
    return {
        "avg_embed_latency_ms": float(np.mean(latencies) * 1000),
        "std_embed_latency_ms": float(np.std(latencies) * 1000),
        "min_embed_latency_ms": float(np.min(latencies) * 1000),
        "max_embed_latency_ms": float(np.max(latencies) * 1000),
    }

def profile_vector_search(db: DatabaseManager, pipeline: EmbeddingPipeline, num_runs: int = 50) -> Dict[str, float]:
    """Measure pgvector vector search latency."""
    test_query = "What is the condition rating threshold for structurally deficient bridges?"
    query_emb = pipeline.embed_text(test_query)
    latencies = []
    
    # Warmup
    db.vector_search(query_emb, top_k=5, chunking_strategy="section_aware")
    
    for _ in range(num_runs):
        start = time.time()
        db.vector_search(query_emb, top_k=5, chunking_strategy="section_aware")
        latencies.append(time.time() - start)
        
    return {
        "avg_search_latency_ms": float(np.mean(latencies) * 1000),
        "std_search_latency_ms": float(np.std(latencies) * 1000),
        "min_search_latency_ms": float(np.min(latencies) * 1000),
        "max_search_latency_ms": float(np.max(latencies) * 1000),
    }

def profile_llm_inference(num_runs: int = 10) -> Dict[str, float]:
    """Measure time to generate text using the local LLM."""
    prompt = "Explain what a substructure condition rating of 3 means in bridge inspection."
    latencies = []
    token_counts = []
    speeds = []
    
    for _ in range(num_runs):
        start = time.time()
        response = ollama.generate(model="llama3.1", prompt=prompt)
        elapsed = time.time() - start
        
        # Estimate token count (roughly 4 characters per token)
        text = response.get("response", "")
        tokens = len(text.split()) * 1.3  # Simple multiplier for subwords
        token_counts.append(tokens)
        latencies.append(elapsed)
        speeds.append(tokens / elapsed if elapsed > 0 else 0)
        
    return {
        "avg_inference_latency_sec": float(np.mean(latencies)),
        "avg_tokens_generated": float(np.mean(token_counts)),
        "avg_generation_speed_tps": float(np.mean(speeds)),
        "min_generation_speed_tps": float(np.min(speeds)),
        "max_generation_speed_tps": float(np.max(speeds)),
    }

def profile_agent_end_to_end(agent: ComplianceAgent, db: DatabaseManager, num_bridges: int = 5) -> Dict[str, Any]:
    """Measure overall latency and throughput for checking compliance on bridges."""
    # Retrieve some bridge IDs
    with db.conn.cursor() as cur:
        cur.execute("SELECT structure_number FROM nbi_bridges LIMIT %s", (num_bridges,))
        bridge_ids = [row[0] for row in cur.fetchall()]
        
    if not bridge_ids:
        logger.warning("No bridges found to profile end-to-end.")
        return {}
        
    latencies = []
    step_counts = []
    
    logger.info(f"Running end-to-end profiling on {len(bridge_ids)} bridges...")
    
    for bid in bridge_ids:
        start = time.time()
        res = agent.check_bridge(bid)
        elapsed = time.time() - start
        latencies.append(elapsed)
        step_counts.append(res.get("steps", 0))
        
    # Peak memory usage in MB
    peak_mem_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024) if sys.platform != 'win32' else 0
    if sys.platform == 'darwin':  # macOS RSS is in bytes
        peak_mem_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024
        
    return {
        "avg_latency_per_bridge_sec": float(np.mean(latencies)),
        "std_latency_per_bridge_sec": float(np.std(latencies)),
        "min_latency_per_bridge_sec": float(np.min(latencies)),
        "max_latency_per_bridge_sec": float(np.max(latencies)),
        "throughput_bridges_per_hour": float(3600 / np.mean(latencies) if np.mean(latencies) > 0 else 0),
        "avg_agent_steps": float(np.mean(step_counts)),
        "peak_memory_usage_mb": float(peak_mem_mb),
    }

def main():
    logger.info("Initializing Database Manager...")
    db = DatabaseManager()
    
    logger.info("Initializing Embedding Pipeline...")
    pipeline = EmbeddingPipeline(db=db)
    
    logger.info("Initializing Compliance Agent...")
    agent = ComplianceAgent(db=db, experiment_id="profiling_run", chunking_strategy="section_aware")
    
    # 1. Profile Embedding
    logger.info("Profiling embedding model...")
    embed_stats = profile_embedding(pipeline)
    
    # 2. Profile Vector Search
    logger.info("Profiling database search...")
    search_stats = profile_vector_search(db, pipeline)
    
    # 3. Profile LLM
    logger.info("Profiling LLM inference...")
    llm_stats = profile_llm_inference()
    
    # 4. Profile Agent End-to-End
    logger.info("Profiling agent end-to-end...")
    agent_stats = profile_agent_end_to_end(agent, db, num_bridges=5)
    
    results = {
        "embedding": embed_stats,
        "vector_search": search_stats,
        "llm_inference": llm_stats,
        "agent_end_to_end": agent_stats
    }
    
    # Display results
    print("\n" + "=" * 50)
    print("EDGE PERFORMANCE PROFILING RESULTS")
    print("=" * 50)
    print(f"Embedding Latency:  {embed_stats['avg_embed_latency_ms']:.2f} ms")
    print(f"Vector Search Latency: {search_stats['avg_search_latency_ms']:.2f} ms")
    print(f"LLM Generation Speed:  {llm_stats['avg_generation_speed_tps']:.2f} tokens/sec")
    if agent_stats:
        print(f"Agent Latency/Bridge:  {agent_stats['avg_latency_per_bridge_sec']:.2f} sec")
        print(f"Agent Steps/Bridge:    {agent_stats['avg_agent_steps']:.1f}")
        print(f"Agent Throughput:      {agent_stats['throughput_bridges_per_hour']:.1f} bridges/hour")
        print(f"Peak Memory Footprint: {agent_stats['peak_memory_usage_mb']:.2f} MB")
    print("=" * 50)
    
    output_dir = project_root / "results"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "edge_performance_results.json"
    
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Performance results saved to {output_path}")

if __name__ == "__main__":
    main()
