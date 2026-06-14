"""
Ablation Study (Experiment 4)

Compares the full agentic RAG compliance system against:
1. Rule-based (deterministic python logic, no LLM)
2. RAG-only (single-shot LLM with retrieved context, no agentic tool loop)
3. Agent without Vector Search (multi-step agent with SQL query and flagging, but no Coding Guide retrieval)
4. Full Agentic RAG system
"""

import sys
import time
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from loguru import logger
import pandas as pd
import numpy as np
import ollama
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from src.utils.database import DatabaseManager
from src.ingestion.embedding_pipeline import EmbeddingPipeline
from src.agent.graph import ComplianceAgent
from src.agent.tools import ALL_TOOLS


# ===================================================
# 1. Deterministic Rule-Based Baseline
# ===================================================
def run_rule_based(db: DatabaseManager, structure_numbers: List[str]) -> List[Dict[str, Any]]:
    """Evaluates bridges deterministically using strict mathematical criteria."""
    results = []
    for s_num in structure_numbers:
        with db.conn.cursor() as cur:
            cur.execute("""
                SELECT structure_number, deck_cond, superstructure_cond, substructure_cond, culvert_cond, bridge_posting, scour_critical
                FROM nbi_bridges
                WHERE structure_number = %s
            """, (s_num,))
            row = cur.fetchone()
            
        if not row:
            results.append({
                "structure_number": s_num,
                "agent_flagged_sd": False,
                "flags": []
            })
            continue
            
        deck, super_c, sub_c, culvert, posting, scour = row[1], row[2], row[3], row[4], row[5], row[6]
        
        # Structurally Deficient check (min rating <= 4)
        ratings = []
        for r in [deck, super_c, sub_c, culvert]:
            if r and r != 'N':
                try:
                    ratings.append(int(r))
                except ValueError:
                    pass
        
        is_sd = len(ratings) > 0 and min(ratings) <= 4
        
        flags = []
        if is_sd:
            flags.append({"rule_name": "Structurally Deficient"})
            
        results.append({
            "structure_number": s_num,
            "agent_flagged_sd": is_sd,
            "flags": flags
        })
    return results


# ===================================================
# 2. RAG-Only (Single-Shot) Baseline
# ===================================================
def run_rag_only(
    db: DatabaseManager, 
    embedder: EmbeddingPipeline, 
    structure_numbers: List[str]
) -> List[Dict[str, Any]]:
    """Runs a single-shot RAG pipeline without the agentic ReAct loop."""
    results = []
    
    # Retrieve general definitions of Structurally Deficient once
    sd_query = "What condition ratings make a bridge structurally deficient?"
    query_emb = embedder.embed_text(sd_query)
    chunks = db.vector_search(query_emb, top_k=3, chunking_strategy="section_aware")
    context_text = "\n\n".join([f"Item: {c.get('item_number')}\nContent: {c.get('chunk_text')}" for c in chunks])
    
    for s_num in structure_numbers:
        # Get bridge NBI data
        with db.conn.cursor() as cur:
            cur.execute("""
                SELECT structure_number, deck_cond, superstructure_cond, substructure_cond, culvert_cond, bridge_posting, scour_critical
                FROM nbi_bridges
                WHERE structure_number = %s
            """, (s_num,))
            row = cur.fetchone()
            
        if not row:
            results.append({"structure_number": s_num, "agent_flagged_sd": False})
            continue
            
        bridge_data = f"Structure Number: {row[0]}, Deck Condition: {row[1]}, Superstructure: {row[2]}, Substructure: {row[3]}, Culvert: {row[4]}, Posting: {row[5]}, Scour: {row[6]}"
        
        prompt = f"""
You are a bridge inspector compliance validator.
Use the following FHWA Coding Guide regulatory context to check if the bridge is Structurally Deficient:

--- REGULATORY CONTEXT ---
{context_text}
-------------------------

--- BRIDGE DATA ---
{bridge_data}
------------------

Is this bridge Structurally Deficient (SD)? 
A bridge is Structurally Deficient if any of the condition ratings (Deck, Superstructure, Substructure, or Culvert) is 4 or below.
Respond with a JSON object containing:
- "is_structurally_deficient": true/false
- "reason": "brief reason citation"

JSON ONLY. Do not write markdown blocks, conversational text, or anything else.
"""
        try:
            res = ollama.generate(model="llama3.1", prompt=prompt, format="json")
            data = json.loads(res.get("response", "{}"))
            is_sd = bool(data.get("is_structurally_deficient", False))
        except Exception as e:
            logger.error(f"Error calling LLM for bridge {s_num}: {e}")
            is_sd = False
            
        results.append({
            "structure_number": s_num,
            "agent_flagged_sd": is_sd,
            "flags": [{"rule_name": "Structurally Deficient"}] if is_sd else []
        })
        
    return results


# ===================================================
# 3. Agent Without Vector Search
# ===================================================
def run_agent_no_rag(db: DatabaseManager, structure_numbers: List[str]) -> List[Dict[str, Any]]:
    """Runs the LangGraph agent with the search_coding_guide tool removed from the tools set."""
    # Filter tools to exclude search_coding_guide
    no_rag_tools = [t for t in ALL_TOOLS if t.name != "search_coding_guide"]
    
    agent = ComplianceAgent(
        db=db,
        experiment_id="ablation_no_rag",
        tools=no_rag_tools,
        max_steps=8
    )
    
    # Run the batch
    agent_results = agent.check_batch(structure_numbers)
    
    results = []
    for r in agent_results:
        agent_sd = False
        if r.get("flags"):
            for flag in r["flags"]:
                if "structurally deficient" in flag.get("rule_name", "").lower():
                    agent_sd = True
                    break
        results.append({
            "structure_number": r.get("structure_number"),
            "agent_flagged_sd": agent_sd,
            "flags": r.get("flags", [])
        })
    return results


# ===================================================
# Evaluation Runner
# ===================================================
def evaluate_method(y_true: List[int], predictions: List[Dict[str, Any]]) -> Dict[str, float]:
    y_pred = [1 if p["agent_flagged_sd"] else 0 for p in predictions]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0))
    }

def main():
    parser = argparse.ArgumentParser(description="Run compliance ablation study")
    parser.add_argument("--max-bridges", type=int, default=20, help="Number of bridges to evaluate")
    parser.add_argument("--seed", type=int, default=42, help="Sampling random seed")
    args = parser.parse_args()
    
    logger.info("Initializing Database Manager...")
    db = DatabaseManager()
    
    logger.info("Initializing Embedding Pipeline...")
    embedder = EmbeddingPipeline(db=db)
    
    ground_truth_path = project_root / "data/ground_truth/de23_ground_truth.csv"
    if not ground_truth_path.exists():
        logger.error(f"Ground truth not found at {ground_truth_path}")
        sys.exit(1)
        
    gt_df = pd.read_csv(ground_truth_path)
    sample_df = gt_df.sample(n=args.max_bridges, random_state=args.seed)
    logger.info(f"Loaded {len(gt_df)} ground truth, sampled {len(sample_df)} bridges for ablation")
    
    structure_numbers = sample_df["structure_number"].astype(str).tolist()
    y_true = [1 if bool(row.get("is_structurally_deficient", False)) else 0 for _, row in sample_df.iterrows()]
    
    # 1. Rule-Based
    logger.info("Running Deterministic Rule-Based baseline...")
    rb_res = run_rule_based(db, structure_numbers)
    rb_metrics = evaluate_method(y_true, rb_res)
    logger.info(f"Rule-Based: Accuracy={rb_metrics['accuracy']:.3f}, F1={rb_metrics['f1']:.3f}")
    
    # 2. RAG-Only (Single Shot)
    logger.info("Running RAG-Only (Single-Shot) baseline...")
    rag_res = run_rag_only(db, embedder, structure_numbers)
    rag_metrics = evaluate_method(y_true, rag_res)
    logger.info(f"RAG-Only: Accuracy={rag_metrics['accuracy']:.3f}, F1={rag_metrics['f1']:.3f}")
    
    # 3. Agent No RAG
    logger.info("Running Agent-No-RAG baseline...")
    no_rag_res = run_agent_no_rag(db, structure_numbers)
    no_rag_metrics = evaluate_method(y_true, no_rag_res)
    logger.info(f"Agent-No-RAG: Accuracy={no_rag_metrics['accuracy']:.3f}, F1={no_rag_metrics['f1']:.3f}")
    
    # 4. Full Agentic RAG
    logger.info("Running Full Agentic RAG system...")
    full_agent = ComplianceAgent(db=db, experiment_id="ablation_full_agent", chunking_strategy="section_aware")
    full_res_raw = full_agent.check_batch(structure_numbers)
    full_res = []
    for r in full_res_raw:
        agent_sd = False
        if r.get("flags"):
            for flag in r["flags"]:
                if "structurally deficient" in flag.get("rule_name", "").lower():
                    agent_sd = True
                    break
        full_res.append({"structure_number": r.get("structure_number"), "agent_flagged_sd": agent_sd})
    
    full_metrics = evaluate_method(y_true, full_res)
    logger.info(f"Full Agentic RAG: Accuracy={full_metrics['accuracy']:.3f}, F1={full_metrics['f1']:.3f}")
    
    ablation_results = {
        "rule_based": rb_metrics,
        "rag_only": rag_metrics,
        "agent_no_rag": no_rag_metrics,
        "full_agentic_rag": full_metrics
    }
    
    # Print table
    print("\n" + "=" * 60)
    print("ABLATION STUDY COMPARISON")
    print("=" * 60)
    print(f"{'Configuration':<25} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1':<10}")
    print("-" * 60)
    for name, metrics in ablation_results.items():
        print(f"{name:<25} {metrics['accuracy']:<10.3f} {metrics['precision']:<10.3f} {metrics['recall']:<10.3f} {metrics['f1']:<10.3f}")
    print("=" * 60)
    
    output_dir = project_root / "results"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "compliance_ablation_results.json"
    
    with open(output_path, "w") as f:
        json.dump(ablation_results, f, indent=2)
    logger.info(f"Ablation results saved to {output_path}")

if __name__ == "__main__":
    main()
