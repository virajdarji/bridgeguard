"""
Compliance Accuracy Evaluation (Experiment 2)

Evaluates the end-to-end accuracy of the agentic compliance system:
- Runs the agent on NBI bridge data
- Compares agent flags against ground-truth compliance labels
- Computes classification metrics (accuracy, precision, recall, F1)
- Evaluates citation accuracy and reasoning faithfulness
"""

import sys
import time
import json
from pathlib import Path

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from typing import List, Dict, Any, Optional

import pandas as pd
import numpy as np
from loguru import logger
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from src.utils.config import config
from src.utils.database import DatabaseManager
from src.agent.graph import ComplianceAgent


def run_compliance_evaluation(
    agent: ComplianceAgent,
    ground_truth_path: str | Path,
    state_code: str = "",
    max_bridges: Optional[int] = None,
    sample_seed: int = 42,
) -> Dict[str, Any]:
    """
    Run end-to-end compliance evaluation.

    Args:
        agent: Initialized ComplianceAgent.
        ground_truth_path: Path to ground truth CSV with compliance labels.
        state_code: State FIPS code for the bridges.
        max_bridges: Maximum number of bridges to evaluate (None = all).
        sample_seed: Random seed for sampling if max_bridges is set.

    Returns:
        Dict with evaluation metrics and detailed results.
    """
    # Load ground truth
    gt_df = pd.read_csv(ground_truth_path)
    logger.info(f"Loaded {len(gt_df)} ground truth records")

    # Sample if needed
    if max_bridges and max_bridges < len(gt_df):
        gt_df = gt_df.sample(n=max_bridges, random_state=sample_seed)
        logger.info(f"Sampled {max_bridges} bridges for evaluation")

    structure_numbers = gt_df["structure_number"].astype(str).tolist()

    # Run the agent on each bridge
    start_time = time.time()
    agent_results = agent.check_batch(structure_numbers, state_code=state_code)
    total_time = time.time() - start_time

    # Build predictions
    y_true = []  # Ground truth: 1 = SD, 0 = compliant
    y_pred = []  # Agent prediction: 1 = flagged SD, 0 = not flagged
    per_bridge_results = []

    for result, (_, gt_row) in zip(agent_results, gt_df.iterrows()):
        gt_sd = bool(gt_row.get("is_structurally_deficient", False))
        y_true.append(1 if gt_sd else 0)

        # Check if agent flagged as SD
        agent_sd = False
        if result.get("flags"):
            for flag in result["flags"]:
                if "structurally deficient" in flag.get("rule_name", "").lower():
                    agent_sd = True
                    break

        y_pred.append(1 if agent_sd else 0)

        per_bridge_results.append({
            "structure_number": result.get("structure_number"),
            "ground_truth_sd": gt_sd,
            "agent_flagged_sd": agent_sd,
            "correct": gt_sd == agent_sd,
            "num_flags": len(result.get("flags", [])),
            "steps": result.get("steps", 0),
            "reasoning_trace": result.get("reasoning_trace", ""),
        })

    # Compute metrics
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "total_bridges": len(y_true),
        "total_sd_true": int(y_true.sum()),
        "total_sd_predicted": int(y_pred.sum()),
        "correct_predictions": int((y_true == y_pred).sum()),
        "total_time_seconds": total_time,
        "avg_time_per_bridge_seconds": total_time / len(y_true) if len(y_true) > 0 else 0,
        "classification_report": classification_report(
            y_true, y_pred,
            target_names=["Compliant", "Structurally Deficient"],
            output_dict=True,
        ),
    }

    logger.info(
        f"\nCompliance Evaluation Results:\n"
        f"  Accuracy:  {metrics['accuracy']:.3f}\n"
        f"  Precision: {metrics['precision']:.3f}\n"
        f"  Recall:    {metrics['recall']:.3f}\n"
        f"  F1 Score:  {metrics['f1']:.3f}\n"
        f"  Total:     {metrics['total_bridges']} bridges in {total_time:.1f}s\n"
        f"  True SD:   {metrics['total_sd_true']}, Predicted SD: {metrics['total_sd_predicted']}"
    )

    return {
        "metrics": metrics,
        "per_bridge_results": per_bridge_results,
    }


def evaluate_citation_accuracy(
    per_bridge_results: List[Dict],
    ground_truth_df: pd.DataFrame,
) -> Dict[str, float]:
    """
    Evaluate whether the agent cites the correct Coding Guide sections.

    Checks if flagged bridges reference the correct NBI Item numbers
    in their reasoning traces.
    """
    correct_citations = 0
    total_flags = 0

    for result in per_bridge_results:
        if result.get("agent_flagged_sd") and result.get("reasoning_trace"):
            trace = result["reasoning_trace"]
            total_flags += 1

            # Check for correct Item references
            expected_items = ["Item 58", "Item 59", "Item 60", "Item 62"]
            found_correct = any(item in trace for item in expected_items)
            if found_correct:
                correct_citations += 1

    citation_accuracy = correct_citations / total_flags if total_flags > 0 else 0.0

    logger.info(
        f"Citation accuracy: {citation_accuracy:.1%} "
        f"({correct_citations}/{total_flags} flags with correct citations)"
    )

    return {
        "citation_accuracy": citation_accuracy,
        "correct_citations": correct_citations,
        "total_flags_evaluated": total_flags,
    }


def save_results(results: Dict, output_path: str | Path):
    """Save evaluation results to JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert numpy types for JSON serialization
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        elif isinstance(obj, (np.floating,)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=convert)

    logger.info(f"Results saved to {output_path}")


if __name__ == "__main__":
    import argparse
    import sys
    
    parser = argparse.ArgumentParser(description="Run compliance accuracy evaluation")
    parser.add_argument("--max-bridges", type=int, default=30, help="Maximum number of bridges to evaluate")
    parser.add_argument("--strategy", type=str, default="section_aware", choices=["naive", "recursive", "section_aware", "hierarchical"], help="Chunking strategy to use")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    args = parser.parse_args()
    
    project_root = Path(__file__).resolve().parent.parent.parent
    
    logger.info("Initializing Database Manager...")
    db = DatabaseManager()
    
    logger.info(f"Initializing Compliance Agent with strategy: {args.strategy}")
    agent = ComplianceAgent(db=db, experiment_id=f"eval_{args.strategy}", chunking_strategy=args.strategy)
    
    ground_truth_path = project_root / "data/ground_truth/de23_ground_truth.csv"
    if not ground_truth_path.exists():
        logger.error(f"Ground truth file not found at: {ground_truth_path}")
        sys.exit(1)
        
    logger.info(f"Starting compliance evaluation (sampling {args.max_bridges} bridges with seed {args.seed})...")
    
    eval_results = run_compliance_evaluation(
        agent=agent,
        ground_truth_path=ground_truth_path,
        state_code="",
        max_bridges=args.max_bridges,
        sample_seed=args.seed
    )
    
    # Evaluate citations
    per_bridge_results = eval_results["per_bridge_results"]
    gt_df = pd.read_csv(ground_truth_path)
    citation_metrics = evaluate_citation_accuracy(per_bridge_results, gt_df)
    
    # Merge metrics
    eval_results["metrics"].update(citation_metrics)
    
    # Save results
    output_dir = project_root / "results"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / f"compliance_eval_{args.strategy}.json"
    
    save_results(eval_results, output_path)
    logger.info("Compliance evaluation complete!")

