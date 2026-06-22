"""
Rigorous Compliance Evaluation Framework (Phase 8)

Replaces the original 20-bridge evaluation with a statistically rigorous
framework supporting:
1. Full-inventory evaluation (all bridges in a state)
2. Stratified sampling for large inventories
3. K-fold stratified cross-validation
4. McNemar's test for statistical significance
5. Wilson score confidence intervals
6. Per-class metrics breakdown
7. Error analysis with reasoning trace capture

Usage:
    python -m src.evaluation.rigorous_eval \\
        --state DE \\
        --nbi-file data/nbi/de23.txt \\
        --ground-truth data/ground_truth/de23_ground_truth.csv \\
        --output results/de23_full_eval.json \\
        --strategy section_aware

    # With cross-validation:
    python -m src.evaluation.rigorous_eval \\
        --state DE --ground-truth data/ground_truth/de23_ground_truth.csv \\
        --cross-validate --n-folds 5 \\
        --output results/de23_cv_results.json
"""

import sys
import time
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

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
from sklearn.model_selection import StratifiedKFold

from src.utils.config import config
from src.utils.database import DatabaseManager
from src.agent.graph import ComplianceAgent


# ===================================================
# Statistical Utility Functions
# ===================================================

def wilson_score_interval(
    successes: int, total: int, confidence: float = 0.95
) -> Tuple[float, float]:
    """
    Compute Wilson score confidence interval for a proportion.

    More robust than the normal approximation, especially for proportions
    near 0 or 1 and small samples.

    Args:
        successes: Number of successes (correct predictions).
        total: Total number of trials.
        confidence: Confidence level (default 0.95 for 95% CI).

    Returns:
        Tuple of (lower_bound, upper_bound).
    """
    if total == 0:
        return (0.0, 0.0)

    from scipy import stats

    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    p_hat = successes / total

    denominator = 1 + z**2 / total
    centre = (p_hat + z**2 / (2 * total)) / denominator
    margin = z * np.sqrt((p_hat * (1 - p_hat) + z**2 / (4 * total)) / total) / denominator

    lower = max(0.0, centre - margin)
    upper = min(1.0, centre + margin)
    return (round(lower, 4), round(upper, 4))


def mcnemar_test(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
) -> Dict[str, float]:
    """
    McNemar's test for comparing two classifiers on the same dataset.

    Tests whether the two classifiers make different errors.

    Args:
        y_true: Ground truth labels.
        y_pred_a: Predictions from classifier A.
        y_pred_b: Predictions from classifier B.

    Returns:
        Dict with chi2 statistic, p-value, and interpretation.
    """
    from scipy import stats

    # Build the contingency table of disagreements
    correct_a = (y_pred_a == y_true)
    correct_b = (y_pred_b == y_true)

    # b: A correct, B wrong | c: A wrong, B correct
    b = int(np.sum(correct_a & ~correct_b))  # A right, B wrong
    c = int(np.sum(~correct_a & correct_b))  # A wrong, B right

    # McNemar's test with continuity correction
    if (b + c) == 0:
        return {
            "chi2": 0.0,
            "p_value": 1.0,
            "b_count": b,
            "c_count": c,
            "significant": False,
            "interpretation": "Both classifiers make identical errors."
        }

    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    p_value = 1 - stats.chi2.cdf(chi2, df=1)

    return {
        "chi2": round(float(chi2), 4),
        "p_value": round(float(p_value), 6),
        "b_count": b,
        "c_count": c,
        "significant": p_value < 0.05,
        "interpretation": (
            f"Significant difference (p={p_value:.4f})" if p_value < 0.05
            else f"No significant difference (p={p_value:.4f})"
        ),
    }


# ===================================================
# Core Evaluation Functions
# ===================================================

def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    total_time: float = 0.0,
    label: str = "",
) -> Dict[str, Any]:
    """
    Compute full classification metrics with confidence intervals.

    Args:
        y_true: Ground truth binary labels.
        y_pred: Predicted binary labels.
        total_time: Total evaluation time in seconds.
        label: Label for logging.

    Returns:
        Dict with all metrics including 95% CIs.
    """
    n = len(y_true)
    correct = int((y_true == y_pred).sum())

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    # Confidence intervals
    acc_ci = wilson_score_interval(correct, n)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    prec_ci = wilson_score_interval(tp, tp + fp) if (tp + fp) > 0 else (0.0, 0.0)
    rec_ci = wilson_score_interval(tp, tp + fn) if (tp + fn) > 0 else (0.0, 0.0)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    metrics = {
        "n": n,
        "accuracy": round(float(acc), 4),
        "accuracy_95ci": acc_ci,
        "precision": round(float(prec), 4),
        "precision_95ci": prec_ci,
        "recall": round(float(rec), 4),
        "recall_95ci": rec_ci,
        "f1": round(float(f1), 4),
        "confusion_matrix": cm.tolist(),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": int(cm[0, 0]),
        "total_sd_true": int(y_true.sum()),
        "total_sd_predicted": int(y_pred.sum()),
        "total_time_seconds": round(total_time, 2),
        "avg_time_per_bridge_seconds": round(total_time / n, 2) if n > 0 else 0,
    }

    prefix = f"[{label}] " if label else ""
    logger.info(
        f"\n{prefix}Evaluation Results (n={n}):\n"
        f"  Accuracy:  {acc:.4f}  95% CI: {acc_ci}\n"
        f"  Precision: {prec:.4f}  95% CI: {prec_ci}\n"
        f"  Recall:    {rec:.4f}  95% CI: {rec_ci}\n"
        f"  F1 Score:  {f1:.4f}\n"
        f"  True SD: {int(y_true.sum())}, Predicted SD: {int(y_pred.sum())}"
    )

    return metrics


def run_agent_evaluation(
    agent: ComplianceAgent,
    structure_numbers: List[str],
    gt_labels: List[int],
    state_code: str = "",
    label: str = "",
) -> Dict[str, Any]:
    """
    Run the full agentic RAG system on a set of bridges and evaluate.

    Args:
        agent: Initialized ComplianceAgent.
        structure_numbers: List of bridge structure numbers to evaluate.
        gt_labels: Corresponding ground truth labels (1=SD, 0=compliant).
        state_code: State FIPS code.
        label: Label for logging.

    Returns:
        Dict with metrics and per-bridge results.
    """
    start_time = time.time()
    agent_results = agent.check_batch(structure_numbers, state_code=state_code)
    total_time = time.time() - start_time

    y_true = np.array(gt_labels)
    y_pred = []
    per_bridge = []

    for result, gt_label, sn in zip(agent_results, gt_labels, structure_numbers):
        agent_sd = False
        if result.get("flags"):
            for flag in result["flags"]:
                if "structurally deficient" in flag.get("rule_name", "").lower():
                    agent_sd = True
                    break

        y_pred.append(1 if agent_sd else 0)

        per_bridge.append({
            "structure_number": sn,
            "ground_truth_sd": bool(gt_label),
            "agent_flagged_sd": agent_sd,
            "correct": bool(gt_label) == agent_sd,
            "num_flags": len(result.get("flags", [])),
            "steps": result.get("steps", 0),
            "reasoning_trace": result.get("reasoning_trace", ""),
            "error": result.get("error", None),
        })

    y_pred = np.array(y_pred)
    metrics = evaluate_predictions(y_true, y_pred, total_time, label)

    # Citation accuracy
    citation_metrics = evaluate_citations(per_bridge)
    metrics.update(citation_metrics)

    # Error analysis
    errors = [r for r in per_bridge if not r["correct"]]
    metrics["num_errors"] = len(errors)
    metrics["error_rate"] = round(len(errors) / len(per_bridge), 4) if per_bridge else 0

    return {
        "metrics": metrics,
        "per_bridge_results": per_bridge,
        "errors": errors,
    }


def evaluate_citations(per_bridge_results: List[Dict]) -> Dict[str, Any]:
    """Evaluate citation accuracy for bridges flagged as SD."""
    correct_citations = 0
    total_flags = 0

    for result in per_bridge_results:
        if result.get("agent_flagged_sd") and result.get("reasoning_trace"):
            trace = result["reasoning_trace"]
            total_flags += 1
            expected_items = ["Item 58", "Item 59", "Item 60", "Item 62"]
            if any(item in trace for item in expected_items):
                correct_citations += 1

    return {
        "citation_accuracy": round(correct_citations / total_flags, 4) if total_flags > 0 else 0.0,
        "correct_citations": correct_citations,
        "total_flags_evaluated": total_flags,
    }


def run_rule_based_baseline(
    db: DatabaseManager,
    structure_numbers: List[str],
) -> np.ndarray:
    """
    Run the deterministic rule-based baseline for McNemar comparison.

    Returns predictions as numpy array.
    """
    predictions = []
    for sn in structure_numbers:
        try:
            with db.conn.cursor() as cur:
                cur.execute("""
                    SELECT deck_cond, superstructure_cond, substructure_cond, culvert_cond
                    FROM nbi_bridges
                    WHERE structure_number = %s
                """, (sn,))
                row = cur.fetchone()

            if not row:
                predictions.append(0)
                continue

            ratings = []
            for r in row:
                if r and r != 'N':
                    try:
                        ratings.append(int(r))
                    except ValueError:
                        pass

            is_sd = len(ratings) > 0 and min(ratings) <= 4
            predictions.append(1 if is_sd else 0)
        except Exception as e:
            logger.error(f"Rule-based error for {sn}: {e}")
            predictions.append(0)

    return np.array(predictions)


# ===================================================
# Cross-Validation
# ===================================================

def run_stratified_cv(
    agent: ComplianceAgent,
    structure_numbers: List[str],
    gt_labels: List[int],
    n_folds: int = 5,
    state_code: str = "",
) -> Dict[str, Any]:
    """
    Run k-fold stratified cross-validation.

    Args:
        agent: ComplianceAgent instance.
        structure_numbers: All structure numbers.
        gt_labels: Corresponding labels.
        n_folds: Number of folds.
        state_code: State code.

    Returns:
        Dict with per-fold results and aggregate stats.
    """
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    sn_array = np.array(structure_numbers)
    gt_array = np.array(gt_labels)

    fold_results = []

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(sn_array, gt_array)):
        fold_sn = sn_array[test_idx].tolist()
        fold_gt = gt_array[test_idx].tolist()

        logger.info(f"=== Cross-Validation Fold {fold_idx + 1}/{n_folds} "
                    f"(n={len(fold_sn)}, SD={sum(fold_gt)}) ===")

        result = run_agent_evaluation(
            agent, fold_sn, fold_gt,
            state_code=state_code,
            label=f"Fold {fold_idx + 1}",
        )

        fold_results.append({
            "fold": fold_idx + 1,
            "n": len(fold_sn),
            "n_sd": sum(fold_gt),
            "metrics": result["metrics"],
        })

    # Aggregate statistics across folds
    acc_values = [f["metrics"]["accuracy"] for f in fold_results]
    f1_values = [f["metrics"]["f1"] for f in fold_results]
    prec_values = [f["metrics"]["precision"] for f in fold_results]
    rec_values = [f["metrics"]["recall"] for f in fold_results]

    aggregate = {
        "n_folds": n_folds,
        "accuracy_mean": round(float(np.mean(acc_values)), 4),
        "accuracy_std": round(float(np.std(acc_values)), 4),
        "f1_mean": round(float(np.mean(f1_values)), 4),
        "f1_std": round(float(np.std(f1_values)), 4),
        "precision_mean": round(float(np.mean(prec_values)), 4),
        "precision_std": round(float(np.std(prec_values)), 4),
        "recall_mean": round(float(np.mean(rec_values)), 4),
        "recall_std": round(float(np.std(rec_values)), 4),
    }

    logger.info(
        f"\nCross-Validation Summary ({n_folds} folds):\n"
        f"  Accuracy: {aggregate['accuracy_mean']:.4f} ± {aggregate['accuracy_std']:.4f}\n"
        f"  F1:       {aggregate['f1_mean']:.4f} ± {aggregate['f1_std']:.4f}\n"
        f"  Precision:{aggregate['precision_mean']:.4f} ± {aggregate['precision_std']:.4f}\n"
        f"  Recall:   {aggregate['recall_mean']:.4f} ± {aggregate['recall_std']:.4f}"
    )

    return {
        "folds": fold_results,
        "aggregate": aggregate,
    }


# ===================================================
# Error Analysis
# ===================================================

def generate_error_report(errors: List[Dict], output_path: Path):
    """Save detailed error analysis for inspection."""
    if not errors:
        logger.info("No errors to analyze — perfect accuracy!")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)

    report_lines = [
        "# Error Analysis Report",
        f"Total errors: {len(errors)}\n",
    ]

    for i, err in enumerate(errors, 1):
        report_lines.append(f"## Error {i}: Bridge {err['structure_number']}")
        report_lines.append(f"- Ground truth SD: {err['ground_truth_sd']}")
        report_lines.append(f"- Agent flagged SD: {err['agent_flagged_sd']}")
        error_type = "False Negative" if err["ground_truth_sd"] else "False Positive"
        report_lines.append(f"- Error type: {error_type}")
        report_lines.append(f"- Agent steps: {err.get('steps', 'N/A')}")
        if err.get("reasoning_trace"):
            report_lines.append(f"\n### Reasoning Trace\n```\n{err['reasoning_trace'][:2000]}\n```\n")
        report_lines.append("---\n")

    with open(output_path, "w") as f:
        f.write("\n".join(report_lines))

    logger.info(f"Error report saved to {output_path}")


# ===================================================
# JSON Serialization Helper
# ===================================================

def convert_numpy(obj):
    """Convert numpy types for JSON serialization."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def save_results(results: Dict, output_path: Path):
    """Save results to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=convert_numpy)
    logger.info(f"Results saved to {output_path}")


# ===================================================
# Main Entry Point
# ===================================================

def main():
    parser = argparse.ArgumentParser(
        description="Rigorous compliance evaluation with statistical significance testing"
    )
    parser.add_argument("--state", type=str, default="DE",
                        help="State abbreviation (DE, TX)")
    parser.add_argument("--nbi-file", type=str, default=None,
                        help="Path to NBI data file (not needed if data already in DB)")
    parser.add_argument("--ground-truth", type=str, required=True,
                        help="Path to ground truth CSV")
    parser.add_argument("--output", type=str, required=True,
                        help="Output JSON path for results")
    parser.add_argument("--strategy", type=str, default="section_aware",
                        choices=["naive", "recursive", "section_aware", "hierarchical"],
                        help="Chunking strategy to use")
    parser.add_argument("--max-bridges", type=int, default=None,
                        help="Max bridges to evaluate (None = all)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for sampling")
    parser.add_argument("--cross-validate", action="store_true",
                        help="Run k-fold cross-validation")
    parser.add_argument("--n-folds", type=int, default=5,
                        help="Number of CV folds")
    parser.add_argument("--mcnemar", action="store_true",
                        help="Run McNemar's test vs rule-based baseline")
    args = parser.parse_args()

    gt_path = Path(args.ground_truth)
    output_path = Path(args.output)

    if not gt_path.exists():
        logger.error(f"Ground truth not found: {gt_path}")
        sys.exit(1)

    # Load ground truth
    gt_df = pd.read_csv(gt_path)
    logger.info(f"Loaded {len(gt_df)} ground truth records from {gt_path.name}")

    # Sample if needed (Balanced Stratified Sampling)
    if args.max_bridges and args.max_bridges < len(gt_df):
        sd_bridges = gt_df[gt_df["is_structurally_deficient"] == True]
        comp_bridges = gt_df[gt_df["is_structurally_deficient"] == False]
        
        n_sd = min(args.max_bridges // 2, len(sd_bridges))
        n_comp = args.max_bridges - n_sd
        
        sd_sample = sd_bridges.sample(n=n_sd, random_state=args.seed) if n_sd > 0 else pd.DataFrame()
        comp_sample = comp_bridges.sample(n=n_comp, random_state=args.seed) if n_comp > 0 else pd.DataFrame()
        
        gt_df = pd.concat([sd_sample, comp_sample]).sample(frac=1, random_state=args.seed)
        logger.info(f"Balanced stratified sample: {args.max_bridges} bridges (seed={args.seed}, SD={n_sd}, Compliant={n_comp})")

    structure_numbers = gt_df["structure_number"].astype(str).tolist()
    gt_labels = [1 if bool(row.get("is_structurally_deficient", False)) else 0
                 for _, row in gt_df.iterrows()]

    logger.info(f"Evaluation set: {len(structure_numbers)} bridges, "
                f"{sum(gt_labels)} SD, {len(gt_labels) - sum(gt_labels)} compliant")

    # Initialize agent
    logger.info("Initializing Database Manager...")
    db = DatabaseManager()

    experiment_id = f"rigorous_eval_{args.state}_{args.strategy}"
    
    # Clean up old flags for this experiment ID to prevent pollution from previous runs
    with db.conn.cursor() as cur:
        cur.execute("DELETE FROM compliance_flags WHERE experiment_id = %s", (experiment_id,))
        db.conn.commit()
    logger.info(f"Cleared existing database flags for experiment: {experiment_id}")

    logger.info(f"Initializing Compliance Agent (strategy={args.strategy})...")
    agent = ComplianceAgent(
        db=db,
        experiment_id=experiment_id,
        chunking_strategy=args.strategy,
    )

    # Map state abbreviation to database state_code
    state_code_map = {"DE": "103", "TX": "48"}
    state_code = state_code_map.get(args.state, "")

    all_results = {
        "state": args.state,
        "strategy": args.strategy,
        "total_bridges_in_gt": len(pd.read_csv(gt_path)),
        "bridges_evaluated": len(structure_numbers),
        "sd_count": sum(gt_labels),
        "compliant_count": len(gt_labels) - sum(gt_labels),
    }

    if args.cross_validate:
        # ----- Cross-Validation Mode -----
        logger.info(f"Running {args.n_folds}-fold stratified cross-validation...")
        cv_results = run_stratified_cv(
            agent, structure_numbers, gt_labels,
            n_folds=args.n_folds, state_code=state_code,
        )
        all_results["cross_validation"] = cv_results
    else:
        # ----- Full Evaluation Mode -----
        logger.info("Running full evaluation...")
        eval_results = run_agent_evaluation(
            agent, structure_numbers, gt_labels,
            state_code=state_code, label=args.state,
        )
        all_results["evaluation"] = eval_results["metrics"]
        all_results["per_bridge_results"] = eval_results["per_bridge_results"]

        # Error analysis
        if eval_results["errors"]:
            error_report_path = output_path.parent / f"{args.state.lower()}_error_analysis.md"
            generate_error_report(eval_results["errors"], error_report_path)
            all_results["error_report_path"] = str(error_report_path)

        # McNemar's test
        if args.mcnemar:
            logger.info("Running McNemar's test vs rule-based baseline...")
            y_true = np.array(gt_labels)
            y_pred_agent = np.array(
                [1 if r["agent_flagged_sd"] else 0
                 for r in eval_results["per_bridge_results"]]
            )
            y_pred_rules = run_rule_based_baseline(db, structure_numbers)

            mcnemar_result = mcnemar_test(y_true, y_pred_agent, y_pred_rules)
            all_results["mcnemar_vs_rules"] = mcnemar_result
            logger.info(f"McNemar's test: {mcnemar_result['interpretation']}")

    # Save
    save_results(all_results, output_path)
    logger.info("Rigorous evaluation complete!")


if __name__ == "__main__":
    main()
