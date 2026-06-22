#!/bin/bash
# Script to run all compliance experiments sequentially (to avoid Ollama server overload)
# Outputs results to the results/ directory.

set -e # Exit immediately if a command exits with a non-zero status

echo "=== STARTING ALL COMPLIANCE EXPERIMENTS ==="
date

# Create results directory if it doesn't exist
mkdir -p results

# 1. Full Delaware Evaluation (874 bridges)
echo ""
echo "--------------------------------------------------"
echo "1. Running Full Delaware Evaluation (874 bridges)..."
echo "--------------------------------------------------"
date
python -m src.evaluation.rigorous_eval \
  --state DE \
  --ground-truth data/ground_truth/de23_ground_truth.csv \
  --output results/de23_full_eval.json \
  --strategy section_aware \
  --mcnemar

# 2. Texas Cross-State Evaluation (200 sample bridges)
echo ""
echo "--------------------------------------------------"
echo "2. Running Texas Cross-State Evaluation (200 sample bridges)..."
echo "--------------------------------------------------"
date
python -m src.evaluation.rigorous_eval \
  --state TX \
  --ground-truth data/ground_truth/tx23_ground_truth.csv \
  --max-bridges 200 \
  --output results/tx23_eval.json \
  --strategy section_aware \
  --mcnemar

# 3. 5-Fold Cross-Validation on Delaware (874 bridges)
echo ""
echo "--------------------------------------------------"
echo "3. Running 5-Fold Cross-Validation on Delaware (874 bridges)..."
echo "--------------------------------------------------"
date
python -m src.evaluation.rigorous_eval \
  --state DE \
  --ground-truth data/ground_truth/de23_ground_truth.csv \
  --cross-validate \
  --n-folds 5 \
  --output results/de23_cv_results.json

# 4. Ablation Study (200 sample bridges)
echo ""
echo "--------------------------------------------------"
echo "4. Running Ablation Study (200 sample bridges)..."
echo "--------------------------------------------------"
date
python -m src.evaluation.ablation \
  --max-bridges 200 \
  --seed 42

echo ""
echo "=== ALL EXPERIMENTS COMPLETED SUCCESSFULLY ==="
date
