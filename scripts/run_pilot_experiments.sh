#!/bin/bash
# Script to run all pilot compliance experiments sequentially (to avoid Ollama server overload)
# Outputs results to the results/ directory.

set -e # Exit immediately if a command exits with a non-zero status

echo "=== STARTING PILOT COMPLIANCE EXPERIMENTS ==="
date

# Create results directory if it doesn't exist
mkdir -p results

# 1. Pilot Delaware Evaluation (100 bridges)
echo ""
echo "--------------------------------------------------"
echo "1. Running Pilot Delaware Evaluation (100 bridges)..."
echo "--------------------------------------------------"
date
python -m src.evaluation.rigorous_eval \
  --state DE \
  --ground-truth data/ground_truth/de23_ground_truth.csv \
  --max-bridges 100 \
  --output results/de23_full_eval.json \
  --strategy section_aware \
  --mcnemar

# 2. Pilot Texas Cross-State Evaluation (50 sample bridges)
echo ""
echo "--------------------------------------------------"
echo "2. Running Pilot Texas Cross-State Evaluation (50 sample bridges)..."
echo "--------------------------------------------------"
date
python -m src.evaluation.rigorous_eval \
  --state TX \
  --ground-truth data/ground_truth/tx23_ground_truth.csv \
  --max-bridges 50 \
  --output results/tx23_eval.json \
  --strategy section_aware \
  --mcnemar

# 3. Pilot 5-Fold Cross-Validation on Delaware (100 sample bridges)
echo ""
echo "--------------------------------------------------"
echo "3. Running Pilot 5-Fold Cross-Validation on Delaware (100 sample bridges)..."
echo "--------------------------------------------------"
date
python -m src.evaluation.rigorous_eval \
  --state DE \
  --ground-truth data/ground_truth/de23_ground_truth.csv \
  --max-bridges 100 \
  --cross-validate \
  --n-folds 5 \
  --output results/de23_cv_results.json

# 4. Pilot Ablation Study (50 sample bridges)
echo ""
echo "--------------------------------------------------"
echo "4. Running Pilot Ablation Study (50 sample bridges)..."
echo "--------------------------------------------------"
date
python -m src.evaluation.ablation \
  --max-bridges 50 \
  --seed 42

echo ""
echo "=== ALL PILOT EXPERIMENTS COMPLETED SUCCESSFULLY ==="
date
