#!/bin/bash
# Quick Start Training Script
# Usage: ./train_full.sh [gpu_id]

set -e

GPU_ID=${1:-0}
CONFIG="configs/experiments/exp_full_resnet18_200classes_conservative.yaml"

echo "╔══════════════════════════════════════════════════════════════════════════════╗"
echo "║           TRAINING ResNet-18 on Full Tiny ImageNet (200 Classes)            ║"
echo "╚══════════════════════════════════════════════════════════════════════════════╝"
echo ""
echo "Configuration: $CONFIG"
echo "GPU: $GPU_ID"
echo "Expected time: 30-36 hours"
echo "Expected accuracy: 60-66%"
echo ""
echo "Press Ctrl+C to stop training (best weights will be saved)"
echo ""
read -p "Start training? (y/n) " -n 1 -r
echo ""

if [[ $REPLY =~ ^[Yy]$ ]]
then
    echo "Starting training..."
    python src/training/train.py \
        --config "$CONFIG" \
        --gpu "$GPU_ID" \
        --result-dir ./results
    
    echo ""
    echo "╔══════════════════════════════════════════════════════════════════════════════╗"
    echo "║                          TRAINING COMPLETE!                                  ║"
    echo "╚══════════════════════════════════════════════════════════════════════════════╝"
    echo ""
    echo "Next steps:"
    echo "  1. Check results in: results/exp_full_resnet18_200classes/<timestamp>/"
    echo "  2. Run evaluation: python src/eval/evaluate.py --result-dir results/exp_full_resnet18_200classes/<timestamp>"
    echo ""
else
    echo "Training cancelled."
fi
