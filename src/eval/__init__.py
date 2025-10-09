"""
Evaluation module for Tiny ImageNet Classification

This module provides comprehensive evaluation tools for trained models:
- Model loading and inference
- Accuracy metrics (top-1, top-5)
- Per-class performance analysis
- Confusion matrix generation
- Inference time measurement
- Comprehensive evaluation reports
"""

from .evaluate import (
    load_trained_model,
    evaluate_model,
    measure_inference_time,
    generate_evaluation_report,
)

__all__ = [
    'load_trained_model',
    'evaluate_model',
    'measure_inference_time',
    'generate_evaluation_report',
]
