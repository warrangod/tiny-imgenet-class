#!/usr/bin/env python3
"""
Comprehensive Evaluation Script for Tiny ImageNet Models

This script provides detailed evaluation of trained models:
- Load model from results directory
- Evaluate on validation set
- Per-class accuracy analysis
- Confusion matrix
- Inference time measurement
- Generate comprehensive evaluation report

Usage:
    python src/eval/evaluate.py --result-dir results/exp_full_resnet18_200classes/20241008-123456
    python src/eval/evaluate.py --model-path results/model.h5 --config configs/exp.yaml
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras

from src.data.tfrecord_creator import TinyImageNetTFDataset
from src.models.model_architectures import (
    PatchEmbedding,
    DropPath,
    TransformerBlock,
    get_model,
)

# ============================================================================
# MODEL LOADING
# ============================================================================

def load_trained_model(model_path: str, config: Dict = None) -> keras.Model:
    """
    Load trained model from file.

    For models with custom layers (ViT), reconstructs the model from config
    and loads weights only, avoiding custom layer deserialization issues.

    Args:
        model_path: Path to saved model (.h5 file)
        config: Experiment configuration (optional, for custom layer models)

    Returns:
        Loaded Keras model
    """
    print(f"\nLoading model from: {model_path}")

    # If config is provided, try reconstructing model and loading weights only
    # This avoids issues with custom layer deserialization in H5 format
    if config is not None:
        try:
            print("  Attempting to reconstruct model from config and load weights...")

            # Extract model parameters from config
            model_config = config['model']
            model_name = model_config['name']

            # Build model architecture
            model = get_model(
                model_name=model_name,
                input_shape=tuple(model_config['input_shape']),
                num_classes=model_config['num_classes'],
                **{k: v for k, v in model_config.items()
                   if k not in ['name', 'input_shape', 'num_classes']}
            )

            # Load weights only
            model.load_weights(model_path)

            # Compile model for evaluation
            model.compile(
                optimizer='adam',  # Optimizer doesn't matter for eval
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy', keras.metrics.SparseTopKCategoricalAccuracy(k=5, name='top5_accuracy')]
            )

            print(f"✅ Model reconstructed and weights loaded successfully")
            print(f"   Architecture: {model_name}")
            print(f"   Parameters: {model.count_params():,}")
            print(f"   Input shape: {model.input_shape}")
            print(f"   Output shape: {model.output_shape}")
            return model

        except Exception as e:
            print(f"  ⚠️  Failed to reconstruct model: {e}")
            print("  Falling back to loading full model...")

    # Fallback: Load full model with custom objects
    custom_objects = {
        'PatchEmbedding': PatchEmbedding,
        'DropPath': DropPath,
        'TransformerBlock': TransformerBlock,
    }

    try:
        model = keras.models.load_model(model_path, custom_objects=custom_objects)
        print(f"✅ Model loaded successfully")
        print(f"   Parameters: {model.count_params():,}")
        print(f"   Input shape: {model.input_shape}")
        print(f"   Output shape: {model.output_shape}")
        return model
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        raise


def load_config_from_result_dir(result_dir: Path) -> Dict:
    """Load configuration from result directory."""
    config_path = result_dir / 'config.yaml'
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


# ============================================================================
# DATASET PREPARATION
# ============================================================================

def prepare_test_dataset(config: Dict) -> Tuple[tf.data.Dataset, Dict]:
    """
    Prepare TEST dataset for evaluation.
    Args:
        config: Experiment configuration

    Returns:
        Tuple of (test_dataset, dataset_info)
    """
    print("\nPreparing TEST dataset (final evaluation)...")
    print("   → Using HF 'valid' split")

    data_config = config['data']

    # Create dataset (no augmentation for test evaluation)
    dataset_creator = TinyImageNetTFDataset(
        data_dir=data_config['data_dir'],
        batch_size=data_config['batch_size'],
        img_size=tuple(data_config['image_size']),
        cache=data_config.get('cache', True),
        augmentation_config={},  # No augmentation for evaluation
        num_classes=data_config.get('num_classes', None),
        selected_classes=data_config.get('selected_classes', None),
        train_val_split_ratio=data_config.get('train_val_split_ratio', 0.8),
    )

    # Get test dataset
    _, _, test_dataset = dataset_creator.create_datasets()

    # Get dataset size
    hf_dataset = dataset_creator.load_hf_dataset()

    if dataset_creator.selected_classes is not None:
        test_info = dataset_creator.filter_dataset_by_classes(
            hf_dataset['valid'],  # Test set comes from HF 'valid'
            dataset_creator.selected_classes
        )
        test_size = test_info['total_samples']
    else:
        test_size = len(hf_dataset['valid'])

    dataset_info = {
        'num_classes': dataset_creator.num_classes,
        'test_size': test_size,
        'batch_size': data_config['batch_size'],
        'test_steps': test_size // data_config['batch_size'],
    }

    print(f"✅ TEST dataset prepared")
    print(f"   Classes: {dataset_info['num_classes']}")
    print(f"   Samples: {dataset_info['test_size']:,}")
    print(f"   Batch size: {dataset_info['batch_size']}")
    print(f"   Steps: {dataset_info['test_steps']}")

    return test_dataset, dataset_info


# ============================================================================
# EVALUATION METRICS
# ============================================================================

def evaluate_model(
    model: keras.Model,
    test_dataset: tf.data.Dataset,
    test_steps: int
) -> Dict:
    """
    Evaluate model on TEST dataset (final evaluation).

    NEW: Uses test set which was never seen during training.

    Args:
        model: Trained model
        test_dataset: Test dataset
        test_steps: Number of test steps

    Returns:
        Dictionary of evaluation metrics
    """
    print("\n" + "="*80)
    print("EVALUATING MODEL ON TEST SET")
    print("="*80 + "\n")

    # Standard evaluation
    print("Computing test metrics...")
    results = model.evaluate(test_dataset, steps=test_steps, verbose=1)

    metrics = {
        'test_loss': float(results[0]),
        'test_accuracy': float(results[1]),
        'test_top5_accuracy': float(results[2]),
    }

    print(f"\n📊 Test Results (Final Evaluation):")
    print(f"   Loss: {metrics['test_loss']:.4f}")
    print(f"   Top-1 Accuracy: {metrics['test_accuracy']*100:.2f}%")
    print(f"   Top-5 Accuracy: {metrics['test_top5_accuracy']*100:.2f}%")

    return metrics


def get_predictions_and_labels(
    model: keras.Model,
    test_dataset: tf.data.Dataset,
    test_steps: int,
    num_classes: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Get predictions and true labels for detailed analysis.

    Args:
        model: Trained model
        test_dataset: Test dataset
        test_steps: Number of test steps
        num_classes: Number of classes

    Returns:
        Tuple of (predictions, true_labels, prediction_probabilities)
    """
    print("\nGenerating predictions for analysis...")

    all_predictions = []
    all_labels = []
    all_probs = []

    for step, (images, labels) in enumerate(test_dataset.take(test_steps)):
        if step % 50 == 0:
            print(f"  Progress: {step}/{test_steps} batches", end='\r')

        # Get predictions
        probs = model.predict(images, verbose=0)
        preds = np.argmax(probs, axis=1)

        all_predictions.extend(preds)
        all_labels.extend(labels.numpy())
        all_probs.extend(probs)

    print(f"  Progress: {test_steps}/{test_steps} batches")
    print(f"✅ Generated {len(all_predictions):,} predictions")

    return (
        np.array(all_predictions),
        np.array(all_labels),
        np.array(all_probs)
    )


def compute_per_class_accuracy(
    predictions: np.ndarray,
    true_labels: np.ndarray,
    num_classes: int
) -> Dict:
    """
    Compute per-class accuracy.
    
    Args:
        predictions: Predicted labels
        true_labels: True labels
        num_classes: Number of classes
        
    Returns:
        Dictionary with per-class metrics
    """
    print("\nComputing per-class accuracy...")
    
    # Compute confusion matrix
    cm = confusion_matrix(true_labels, predictions, labels=range(num_classes))
    
    # Per-class accuracy
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    
    # Per-class support
    per_class_support = cm.sum(axis=1)
    
    # Classification report
    report = classification_report(
        true_labels,
        predictions,
        labels=range(num_classes),
        output_dict=True,
        zero_division=0
    )
    
    print(f"✅ Per-class analysis complete")
    print(f"   Best class accuracy: {per_class_acc.max()*100:.2f}%")
    print(f"   Worst class accuracy: {per_class_acc.min()*100:.2f}%")
    print(f"   Mean class accuracy: {per_class_acc.mean()*100:.2f}%")
    
    return {
        'confusion_matrix': cm,
        'per_class_accuracy': per_class_acc,
        'per_class_support': per_class_support,
        'classification_report': report,
    }


def measure_inference_time(
    model: keras.Model,
    test_dataset: tf.data.Dataset,
    num_warmup: int = 10,
    num_runs: int = 100
) -> Dict:
    """
    Measure inference time.

    Args:
        model: Trained model
        test_dataset: Test dataset
        num_warmup: Number of warmup runs
        num_runs: Number of timed runs

    Returns:
        Dictionary with timing metrics
    """
    print("\nMeasuring inference time...")

    # Get a single batch
    sample_batch = next(iter(test_dataset.take(1)))
    images, _ = sample_batch
    
    # Warmup
    print(f"  Warmup: {num_warmup} runs...")
    for _ in range(num_warmup):
        _ = model.predict(images, verbose=0)
    
    # Measure
    print(f"  Timing: {num_runs} runs...")
    times = []
    for _ in range(num_runs):
        start = time.time()
        _ = model.predict(images, verbose=0)
        times.append(time.time() - start)
    
    times = np.array(times) * 1000  # Convert to ms
    
    metrics = {
        'mean_time_ms': float(times.mean()),
        'std_time_ms': float(times.std()),
        'min_time_ms': float(times.min()),
        'max_time_ms': float(times.max()),
        'median_time_ms': float(np.median(times)),
        'batch_size': int(images.shape[0]),
        'time_per_image_ms': float(times.mean() / images.shape[0]),
    }
    
    print(f"✅ Inference timing complete")
    print(f"   Mean time per batch: {metrics['mean_time_ms']:.2f} ms")
    print(f"   Time per image: {metrics['time_per_image_ms']:.2f} ms")
    print(f"   Throughput: {1000/metrics['time_per_image_ms']:.1f} images/sec")
    
    return metrics


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_confusion_matrix(
    cm: np.ndarray,
    save_path: Path,
    num_classes: int,
    normalize: bool = True
):
    """Plot and save confusion matrix."""
    print("\nGenerating confusion matrix plot...")
    
    if normalize:
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm_plot = cm_normalized
        fmt = '.2f'
        title = 'Normalized Confusion Matrix'
    else:
        cm_plot = cm
        fmt = 'd'
        title = 'Confusion Matrix'
    
    # For large number of classes, use heatmap without annotations
    if num_classes > 50:
        fig, ax = plt.subplots(figsize=(20, 20))
        sns.heatmap(cm_plot, cmap='Blues', ax=ax, cbar=True, square=True)
        ax.set_xlabel('Predicted Label', fontsize=14)
        ax.set_ylabel('True Label', fontsize=14)
        ax.set_title(title, fontsize=16, fontweight='bold')
    else:
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(cm_plot, annot=True, fmt=fmt, cmap='Blues', ax=ax, cbar=True)
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Confusion matrix saved to: {save_path}")


def plot_per_class_accuracy(
    per_class_acc: np.ndarray,
    save_path: Path,
    num_classes: int
):
    """Plot per-class accuracy."""
    print("\nGenerating per-class accuracy plot...")
    
    fig, ax = plt.subplots(figsize=(15, 6))
    
    x = np.arange(num_classes)
    bars = ax.bar(x, per_class_acc * 100, color='steelblue', alpha=0.7)
    
    # Color bars based on accuracy
    for i, bar in enumerate(bars):
        if per_class_acc[i] < 0.3:
            bar.set_color('red')
        elif per_class_acc[i] < 0.5:
            bar.set_color('orange')
    
    ax.axhline(y=per_class_acc.mean()*100, color='red', linestyle='--', 
               label=f'Mean: {per_class_acc.mean()*100:.1f}%', linewidth=2)
    
    ax.set_xlabel('Class ID', fontsize=12)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_title('Per-Class Accuracy', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Per-class accuracy plot saved to: {save_path}")


# ============================================================================
# REPORT GENERATION
# ============================================================================

def generate_evaluation_report(
    model: keras.Model,
    test_dataset: tf.data.Dataset,
    config: Dict,
    dataset_info: Dict,
    save_dir: Path
) -> Dict:
    """
    Generate comprehensive evaluation report.
    
    Args:
        model: Trained model
        test_dataset: Test dataset
        config: Experiment configuration
        dataset_info: Dataset information
        save_dir: Directory to save report

    Returns:
        Dictionary with all evaluation metrics
    """
    print("\n" + "="*80)
    print("GENERATING COMPREHENSIVE EVALUATION REPORT (TEST SET)")
    print("="*80)
    
    # Create evaluation subdirectory
    eval_dir = save_dir / 'evaluation'
    eval_dir.mkdir(parents=True, exist_ok=True)

    # 1. Basic evaluation metrics
    metrics = evaluate_model(model, test_dataset, dataset_info['test_steps'])

    # 2. Get predictions
    predictions, true_labels, probs = get_predictions_and_labels(
        model, test_dataset, dataset_info['test_steps'], dataset_info['num_classes']
    )

    # 3. Per-class analysis
    per_class_metrics = compute_per_class_accuracy(
        predictions, true_labels, dataset_info['num_classes']
    )

    # 4. Inference timing
    timing_metrics = measure_inference_time(model, test_dataset)
    
    # 5. Generate visualizations
    print("\nGenerating visualizations...")
    
    # Confusion matrix
    plot_confusion_matrix(
        per_class_metrics['confusion_matrix'],
        eval_dir / 'confusion_matrix.png',
        dataset_info['num_classes'],
        normalize=True
    )
    
    # Per-class accuracy
    plot_per_class_accuracy(
        per_class_metrics['per_class_accuracy'],
        eval_dir / 'per_class_accuracy.png',
        dataset_info['num_classes']
    )
    
    # 6. Compile full report
    full_report = {
        'experiment': {
            'name': config.get('experiment_name', 'N/A'),
            'description': config.get('description', 'N/A'),
        },
        'model': {
            'name': config['model']['name'],
            'num_classes': config['model']['num_classes'],
            'parameters': int(model.count_params()),
        },
        'dataset': {
            'test_size': dataset_info['test_size'],
            'num_classes': dataset_info['num_classes'],
        },
        'metrics': {
            'accuracy': metrics,
            'timing': timing_metrics,
            'per_class': {
                'mean_accuracy': float(per_class_metrics['per_class_accuracy'].mean()),
                'best_accuracy': float(per_class_metrics['per_class_accuracy'].max()),
                'worst_accuracy': float(per_class_metrics['per_class_accuracy'].min()),
                'std_accuracy': float(per_class_metrics['per_class_accuracy'].std()),
            }
        }
    }
    
    # Save report as JSON
    report_json_path = eval_dir / 'evaluation_report.json'
    with open(report_json_path, 'w') as f:
        json.dump(full_report, f, indent=2, default=str)
    print(f"\n✅ JSON report saved to: {report_json_path}")
    
    # Save detailed text report
    report_text_path = eval_dir / 'evaluation_report.txt'
    with open(report_text_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("COMPREHENSIVE EVALUATION REPORT\n")
        f.write("="*80 + "\n\n")
        
        f.write("EXPERIMENT\n")
        f.write("-"*80 + "\n")
        f.write(f"Name: {full_report['experiment']['name']}\n")
        f.write(f"Description: {full_report['experiment']['description']}\n\n")
        
        f.write("MODEL\n")
        f.write("-"*80 + "\n")
        f.write(f"Architecture: {full_report['model']['name']}\n")
        f.write(f"Parameters: {full_report['model']['parameters']:,}\n")
        f.write(f"Classes: {full_report['model']['num_classes']}\n\n")
        
        f.write("TEST METRICS (Final Evaluation)\n")
        f.write("-"*80 + "\n")

        # Add note if it exists (graceful handling)
        if 'note' in full_report['dataset']:
            f.write(f"NOTE: {full_report['dataset']['note']}\n")
        f.write(f"Samples evaluated: {full_report['dataset']['test_size']:,}\n")
        f.write(f"Top-1 Accuracy: {full_report['metrics']['accuracy']['test_accuracy']*100:.2f}%\n")
        f.write(f"Top-5 Accuracy: {full_report['metrics']['accuracy']['test_top5_accuracy']*100:.2f}%\n")
        f.write(f"Loss: {full_report['metrics']['accuracy']['test_loss']:.4f}\n\n")
        
        f.write("PER-CLASS PERFORMANCE\n")
        f.write("-"*80 + "\n")
        f.write(f"Mean accuracy: {full_report['metrics']['per_class']['mean_accuracy']*100:.2f}%\n")
        f.write(f"Best class: {full_report['metrics']['per_class']['best_accuracy']*100:.2f}%\n")
        f.write(f"Worst class: {full_report['metrics']['per_class']['worst_accuracy']*100:.2f}%\n")
        f.write(f"Std deviation: {full_report['metrics']['per_class']['std_accuracy']*100:.2f}%\n\n")
        
        f.write("INFERENCE PERFORMANCE\n")
        f.write("-"*80 + "\n")
        f.write(f"Mean time per batch: {full_report['metrics']['timing']['mean_time_ms']:.2f} ms\n")
        f.write(f"Time per image: {full_report['metrics']['timing']['time_per_image_ms']:.2f} ms\n")
        f.write(f"Throughput: {1000/full_report['metrics']['timing']['time_per_image_ms']:.1f} images/sec\n")
        f.write(f"Batch size: {full_report['metrics']['timing']['batch_size']}\n\n")
        
        f.write("FILES GENERATED\n")
        f.write("-"*80 + "\n")
        f.write(f"- evaluation_report.json (this report in JSON)\n")
        f.write(f"- evaluation_report.txt (this file)\n")
        f.write(f"- confusion_matrix.png (confusion matrix heatmap)\n")
        f.write(f"- per_class_accuracy.png (per-class accuracy bar chart)\n")
    
    print(f"✅ Text report saved to: {report_text_path}")
    
    # Save per-class details to CSV
    per_class_df = pd.DataFrame({
        'class_id': range(dataset_info['num_classes']),
        'accuracy': per_class_metrics['per_class_accuracy'],
        'support': per_class_metrics['per_class_support'],
    })
    per_class_csv_path = eval_dir / 'per_class_metrics.csv'
    per_class_df.to_csv(per_class_csv_path, index=False)
    print(f"✅ Per-class metrics saved to: {per_class_csv_path}")
    
    return full_report


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(
        description='Evaluate Tiny ImageNet Classification Model',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate from result directory
  python src/eval/evaluate.py --result-dir results/exp_full_resnet18_200classes/20241008-123456
  
  # Evaluate specific model with config
  python src/eval/evaluate.py --model-path checkpoints/resnet18/best_model.h5 --config configs/exp.yaml --output evaluation_results
        """
    )
    parser.add_argument(
        '--result-dir',
        type=str,
        help='Result directory containing model and config'
    )
    parser.add_argument(
        '--model-path',
        type=str,
        help='Path to model file (.h5)'
    )
    parser.add_argument(
        '--config',
        type=str,
        help='Path to experiment config (required if --model-path is used)'
    )
    parser.add_argument(
        '--output',
        type=str,
        help='Output directory for evaluation results (default: same as result-dir or current dir)'
    )
    
    args = parser.parse_args()
    
    # Determine model path and config
    if args.result_dir:
        result_dir = Path(args.result_dir)
        if not result_dir.exists():
            print(f"❌ Result directory not found: {result_dir}")
            sys.exit(1)
        
        # Load config
        config = load_config_from_result_dir(result_dir)
        
        # Find model (try multiple locations)
        model_path = None
        possible_paths = [
            result_dir / 'final_model.h5',
            result_dir / 'checkpoints' / config['model']['name'] / 'best_model.h5',
            result_dir / 'best_model.h5',
        ]
        for path in possible_paths:
            if path.exists():
                model_path = path
                break
        
        if model_path is None:
            print(f"❌ Model file not found in: {result_dir}")
            print("Searched locations:")
            for path in possible_paths:
                print(f"  - {path}")
            sys.exit(1)
        
        output_dir = result_dir if args.output is None else Path(args.output)
        
    elif args.model_path and args.config:
        model_path = Path(args.model_path)
        config_path = Path(args.config)
        
        if not model_path.exists():
            print(f"❌ Model file not found: {model_path}")
            sys.exit(1)
        if not config_path.exists():
            print(f"❌ Config file not found: {config_path}")
            sys.exit(1)
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        output_dir = Path(args.output) if args.output else Path('.')
        
    else:
        print("❌ Error: Must provide either --result-dir OR (--model-path AND --config)")
        parser.print_help()
        sys.exit(1)
    
    # Print configuration
    print("\n" + "="*80)
    print("EVALUATION CONFIGURATION")
    print("="*80)
    print(f"Model: {model_path}")
    print(f"Experiment: {config.get('experiment_name', 'N/A')}")
    print(f"Output: {output_dir}")
    print("="*80)

    # Load model (pass config to handle custom layers)
    model = load_trained_model(str(model_path), config=config)

    # Prepare TEST dataset
    test_dataset, dataset_info = prepare_test_dataset(config)

    # Generate evaluation report
    report = generate_evaluation_report(
        model=model,
        test_dataset=test_dataset,
        config=config,
        dataset_info=dataset_info,
        save_dir=output_dir
    )

    # Print summary
    print("\n" + "="*80)
    print("🎉 FINAL EVALUATION COMPLETE!")
    print("="*80)
    print(f"\n📊 Test Set Results:")
    print(f"   Top-1 Accuracy: {report['metrics']['accuracy']['test_accuracy']*100:.2f}%")
    print(f"   Top-5 Accuracy: {report['metrics']['accuracy']['test_top5_accuracy']*100:.2f}%")
    print(f"   Mean per-class: {report['metrics']['per_class']['mean_accuracy']*100:.2f}%")
    print(f"   Inference time: {report['metrics']['timing']['time_per_image_ms']:.2f} ms/image")
    
    print(f"\n📁 Results saved to: {output_dir}/evaluation/")
    print(f"   ├── evaluation_report.json")
    print(f"   ├── evaluation_report.txt")
    print(f"   ├── confusion_matrix.png")
    print(f"   ├── per_class_accuracy.png")
    print(f"   └── per_class_metrics.csv")


if __name__ == "__main__":
    main()
