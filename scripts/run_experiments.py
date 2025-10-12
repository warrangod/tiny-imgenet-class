#!/usr/bin/env python3
"""
Experimental Runner for Tiny ImageNet Classification

This script runs all experiments defined in configs/experiments/
to find the best model for Tiny ImageNet classification.

Based on paper: "CNN vs ViT Efficiency Study on Tiny-ImageNet"
Goal: Find model with ≤5% accuracy degradation vs ViT-Base/16
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import yaml

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

import tensorflow as tf
from src.data.tfrecord_creator import TinyImageNetTFDataset
from src.models.model_architectures import get_model
from src.training.train_utils import (
    create_callbacks,
    get_optimizer,
    compile_model,
)


def load_config(config_path: str) -> Dict:
    """Load experiment configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def train_experiment(config: Dict) -> Dict:
    """
    Train a single experiment based on configuration.
    
    Args:
        config: Experiment configuration dictionary
        
    Returns:
        Dictionary with training results
    """
    print(f"\n{'='*80}")
    print(f"Experiment: {config['experiment_name']}")
    print(f"Description: {config['description']}")
    print(f"{'='*80}\n")
    
    # Create data pipeline
    print("Creating data pipeline...")
    dataset_creator = TinyImageNetTFDataset(
        data_dir=config['data']['data_dir'],
        batch_size=config['data']['batch_size'],
        img_size=tuple(config['data']['image_size']),
        cache=config['data'].get('cache', True),
        augmentation_config=config['data'].get('augmentation', {}),
        num_classes=config['data'].get('num_classes', None),  # Support class subset
        selected_classes=config['data'].get('selected_classes', None),
        train_val_split_ratio=config['data'].get('train_val_split_ratio', 0.8),
    )

    # Create datasets
    train_dataset, val_dataset, test_dataset = dataset_creator.create_datasets()
    
    # Get dataset sizes
    hf_dataset = dataset_creator.load_hf_dataset()
    
    # Calculate actual dataset size
    train_val_split_ratio = config['data'].get('train_val_split_ratio', 0.8)

    if dataset_creator.selected_classes is not None:
        # With class filtering
        hf_train_info = dataset_creator.filter_dataset_by_classes(
            hf_dataset['train'],
            dataset_creator.selected_classes
        )
        hf_test_info = dataset_creator.filter_dataset_by_classes(
            hf_dataset['valid'],
            dataset_creator.selected_classes
        )
        hf_train_total = hf_train_info['total_samples']
        test_size = hf_test_info['total_samples']

        # Split HF 'train' into train/val
        train_size = int(hf_train_total * train_val_split_ratio)
        val_size = hf_train_total - train_size
    else:
        # No class filtering
        hf_train_total = len(hf_dataset['train'])
        test_size = len(hf_dataset['valid'])

        # Split HF 'train' into train/val
        train_size = int(hf_train_total * train_val_split_ratio)
        val_size = hf_train_total - train_size

    steps_per_epoch = train_size // config['data']['batch_size']
    validation_steps = val_size // config['data']['batch_size']
    test_steps = test_size // config['data']['batch_size']

    print(f"\nDataset info :")
    print(f"  Number of classes: {dataset_creator.num_classes}")
    print(f"  Training samples: {train_size:,} ({train_val_split_ratio*100:.0f}% of HF 'train')")
    print(f"  Validation samples: {val_size:,} ({(1-train_val_split_ratio)*100:.0f}% of HF 'train')")
    print(f"  Test samples: {test_size:,} (100% of HF 'valid', never seen during training)")
    print(f"  Batch size: {config['data']['batch_size']}")
    print(f"  Steps per epoch: {steps_per_epoch}")
    print(f"  Validation steps: {validation_steps}")
    print(f"  Test steps: {test_steps}")
    
    # Build model
    print(f"\nBuilding model: {config['model']['name']}...")

    # Extract model-specific parameters from config (for architecture optimizations)
    # Pass through all config parameters except the base ones (name, input_shape, num_classes)
    # This enables ViT parameters (patch_size, embed_dim, drop_path_rate, etc.) and ResNet optimizations
    model_kwargs = {}
    reserved_keys = {'name', 'input_shape', 'num_classes'}
    for key, value in config['model'].items():
        if key not in reserved_keys:
            model_kwargs[key] = value

    model = get_model(
        model_name=config['model']['name'],
        input_shape=tuple(config['model']['input_shape']),
        num_classes=config['model']['num_classes'],
        **model_kwargs
    )
    
    print(f"Model parameters: {model.count_params():,}")
    if model_kwargs:
        print(f"Model optimizations: {model_kwargs}")
    
    # Create optimizer (with gradient clipping if specified)
    print(f"\nSetting up optimizer: {config['training']['optimizer']}...")
    optimizer = get_optimizer(
        optimizer_name=config['training']['optimizer'],
        learning_rate=config['training']['initial_lr'],
        momentum=config['training'].get('momentum', 0.9),
        weight_decay=config['training'].get('weight_decay', 0.0),
        clipnorm=config['training'].get('clipnorm', None),  # DeiT uses 1.0 for ViT
    )

    # Print optimizer config
    print(f"  Learning rate: {config['training']['initial_lr']}")
    print(f"  Weight decay: {config['training'].get('weight_decay', 0.0)}")
    if config['training'].get('clipnorm'):
        print(f"  Gradient clipping: {config['training']['clipnorm']} (global norm)")
    
    # Compile model (with label smoothing if specified)
    print("Compiling model...")
    label_smoothing = config['training'].get('label_smoothing', 0.0)

    if label_smoothing > 0:
        # Custom loss function with label smoothing
        # TensorFlow 2.20 doesn't support label_smoothing in SparseCategoricalCrossentropy
        # We need to implement it manually
        def sparse_categorical_crossentropy_with_label_smoothing(y_true, y_pred):
            """
            Sparse categorical crossentropy with label smoothing.

            Label smoothing replaces hard 0/1 targets with:
            - Correct class: 1 - label_smoothing + label_smoothing/num_classes
            - Other classes: label_smoothing/num_classes
            """
            num_classes = tf.shape(y_pred)[-1]
            y_true = tf.cast(y_true, tf.int32)

            # Convert sparse labels to one-hot
            y_true_one_hot = tf.one_hot(y_true, depth=num_classes)

            # Apply label smoothing
            y_true_smooth = y_true_one_hot * (1.0 - label_smoothing) + label_smoothing / tf.cast(num_classes, tf.float32)

            # Compute categorical crossentropy
            loss = tf.keras.losses.categorical_crossentropy(y_true_smooth, y_pred, from_logits=False)

            return loss

        loss_fn = sparse_categorical_crossentropy_with_label_smoothing
        print(f"  Label smoothing: {label_smoothing}")
    else:
        loss_fn = 'sparse_categorical_crossentropy'

    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=[
            'accuracy',
            tf.keras.metrics.SparseTopKCategoricalAccuracy(k=5, name='top5_accuracy'),
        ],
    )
    
    # Create callbacks
    print("Creating callbacks...")
    lr_schedule = config['training'].get('lr_schedule', {})

    callbacks_list = create_callbacks(
        model_name=config['model']['name'],
        checkpoint_dir='./experiments/checkpoints',
        log_dir='./experiments/logs',
        monitor_metric='val_accuracy',
        early_stopping_patience=config['training'].get('early_stopping_patience', 30),
        lr_schedule_type=lr_schedule.get('type', 'none'),
        initial_lr=config['training']['initial_lr'],
        lr_decay_epochs=lr_schedule.get('decay_epochs', [100, 150]),
        lr_decay_factor=lr_schedule.get('decay_factor', 0.1),
        # Pass through all lr_schedule parameters (warmup_epochs, epochs, etc.)
        warmup_epochs=lr_schedule.get('warmup_epochs', 0),
        epochs=lr_schedule.get('epochs', config['training']['epochs']),
        eta_min=lr_schedule.get('min_lr', 1e-6),
    )
    
    # Train model
    print(f"\nStarting training for {config['training']['epochs']} epochs...")
    print(f"{'='*80}\n")
    
    start_time = time.time()
    
    history = model.fit(
        train_dataset,
        epochs=config['training']['epochs'],
        steps_per_epoch=steps_per_epoch,
        validation_data=val_dataset,
        validation_steps=validation_steps,
        callbacks=callbacks_list,
        verbose=1,
    )
    
    training_time = time.time() - start_time
    
    print(f"\n{'='*80}")
    print(f"Training completed in {training_time/3600:.2f} hours")
    print(f"{'='*80}\n")
    
    # Evaluate model on TEST set (final evaluation on unseen data)
    print("Evaluating model on TEST set (never seen during training)...")
    test_metrics = model.evaluate(test_dataset, steps=test_steps, verbose=1)

    # Measure inference time
    print("\nMeasuring inference time...")
    if config['evaluation'].get('measure_inference_time', False):
        # Get a single batch for timing
        sample_batch = next(iter(test_dataset.take(1)))
        
        # Warmup
        for _ in range(10):
            _ = model.predict(sample_batch[0], verbose=0)
        
        # Measure
        num_runs = 100
        start = time.time()
        for _ in range(num_runs):
            _ = model.predict(sample_batch[0], verbose=0)
        avg_inference_time = (time.time() - start) / num_runs * 1000  # ms
    else:
        avg_inference_time = None
    
    # Compile results
    results = {
        'experiment_name': config['experiment_name'],
        'model_name': config['model']['name'],
        'description': config['description'],
        'parameters': int(model.count_params()),
        'training_epochs': config['training']['epochs'],
        'training_time_hours': training_time / 3600,
        'final_train_accuracy': float(history.history['accuracy'][-1]),
        'final_val_accuracy': float(history.history['val_accuracy'][-1]),
        'best_val_accuracy': float(max(history.history['val_accuracy'])),
        'final_train_top5': float(history.history['top5_accuracy'][-1]),
        'final_val_top5': float(history.history['val_top5_accuracy'][-1]),
        'test_accuracy': float(test_metrics[1]),
        'test_top5_accuracy': float(test_metrics[2]),
        'test_loss': float(test_metrics[0]),
        'inference_time_ms': avg_inference_time if avg_inference_time else 'N/A',
        'expected_results': config.get('expected_results', {}),
    }
    
    print("\n" + "="*80)
    print("RESULTS:")
    print("="*80)
    for key, value in results.items():
        if key not in ['expected_results']:
            print(f"  {key}: {value}")
    print("="*80 + "\n")
    
    return results


def run_all_experiments(experiment_configs: List[str]) -> List[Dict]:
    """Run all experiments and collect results."""
    # Load existing results if available
    results_file = Path('./experiments/logs/experiment_results.json')
    all_results = []

    if results_file.exists():
        print(f"\n📂 Loading existing results from {results_file}")
        try:
            with open(results_file, 'r') as f:
                all_results = json.load(f)
            print(f"   Found {len(all_results)} previous experiment(s)")
        except Exception as e:
            print(f"⚠️  Could not load existing results: {e}")
            all_results = []

    for config_path in experiment_configs:
        print(f"\n{'#'*80}")
        print(f"# Loading experiment: {config_path}")
        print(f"{'#'*80}\n")

        # Load configuration
        config = load_config(config_path)

        # Check if experiment already exists (avoid duplicates)
        experiment_name = config['experiment_name']
        existing_names = [r['experiment_name'] for r in all_results]

        if experiment_name in existing_names:
            print(f"⚠️  Experiment '{experiment_name}' already exists in results!")
            print(f"   Skipping to avoid duplicate. Remove from experiment_results.json to re-run.")
            continue

        # Run experiment
        try:
            results = train_experiment(config)
            all_results.append(results)

            # Save intermediate results (append mode - preserves existing + new)
            results_file.parent.mkdir(parents=True, exist_ok=True)
            with open(results_file, 'w') as f:
                json.dump(all_results, f, indent=2)
            print(f"\n💾 Results saved ({len(all_results)} total experiments)")
                
        except Exception as e:
            print(f"\n❌ Error in experiment {config_path}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    return all_results


def generate_comparison_report(results: List[Dict]):
    """Generate comparison report across all experiments."""
    print("\n" + "="*80)
    print("EXPERIMENT COMPARISON REPORT")
    print("="*80 + "\n")

    # Sort by test accuracy (primary metric for model selection)
    sorted_results = sorted(results, key=lambda x: x.get('test_accuracy', x['best_val_accuracy']), reverse=True)

    # Print comparison table with TEST accuracy
    print(f"{'Model':<20} {'Params (M)':<12} {'Test Acc':<10} {'Val Acc':<10} {'Top-5':<10} {'Train (hrs)':<12} {'Infer (ms)':<12}")
    print("-" * 92)

    for result in sorted_results:
        model = result['model_name']
        params = result['parameters'] / 1e6
        test_acc = result.get('test_accuracy', 0) * 100  # Use test accuracy if available
        val_acc = result['best_val_accuracy'] * 100
        top5 = result.get('test_top5_accuracy', result['final_val_top5']) * 100
        train_time = result.get('training_time_hours', 0)
        infer_time = result['inference_time_ms'] if isinstance(result['inference_time_ms'], str) else f"{result['inference_time_ms']:.2f}"

        # Format training time
        if train_time > 0:
            train_time_formatted = f"{train_time:.3f}"
        else:
            train_time_formatted = "N/A"

        print(f"{model:<20} {params:<12.2f} {test_acc:<10.2f} {val_acc:<10.2f} {top5:<10.2f} {train_time_formatted:<12} {infer_time:<12}")
    
    print("\n" + "="*80)
    print("WINNER: Best accuracy-efficiency trade-off")
    print("="*80)
    
    # Find winner (based on TEST accuracy)
    winner = sorted_results[0]
    print(f"\nModel: {winner['model_name']}")
    print(f"Test Accuracy: {winner.get('test_accuracy', 0)*100:.2f}% (unseen data)")
    print(f"Best Val Accuracy: {winner['best_val_accuracy']*100:.2f}%")
    print(f"Parameters: {winner['parameters']/1e6:.2f}M")
    print(f"Training Time: {winner.get('training_time_hours', 0):.3f} hours")
    if winner['inference_time_ms'] != 'N/A':
        print(f"Inference time: {winner['inference_time_ms']:.2f}ms")
    print(f"\nDescription: {winner['description']}")

    # Save report
    report_file = Path('./experiments/logs/comparison_report.txt')
    report_file.parent.mkdir(parents=True, exist_ok=True)
    with open(report_file, 'w') as f:
        f.write("EXPERIMENT COMPARISON REPORT\n")
        f.write("="*80 + "\n\n")
        f.write(f"{'Model':<20} {'Params (M)':<12} {'Test Acc':<10} {'Val Acc':<10} {'Top-5':<10} {'Train (hrs)':<12} {'Infer (ms)':<12}\n")
        f.write("-" * 92 + "\n")

        for result in sorted_results:
            model = result['model_name']
            params = result['parameters'] / 1e6
            test_acc = result.get('test_accuracy', 0) * 100
            val_acc = result['best_val_accuracy'] * 100
            top5 = result.get('test_top5_accuracy', result['final_val_top5']) * 100
            train_time = result.get('training_time_hours', 0)
            infer_time = result['inference_time_ms'] if isinstance(result['inference_time_ms'], str) else f"{result['inference_time_ms']:.2f}"

            # Format training time
            if train_time > 0:
                train_time_formatted = f"{train_time:.3f}"
            else:
                train_time_formatted = "N/A"

            f.write(f"{model:<20} {params:<12.2f} {test_acc:<10.2f} {val_acc:<10.2f} {top5:<10.2f} {train_time_formatted:<12} {infer_time:<12}\n")
    
    print(f"\n✅ Report saved to: {report_file}")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='Run Tiny ImageNet experiments')
    parser.add_argument(
        '--configs',
        nargs='+',
        help='Experiment config files to run (default: all in configs/experiments/)',
    )
    parser.add_argument(
        '--gpu',
        type=str,
        default='0',
        help='GPU device ID (default: 0)',
    )
    
    args = parser.parse_args()
    
    # Set GPU
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            tf.config.set_visible_devices(gpus[int(args.gpu)], 'GPU')
            tf.config.experimental.set_memory_growth(gpus[int(args.gpu)], True)
            print(f"✅ Using GPU: {args.gpu}")
        except:
            print("⚠️ Could not set GPU, using default")
    
    # Get experiment configs
    if args.configs:
        experiment_configs = args.configs
    else:
        # Run all experiments in configs/experiments/
        exp_dir = Path('configs/experiments')
        experiment_configs = sorted(exp_dir.glob('exp*.yaml'))
        experiment_configs = [str(c) for c in experiment_configs]
    
    print(f"\n{'='*80}")
    print(f"Running {len(experiment_configs)} experiments:")
    for config in experiment_configs:
        print(f"  - {config}")
    print(f"{'='*80}\n")
    
    # Run experiments
    results = run_all_experiments(experiment_configs)
    
    # Generate comparison report
    if results:
        generate_comparison_report(results)
        print("\n✅ All experiments completed!")
    else:
        print("\n❌ No experiments completed successfully")


if __name__ == "__main__":
    main()
