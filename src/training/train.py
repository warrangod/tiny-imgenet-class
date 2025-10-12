"""
Improved Training Script for Tiny ImageNet Classification

This script provides a clean, readable interface for training models on Tiny ImageNet.
Based on run_experiments.py but with improved result management and evaluation.

Features:
- Support for all 200 classes
- Configurable augmentation multiplier
- Automatic result export (history, plots, models)
- Clean output structure in /results/ directory
- Compatible with evaluation module

Usage:
    python src/training/train.py --config configs/experiments/exp_full_resnet18_200classes.yaml

Assignment requirements addressed:
- Train from scratch (no pretrained weights)
- Comprehensive logging and checkpointing
- Export training history and plots
- Document overfitting/underfitting mitigation
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from src.data.tfrecord_creator import TinyImageNetTFDataset
from src.models.model_architectures import get_model
from src.training.train_utils import (
    create_callbacks,
    get_optimizer,
    calculate_scaled_learning_rate,
)

print(f"TensorFlow: {tf.__version__}")
print(f"NumPy: {np.__version__}")
print(f"GPU Devices: {tf.config.list_physical_devices('GPU')}")
print(f"Python: {sys.version}")

# ============================================================================
# CONFIGURATION
# ============================================================================

def load_config(config_path: str):
    """Load training configuration from YAML file."""
    print(f"\n{'='*80}")
    print(f"Loading configuration from: {config_path}")
    print(f"{'='*80}\n")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Print config summary
    print(f"Experiment: {config.get('experiment_name', 'N/A')}")
    print(f"Description: {config.get('description', 'N/A')}")
    print(f"Model: {config['model']['name']}")
    print(f"Classes: {config['model']['num_classes']}")
    print(f"Epochs: {config['training']['epochs']}")
    print(f"Batch size: {config['training']['batch_size']}")
    
    return config


# ============================================================================
# DATA PREPARATION
# ============================================================================

def prepare_datasets(config: dict):
    """
    Prepare training, validation, and test datasets.
    - Training: for model training (with augmentation)
    - Validation: for monitoring during training (no augmentation)
    - Test: for final evaluation only (no augmentation, never seen during training)

    Args:
        config: Configuration dictionary

    Returns:
        Tuple of (train_ds, val_ds, test_ds, dataset_info)
    """
    print("\n" + "="*80)
    print("PREPARING DATASETS")
    print("="*80 + "\n")

    # Extract data configuration
    data_config = config['data']

    # Create TinyImageNet dataset
    print("Creating data pipeline...")
    dataset_creator = TinyImageNetTFDataset(
        data_dir=data_config['data_dir'],
        batch_size=data_config['batch_size'],
        img_size=tuple(data_config['image_size']),
        cache=data_config.get('cache', True),
        augmentation_config=data_config.get('augmentation', {}),
        num_classes=data_config.get('num_classes', None),
        selected_classes=data_config.get('selected_classes', None),
        train_val_split_ratio=data_config.get('train_val_split_ratio', 0.8),
    )

    # Create datasets
    print("Loading dataset from HuggingFace...")
    train_dataset, val_dataset, test_dataset = dataset_creator.create_datasets()

    # Convert validation/test labels to one-hot if MixUp/CutMix is enabled
    # (Training labels are already one-hot from MixUp/CutMix augmentation)
    augmentation_config = data_config.get('augmentation', {})
    mixup_alpha = augmentation_config.get('mixup_alpha', 0.0)
    cutmix_alpha = augmentation_config.get('cutmix_alpha', 0.0)
    advanced_aug_enabled = (mixup_alpha > 0) or (cutmix_alpha > 0)

    if advanced_aug_enabled:
        print(f"  ✅ MixUp/CutMix enabled → converting val/test labels to one-hot for consistency")
        num_classes = data_config.get('num_classes', None) or 200

        def convert_labels_to_onehot(images, labels):
            """Convert integer labels to one-hot encoding."""
            return images, tf.one_hot(tf.cast(labels, tf.int32), depth=num_classes)

        val_dataset = val_dataset.map(convert_labels_to_onehot, num_parallel_calls=tf.data.AUTOTUNE)
        test_dataset = test_dataset.map(convert_labels_to_onehot, num_parallel_calls=tf.data.AUTOTUNE)

    # Get dataset sizes
    hf_dataset = dataset_creator.load_hf_dataset()

    # Calculate actual dataset size (accounting for class filtering, split ratio, AND augmentation multiplier)
    train_val_split_ratio = data_config.get('train_val_split_ratio', 0.8)

    if dataset_creator.selected_classes is not None:
        # Count filtered samples from HF 'train' split
        hf_train_filtered = sum(1 for s in hf_dataset['train'] if s['label'] in dataset_creator.selected_classes)
        train_size_original = int(hf_train_filtered * train_val_split_ratio)
        val_size = int(hf_train_filtered * (1 - train_val_split_ratio))
        # Test set from HF 'valid'
        test_size = sum(1 for s in hf_dataset['valid'] if s['label'] in dataset_creator.selected_classes)
    else:
        hf_train_total = len(hf_dataset['train'])
        train_size_original = int(hf_train_total * train_val_split_ratio)
        val_size = int(hf_train_total * (1 - train_val_split_ratio))
        test_size = len(hf_dataset['valid'])

    # Apply augmentation multiplier to training size
    augmentation_config = data_config.get('augmentation', {})
    augmentation_multiplier = augmentation_config.get('augmentation_multiplier', 1)
    train_size = train_size_original * augmentation_multiplier

    # Dataset information
    dataset_info = {
        'num_classes': dataset_creator.num_classes,
        'train_size': train_size,
        'train_size_original': train_size_original,
        'augmentation_multiplier': augmentation_multiplier,
        'val_size': val_size,
        'test_size': test_size,
        'batch_size': data_config['batch_size'],
        'image_size': data_config['image_size'],
        'steps_per_epoch': train_size // data_config['batch_size'],
        'validation_steps': val_size // data_config['batch_size'],
        'test_steps': test_size // data_config['batch_size'],
        'augmentation': augmentation_config,
        'train_val_split_ratio': train_val_split_ratio,
    }

    # Print summary
    print(f"\n✅ Datasets prepared successfully!")
    print(f"   Number of classes: {dataset_info['num_classes']}")
    print(f"   Train/Val/Test split: {train_val_split_ratio:.1%} / {1-train_val_split_ratio:.1%} / 100% (HF 'valid')")

    # Show augmentation multiplier effect
    if dataset_info['augmentation_multiplier'] > 1:
        print(f"   Original training samples: {dataset_info['train_size_original']:,}")
        print(f"   Augmentation multiplier: {dataset_info['augmentation_multiplier']}×")
        print(f"   Augmented training samples: {dataset_info['train_size']:,}")
        print(f"     → {dataset_info['train_size'] // dataset_info['num_classes']} samples per class (from {dataset_info['train_size_original'] // dataset_info['num_classes']})")
    else:
        print(f"   Training samples: {dataset_info['train_size']:,}")

    print(f"   Validation samples: {dataset_info['val_size']:,}")
    print(f"   Test samples: {dataset_info['test_size']:,}")
    print(f"   Batch size: {dataset_info['batch_size']}")
    print(f"   Steps per epoch: {dataset_info['steps_per_epoch']:,}")
    print(f"   Validation steps: {dataset_info['validation_steps']:,}")
    print(f"   Test steps: {dataset_info['test_steps']:,}")

    # Print augmentation info
    if dataset_info['augmentation']:
        print(f"\n   Augmentation (training only):")
        for key, value in dataset_info['augmentation'].items():
            if key != 'augmentation_multiplier':  # Already shown above
                print(f"     - {key}: {value}")

    return train_dataset, val_dataset, test_dataset, dataset_info


# ============================================================================
# MODEL TRAINING
# ============================================================================

def train_model(
    config: dict,
    train_dataset: tf.data.Dataset,
    val_dataset: tf.data.Dataset,
    dataset_info: dict,
    result_dir: Path,
):
    """
    Train a model based on configuration.
    
    Args:
        config: Configuration dictionary
        train_dataset: Training dataset
        val_dataset: Validation dataset
        dataset_info: Dataset information
        result_dir: Directory to save results
        
    Returns:
        Tuple of (model, history, metrics)
    """
    model_name = config['model']['name']
    
    print("\n" + "="*80)
    print(f"TRAINING: {model_name.upper()}")
    print("="*80 + "\n")
    
    # Build model
    print(f"Building {model_name} model...")
    
    # Extract model-specific parameters from config (for architecture optimizations)
    # Pass through all config parameters except the base ones (name, input_shape, num_classes)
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
    
    print(f"\nModel Summary:")
    print(f"  Name: {model.name}")
    print(f"  Parameters: {model.count_params():,}")
    print(f"  Trainable params: {sum([tf.keras.backend.count_params(w) for w in model.trainable_weights]):,}")
    print(f"  Input shape: {model.input_shape}")
    print(f"  Output shape: {model.output_shape}")
    
    # Print architecture optimizations if any
    if model_kwargs:
        print(f"  Architecture optimizations:")
        for key, value in model_kwargs.items():
            print(f"    - {key}: {value}")
    
    # Get training config
    train_config = config['training']
    
    # Create optimizer (with LR scaling, gradient clipping, and weight decay filtering)
    print(f"\nSetting up optimizer: {train_config['optimizer']}...")

    # Apply learning rate scaling if enabled
    learning_rate = train_config['initial_lr']
    lr_scaling_config = train_config.get('lr_scaling', {})
    if lr_scaling_config.get('enabled', False):
        batch_size = train_config['batch_size']
        base_lr = lr_scaling_config.get('base_lr', train_config['initial_lr'])
        base_batch_size = lr_scaling_config.get('base_batch_size', None)

        learning_rate = calculate_scaled_learning_rate(
            base_lr=base_lr,
            batch_size=batch_size,
            optimizer_name=train_config['optimizer'],
            base_batch_size=base_batch_size
        )

        print(f"  ✅ Learning rate scaling applied:")
        print(f"     Base LR: {base_lr} (batch size {base_batch_size or 'auto'})")
        print(f"     Current LR: {learning_rate:.6f} (batch size {batch_size})")
        print(f"     Scaling factor: {learning_rate/base_lr:.3f}")

    optimizer = get_optimizer(
        optimizer_name=train_config['optimizer'],
        learning_rate=learning_rate,
        momentum=train_config.get('momentum', 0.9),
        weight_decay=train_config.get('weight_decay', 0.0),
        clipnorm=train_config.get('clipnorm', None),
        weight_decay_filter=train_config.get('weight_decay_filter', None),
        model=model,  # Required for weight decay filtering
    )

    # Compile model (with label smoothing if specified)
    print("Compiling model...")
    label_smoothing = train_config.get('label_smoothing', 0.0)

    # Check if MixUp or CutMix is enabled (need one-hot labels for these)
    augmentation_config = dataset_info.get('augmentation', {})
    mixup_alpha = augmentation_config.get('mixup_alpha', 0.0)
    cutmix_alpha = augmentation_config.get('cutmix_alpha', 0.0)
    advanced_aug_enabled = (mixup_alpha > 0) or (cutmix_alpha > 0)

    if advanced_aug_enabled:
        # MixUp/CutMix enabled → use categorical_crossentropy for one-hot labels
        print("  ✅ Advanced augmentations detected (MixUp/CutMix) → using categorical_crossentropy for one-hot labels")

        if label_smoothing > 0:
            # Custom loss function with label smoothing for one-hot labels
            def categorical_crossentropy_with_label_smoothing(y_true, y_pred):
                """
                Categorical crossentropy with label smoothing for one-hot labels.

                Label smoothing replaces hard 0/1 targets with:
                - Correct class: 1 - label_smoothing + label_smoothing/num_classes
                - Other classes: label_smoothing/num_classes
                """
                num_classes = tf.shape(y_pred)[-1]

                # Apply label smoothing
                y_true_smooth = y_true * (1.0 - label_smoothing) + label_smoothing / tf.cast(num_classes, tf.float32)

                # Compute categorical crossentropy
                loss = tf.keras.losses.categorical_crossentropy(y_true_smooth, y_pred, from_logits=False)

                return loss

            loss_fn = categorical_crossentropy_with_label_smoothing
            metrics = [
                'accuracy',
                tf.keras.metrics.TopKCategoricalAccuracy(k=5, name='top5_accuracy'),  # Note: TopK (not SparseTopK)
            ]
        else:
            # Standard categorical_crossentropy for one-hot labels
            loss_fn = 'categorical_crossentropy'
            metrics = [
                'accuracy',
                tf.keras.metrics.TopKCategoricalAccuracy(k=5, name='top5_accuracy'),  # Note: TopK (not SparseTopK)
            ]
    else:
        # No advanced augmentations → use sparse categorical crossentropy for integer labels
        print("  ✅ Using sparse categorical_crossentropy for integer labels")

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
            metrics = [
                'accuracy',
                tf.keras.metrics.SparseTopKCategoricalAccuracy(k=5, name='top5_accuracy'),
            ]
        else:
            # Standard sparse categorical crossentropy for integer labels
            loss_fn = 'sparse_categorical_crossentropy'
            metrics = [
                'accuracy',
                tf.keras.metrics.SparseTopKCategoricalAccuracy(k=5, name='top5_accuracy'),
            ]

    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=metrics,
    )

    print(f"  Optimizer: {train_config['optimizer']}")
    print(f"  Initial LR: {train_config['initial_lr']}")

    # Show LR scaling info if applied
    if lr_scaling_config.get('enabled', False):
        print(f"  Scaled LR: {learning_rate:.6f} (scaling factor: {learning_rate/train_config['initial_lr']:.3f})")

    print(f"  Weight decay: {train_config.get('weight_decay', 0.0)}")
    if train_config.get('clipnorm'):
        print(f"  Gradient clipping: {train_config['clipnorm']} (global norm)")
    if train_config.get('weight_decay_filter') is not None:
        filter_status = "ENABLED" if train_config.get('weight_decay_filter') else "DISABLED"
        print(f"  Weight decay filtering: {filter_status} (exclude bias & norm params)")
    if label_smoothing > 0:
        print(f"  Label smoothing: {label_smoothing}")

    if advanced_aug_enabled:
        print(f"  Loss: categorical_crossentropy (one-hot labels for MixUp/CutMix)")
    else:
        print(f"  Loss: sparse_categorical_crossentropy (integer labels)")

    if advanced_aug_enabled:
        print(f"  Metrics: accuracy, top-5 accuracy (one-hot compatible)")
    else:
        print(f"  Metrics: accuracy, top-5 accuracy (integer compatible)")
    
    # Create callbacks
    print(f"\nSetting up callbacks...")
    lr_schedule = train_config.get('lr_schedule', {})
    
    # Determine if using ReduceLROnPlateau or step decay
    if lr_schedule.get('type') == 'reduce_on_plateau':
        # Use ReduceLROnPlateau
        callbacks_list = create_callbacks(
            model_name=model_name,
            checkpoint_dir=str(result_dir / 'checkpoints'),
            log_dir=str(result_dir / 'logs'),
            monitor_metric='val_accuracy',
            early_stopping_patience=train_config.get('early_stopping_patience', 30),
            reduce_lr_patience=lr_schedule.get('patience', 10),
            reduce_lr_factor=lr_schedule.get('factor', 0.1),
            save_best_only=True,
            lr_schedule_type='none',  # Use ReduceLROnPlateau instead
        )
    else:
        # Use step decay
        callbacks_list = create_callbacks(
            model_name=model_name,
            checkpoint_dir=str(result_dir / 'checkpoints'),
            log_dir=str(result_dir / 'logs'),
            monitor_metric='val_accuracy',
            early_stopping_patience=train_config.get('early_stopping_patience', 30),
            save_best_only=True,
            lr_schedule_type=lr_schedule.get('type', 'step'),
            initial_lr=train_config['initial_lr'],
            lr_decay_epochs=lr_schedule.get('decay_epochs', [100, 150]),
            lr_decay_factor=lr_schedule.get('decay_factor', 0.1),
        )
    
    print(f"  Created {len(callbacks_list)} callbacks:")
    for cb in callbacks_list:
        print(f"    - {cb.__class__.__name__}")
    
    # Train model
    print(f"\nStarting training...")
    print(f"  Epochs: {train_config['epochs']}")
    print(f"  Batch size: {train_config['batch_size']}")
    print(f"  Steps per epoch: {dataset_info['steps_per_epoch']:,}")
    print(f"  Validation steps: {dataset_info['validation_steps']:,}")
    print(f"\n{'='*80}\n")
    
    start_time = time.time()
    
    history = model.fit(
        train_dataset,
        epochs=train_config['epochs'],
        steps_per_epoch=dataset_info['steps_per_epoch'],
        validation_data=val_dataset,
        validation_steps=dataset_info['validation_steps'],
        callbacks=callbacks_list,
        verbose=1,
    )
    
    training_time = time.time() - start_time
    
    print(f"\n{'='*80}")
    print(f"Training completed in {training_time/3600:.2f} hours ({training_time/60:.1f} minutes)")
    print(f"{'='*80}\n")
    
    # Final evaluation on validation set
    print("Evaluating model on validation set...")
    val_metrics = model.evaluate(
        val_dataset,
        steps=dataset_info['validation_steps'],
        verbose=1
    )
    
    # Compile metrics
    metrics = {
        'val_loss': float(val_metrics[0]),
        'val_accuracy': float(val_metrics[1]),
        'val_top5_accuracy': float(val_metrics[2]),
        'training_time_hours': training_time / 3600,
        'training_time_minutes': training_time / 60,
        'epochs_trained': len(history.history['loss']),
        'best_val_accuracy': float(max(history.history['val_accuracy'])),
        'final_train_accuracy': float(history.history['accuracy'][-1]),
        'parameters': int(model.count_params()),
    }
    
    print(f"\n✅ Training complete!")
    print(f"   Best val accuracy: {metrics['best_val_accuracy']*100:.2f}%")
    print(f"   Final val accuracy: {metrics['val_accuracy']*100:.2f}%")
    print(f"   Epochs trained: {metrics['epochs_trained']}")
    
    return model, history, metrics


# ============================================================================
# RESULT EXPORT
# ============================================================================

def plot_training_history(history: keras.callbacks.History, save_path: Path):
    """
    Plot training history (loss and accuracy curves).
    
    Args:
        history: Training history object
        save_path: Path to save plots
    """
    print("\nGenerating training plots...")
    
    # Create figure with 2 subplots
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot 1: Accuracy
    axes[0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
    axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].legend(loc='lower right', fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Loss
    axes[1].plot(history.history['loss'], label='Train Loss', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Loss', fontsize=12)
    axes[1].legend(loc='upper right', fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    plot_path = save_path / 'training_history.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Training plots saved to: {plot_path}")
    
    # Also plot top-5 accuracy if available
    if 'top5_accuracy' in history.history:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(history.history['top5_accuracy'], label='Train Top-5', linewidth=2)
        ax.plot(history.history['val_top5_accuracy'], label='Val Top-5', linewidth=2)
        ax.set_title('Top-5 Accuracy', fontsize=14, fontweight='bold')
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Top-5 Accuracy', fontsize=12)
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        top5_plot_path = save_path / 'training_history_top5.png'
        plt.savefig(top5_plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Top-5 accuracy plot saved to: {top5_plot_path}")


def export_training_history(history: keras.callbacks.History, save_path: Path):
    """
    Export training history to CSV and JSON.
    
    Args:
        history: Training history object
        save_path: Path to save files
    """
    print("\nExporting training history...")
    
    # Convert history to DataFrame
    df = pd.DataFrame(history.history)
    df.index.name = 'epoch'
    
    # Save to CSV
    csv_path = save_path / 'training_history.csv'
    df.to_csv(csv_path, index=True)
    print(f"  ✓ History CSV saved to: {csv_path}")
    
    # Save to JSON
    json_path = save_path / 'training_history.json'
    with open(json_path, 'w') as f:
        json.dump(history.history, f, indent=2, default=float)
    print(f"  ✓ History JSON saved to: {json_path}")


def save_model_artifacts(model: keras.Model, save_path: Path):
    """
    Save final model in multiple formats.
    
    Args:
        model: Trained model
        save_path: Path to save model
    """
    print("\nSaving model artifacts...")
    
    # Save full model (H5 format)
    h5_path = save_path / 'final_model.h5'
    model.save(h5_path)
    print(f"  ✓ Full model (H5) saved to: {h5_path}")
    
    # Save model weights only
    weights_path = save_path / 'model_weights.weights.h5'
    model.save_weights(weights_path)
    print(f"  ✓ Model weights saved to: {weights_path}")
    
    # Save model architecture (JSON)
    arch_path = save_path / 'model_architecture.json'
    with open(arch_path, 'w') as f:
        f.write(model.to_json())
    print(f"  ✓ Model architecture saved to: {arch_path}")


def save_experiment_summary(config: dict, metrics: dict, dataset_info: dict, save_path: Path):
    """
    Save comprehensive experiment summary.
    
    Args:
        config: Experiment configuration
        metrics: Training metrics
        dataset_info: Dataset information
        save_path: Path to save summary
    """
    print("\nGenerating experiment summary...")
    
    summary = {
        'experiment': {
            'name': config.get('experiment_name', 'N/A'),
            'description': config.get('description', 'N/A'),
            'timestamp': datetime.now().isoformat(),
        },
        'model': {
            'name': config['model']['name'],
            'num_classes': config['model']['num_classes'],
            'input_shape': config['model']['input_shape'],
            'parameters': metrics['parameters'],
        },
        'dataset': {
            **dataset_info,
        },
        'training': {
            'epochs': config['training']['epochs'],
            'epochs_trained': metrics['epochs_trained'],
            'batch_size': config['training']['batch_size'],
            'optimizer': config['training']['optimizer'],
            'initial_lr': config['training']['initial_lr'],
            'weight_decay': config['training'].get('weight_decay', 0.0),
            'lr_schedule': config['training'].get('lr_schedule', {}),
            'training_time_hours': metrics['training_time_hours'],
        },
        'results': {
            'best_val_accuracy': metrics['best_val_accuracy'],
            'final_val_accuracy': metrics['val_accuracy'],
            'final_val_top5_accuracy': metrics['val_top5_accuracy'],
            'final_train_accuracy': metrics['final_train_accuracy'],
            'val_loss': metrics['val_loss'],
        },
        'hardware': {
            'tensorflow_version': tf.__version__,
            'gpu_available': len(tf.config.list_physical_devices('GPU')) > 0,
            'gpu_devices': [d.name for d in tf.config.list_physical_devices('GPU')],
        }
    }
    
    # Save summary
    summary_path = save_path / 'experiment_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"  ✓ Experiment summary saved to: {summary_path}")
    
    # Also save readable text version
    text_summary_path = save_path / 'experiment_summary.txt'
    with open(text_summary_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("EXPERIMENT SUMMARY\n")
        f.write("="*80 + "\n\n")
        f.write(f"Experiment: {summary['experiment']['name']}\n")
        f.write(f"Description: {summary['experiment']['description']}\n")
        f.write(f"Date: {summary['experiment']['timestamp']}\n\n")
        
        f.write("MODEL\n")
        f.write("-" * 80 + "\n")
        f.write(f"  Name: {summary['model']['name']}\n")
        f.write(f"  Classes: {summary['model']['num_classes']}\n")
        f.write(f"  Parameters: {summary['model']['parameters']:,}\n\n")
        
        f.write("DATASET\n")
        f.write("-" * 80 + "\n")
        f.write(f"  Split ratio: {summary['dataset']['train_val_split_ratio']:.1%} train / {1-summary['dataset']['train_val_split_ratio']:.1%} val / test (HF 'valid')\n")
        f.write(f"  Training samples: {summary['dataset']['train_size']:,}\n")
        f.write(f"  Validation samples: {summary['dataset']['val_size']:,}\n")
        f.write(f"  Test samples: {summary['dataset']['test_size']:,} (for final evaluation only)\n")
        f.write(f"  Batch size: {summary['dataset']['batch_size']}\n")
        f.write(f"  Image size: {summary['dataset']['image_size']}\n")

        # Add note if it exists
        if 'note' in summary['dataset']:
            f.write(f"  NOTE: {summary['dataset']['note']}\n")
        f.write("\n")
        
        f.write("TRAINING\n")
        f.write("-" * 80 + "\n")
        f.write(f"  Epochs: {summary['training']['epochs_trained']}/{summary['training']['epochs']}\n")
        f.write(f"  Optimizer: {summary['training']['optimizer']}\n")
        f.write(f"  Initial LR: {summary['training']['initial_lr']}\n")
        f.write(f"  Weight decay: {summary['training']['weight_decay']}\n")
        f.write(f"  Training time: {summary['training']['training_time_hours']:.2f} hours\n\n")
        
        f.write("RESULTS\n")
        f.write("-" * 80 + "\n")
        f.write(f"  Best val accuracy: {summary['results']['best_val_accuracy']*100:.2f}%\n")
        f.write(f"  Final val accuracy: {summary['results']['final_val_accuracy']*100:.2f}%\n")
        f.write(f"  Final val top-5: {summary['results']['final_val_top5_accuracy']*100:.2f}%\n")
        f.write(f"  Final train accuracy: {summary['results']['final_train_accuracy']*100:.2f}%\n")
        f.write(f"  Validation loss: {summary['results']['val_loss']:.4f}\n")
    
    print(f"  ✓ Text summary saved to: {text_summary_path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main training function."""
    parser = argparse.ArgumentParser(
        description='Train Tiny ImageNet Classification Model',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train ResNet-18 on full 200 classes
  python src/training/train.py --config configs/experiments/exp_full_resnet18_200classes.yaml
  
  # Train with custom result directory
  python src/training/train.py --config configs/experiments/exp_full_resnet18_200classes.yaml --result-dir ./my_results
        """
    )
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to experiment configuration file (YAML)'
    )
    parser.add_argument(
        '--result-dir',
        type=str,
        default='./results',
        help='Directory to save results (default: ./results)'
    )
    parser.add_argument(
        '--gpu',
        type=str,
        default='0',
        help='GPU device ID to use (default: 0)'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Create result directory structure
    result_dir = Path(args.result_dir) / config['experiment_name'] / datetime.now().strftime("%Y%m%d-%H%M%S")
    try:
        result_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        print(f"⚠️ Result directory already exists: {result_dir}")
        exit(1)

    print(f"\n✅ Results will be saved to: {result_dir}")
    
    # Save config to results
    config_save_path = result_dir / 'config.yaml'
    with open(config_save_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    print(f"✅ Configuration saved to: {config_save_path}")
    
    # Set GPU
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            # Set visible devices
            gpu_idx = int(args.gpu)
            if gpu_idx < len(gpus):
                tf.config.set_visible_devices(gpus[gpu_idx], 'GPU')
                tf.config.experimental.set_memory_growth(gpus[gpu_idx], True)
                print(f"✅ Using GPU {gpu_idx}: {gpus[gpu_idx].name}")
            else:
                print(f"⚠️ GPU {gpu_idx} not found, using default GPU")
                tf.config.experimental.set_memory_growth(gpus[0], True)
        except Exception as e:
            print(f"⚠️ Could not configure GPU: {e}")
            print("   Using default GPU settings")
    else:
        print("⚠️ No GPU found, using CPU")
    
    # Prepare datasets
    train_dataset, val_dataset, test_dataset, dataset_info = prepare_datasets(config)
    
    # Train model
    try:
        model, history, metrics = train_model(
            config=config,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            dataset_info=dataset_info,
            result_dir=result_dir,
        )
        
        # Export results
        print("\n" + "="*80)
        print("EXPORTING RESULTS")
        print("="*80)
        
        # Plot training history
        plot_training_history(history, result_dir)
        
        # Export training history
        export_training_history(history, result_dir)
        
        # Save model artifacts
        save_model_artifacts(model, result_dir)
        
        # Save experiment summary
        save_experiment_summary(config, metrics, dataset_info, result_dir)
        
        # Final summary
        print("\n" + "="*80)
        print("🎉 TRAINING COMPLETE!")
        print("="*80)
        print(f"\n📊 Results:")
        print(f"   Best validation accuracy: {metrics['best_val_accuracy']*100:.2f}%")
        print(f"   Final validation accuracy: {metrics['val_accuracy']*100:.2f}%")
        print(f"   Top-5 accuracy: {metrics['val_top5_accuracy']*100:.2f}%")
        print(f"   Training time: {metrics['training_time_hours']:.2f} hours")
        print(f"   Epochs trained: {metrics['epochs_trained']}")
        
        print(f"\n📁 All results saved to: {result_dir}")
        print(f"\n📂 Result structure:")
        print(f"   ├── checkpoints/{config['model']['name']}/best_model.h5  (best checkpoint)")
        print(f"   ├── final_model.h5  (final trained model)")
        print(f"   ├── model_weights.h5  (model weights only)")
        print(f"   ├── model_architecture.json  (model architecture)")
        print(f"   ├── training_history.png  (training curves)")
        print(f"   ├── training_history.csv  (epoch-by-epoch metrics)")
        print(f"   ├── training_history.json  (history in JSON)")
        print(f"   ├── experiment_summary.json  (complete summary)")
        print(f"   ├── experiment_summary.txt  (readable summary)")
        print(f"   └── logs/{config['model']['name']}/  (TensorBoard logs)")
        
        print(f"\n🔍 Next steps:")
        print(f"   1. Review training plots: {result_dir}/training_history.png")
        print(f"   2. Run final test evaluation: python src/eval/evaluate.py --result-dir {result_dir}")
        print(f"   3. View TensorBoard: tensorboard --logdir {result_dir}/logs")
        print(f"   4. Check detailed summary: {result_dir}/experiment_summary.txt")
        
    except KeyboardInterrupt:
        print(f"\n\n⚠️ Training interrupted by user")
        print(f"   Partial results may be saved in: {result_dir}")
    except Exception as e:
        print(f"\n\n❌ Error during training: {e}")
        import traceback
        traceback.print_exc()
        print(f"\n   Logs saved in: {result_dir}")
        sys.exit(1)


if __name__ == "__main__":
    main()
