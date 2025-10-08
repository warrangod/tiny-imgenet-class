"""
Main Training Script for Tiny ImageNet Classification

This script trains four models (Basic CNN, ResNet18, ResNet50, Vision Transformer) on Tiny ImageNet:
1. Load augmented training dataset (2M samples)
2. Split into train (80%) and test (20%) for model comparison
3. Train each model with proper logging and checkpointing
4. Save best weights and training history
5. Generate comparison report

Assignment requirements addressed:
- Train from scratch (no pretrained weights)
- Basic logging and checkpointing
- Document overfitting/underfitting mitigation
- Explain evaluation criteria

All decisions based on EDA insights from notebooks/02_eda.ipynb
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import yaml

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))

import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.data.tfrecord_creator import TinyImageNetTFDataset
from src.models.model_architectures import get_model
from src.training.train_utils import (compile_model, create_callbacks,
                                      create_train_test_split,
                                      get_training_config,
                                      save_training_summary)

print(f"TensorFlow: {tf.__version__}")
print(f"NumPy: {np.__version__}")
print(f"GPU Devices: {tf.config.list_physical_devices('GPU')}")
print(f"Python: {sys.version}")

# ============================================================================
# CONFIGURATION
# ============================================================================

def load_config(config_path: str = './configs/training_config.yaml'):
    """Load training configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


# ============================================================================
# DATA PREPARATION
# ============================================================================

def prepare_datasets(config: dict):
    """
    Prepare training, test, and validation datasets.
    
    Data split strategy:
    - Augmented training data (2M samples) → split 80:20
      - Train: 1.6M samples (for training)
      - Test: 400K samples (for model comparison)
    - Validation data (10K samples) → kept separate for final evaluation
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Tuple of (train_ds, test_ds, val_ds, data_info)
    """
    print("\n" + "="*70)
    print("PREPARING DATASETS")
    print("="*70 + "\n")
    
    # Create TF dataset with augmentation
    data_config = config['data']
    tf_creator = TinyImageNetTFDataset(
        data_dir=data_config['data_dir'],
        batch_size=data_config['batch_size'],
        cache=data_config['cache'],
    )
    
    # Create augmented training and validation datasets
    print("Loading augmented dataset...")
    train_aug_ds, val_ds = tf_creator.create_datasets()
    
    # Calculate sizes
    augmentation_multiplier = tf_creator.aug_config['augmentation_multiplier']
    original_size = 100_000
    augmented_size = original_size * augmentation_multiplier
    
    train_size = int(augmented_size * data_config['train_split'])
    test_size = int(augmented_size * data_config['test_split'])
    
    print(f"\nSplitting augmented dataset ({augmented_size:,} samples):")
    print(f"  Train: {train_size:,} samples ({data_config['train_split']*100:.0f}%)")
    print(f"  Test:  {test_size:,} samples ({data_config['test_split']*100:.0f}%)")
    print(f"  Validation: 10,000 samples (kept separate)")
    
    # Split augmented data into train and test
    print("\nSplitting datasets...")
    train_ds, test_ds = create_train_test_split(
        train_aug_ds,
        train_size=train_size,
        test_size=test_size,
        batch_size=data_config['batch_size'],
        shuffle_buffer=data_config['shuffle_buffer'],
        seed=data_config['seed'],
    )
    
    # Data info
    data_info = {
        'train_size': train_size,
        'test_size': test_size,
        'val_size': 10_000,
        'batch_size': data_config['batch_size'],
        'num_classes': 200,
        'image_shape': (64, 64, 3),
        'augmentation_multiplier': augmentation_multiplier,
    }
    
    print("\n✅ Datasets prepared successfully!")
    print(f"   Train steps/epoch: {train_size // data_config['batch_size']:,}")
    print(f"   Test steps: {test_size // data_config['batch_size']:,}")
    print(f"   Val steps: {10_000 // data_config['batch_size']}")
    
    return train_ds, test_ds, val_ds, data_info


# ============================================================================
# MODEL TRAINING
# ============================================================================

def train_model(
    model_name: str,
    train_ds: tf.data.Dataset,
    test_ds: tf.data.Dataset,
    config: dict,
    data_info: dict,
):
    """
    Train a single model.
    
    Args:
        model_name: Name of model to train
        train_ds: Training dataset
        test_ds: Test dataset (for validation during training)
        config: Configuration dictionary
        data_info: Dataset information
        
    Returns:
        Tuple of (model, history, test_metrics)
    """
    print("\n" + "="*70)
    print(f"TRAINING: {model_name.upper()}")
    print("="*70 + "\n")
    
    # Get model-specific config
    model_config = config['models'].get(model_name, {})
    train_config = get_training_config(model_name)
    
    # Build model
    print(f"Building {model_name} model...")
    model = get_model(
        model_name,
        input_shape=data_info['image_shape'],
        num_classes=data_info['num_classes'],
        **model_config
    )
    
    print(f"\nModel Summary:")
    print(f"  Parameters: {model.count_params():,}")
    print(f"  Input shape: {model.input_shape}")
    print(f"  Output shape: {model.output_shape}")
    
    # Compile model
    print(f"\nCompiling model...")
    model = compile_model(
        model,
        optimizer=train_config['optimizer'],
        learning_rate=train_config['initial_lr'],
        loss=config['loss'],
    )
    
    print(f"  Optimizer: {train_config['optimizer']}")
    print(f"  Learning rate: {train_config['initial_lr']}")
    print(f"  Loss: {config['loss']}")
    print(f"  Metrics: accuracy, top-5 accuracy")
    
    # Create callbacks
    print(f"\nSetting up callbacks...")
    callbacks_list = create_callbacks(
        model_name=model_name,
        checkpoint_dir=config['paths']['checkpoint_dir'],
        log_dir=config['paths']['log_dir'],
        monitor_metric='val_accuracy',
        early_stopping_patience=train_config['early_stopping_patience'],
        reduce_lr_patience=train_config['reduce_lr_patience'],
        reduce_lr_factor=train_config['reduce_lr_factor'],
    )
    
    print(f"  Created {len(callbacks_list)} callbacks:")
    for cb in callbacks_list:
        print(f"    - {cb.__class__.__name__}")
    
    # Calculate steps
    steps_per_epoch = data_info['train_size'] // train_config['batch_size']
    validation_steps = data_info['test_size'] // train_config['batch_size']
    
    # Train model
    print(f"\nStarting training...")
    print(f"  Epochs: {train_config['epochs']}")
    print(f"  Batch size: {train_config['batch_size']}")
    print(f"  Steps per epoch: {steps_per_epoch:,}")
    print(f"  Validation steps: {validation_steps:,}")
    print(f"\nPress Ctrl+C to stop training early (best weights will be restored)\n")
    
    history = model.fit(
        train_ds,
        epochs=train_config['epochs'],
        validation_data=test_ds,
        callbacks=callbacks_list,
        verbose=1,
    )
    
    # Evaluate on test set
    print(f"\nEvaluating on test set...")
    test_results = model.evaluate(test_ds, verbose=0)
    test_metrics = {
        'test_loss': test_results[0],
        'test_accuracy': test_results[1],
        'test_top5_accuracy': test_results[2],
    }
    
    print(f"\nTest Results:")
    print(f"  Loss: {test_metrics['test_loss']:.4f}")
    print(f"  Accuracy: {test_metrics['test_accuracy']:.4f}")
    print(f"  Top-5 Accuracy: {test_metrics['test_top5_accuracy']:.4f}")
    
    # Save training summary
    save_training_summary(
        model_name=model_name,
        history=history,
        test_metrics=test_metrics,
        save_path=config['paths']['log_dir'],
    )
    
    print(f"\n✅ Training complete for {model_name}!")
    
    return model, history, test_metrics


# ============================================================================
# COMPARISON REPORT
# ============================================================================

def generate_comparison_report(results: dict, save_path: str = './logs'):
    """
    Generate comparison report for all models.
    
    Args:
        results: Dictionary of {model_name: (model, history, test_metrics)}
        save_path: Path to save report
    """
    print("\n" + "="*70)
    print("MODEL COMPARISON REPORT")
    print("="*70 + "\n")
    
    # Create comparison table
    comparison_data = []
    for model_name, (model, history, test_metrics) in results.items():
        comparison_data.append({
            'Model': model_name,
            'Parameters': f"{model.count_params():,}",
            'Test Accuracy': f"{test_metrics['test_accuracy']:.4f}",
            'Test Top-5 Acc': f"{test_metrics['test_top5_accuracy']:.4f}",
            'Test Loss': f"{test_metrics['test_loss']:.4f}",
            'Epochs Trained': len(history.history['loss']),
        })
    
    # Print table
    print(f"{'Model':<20} {'Parameters':<15} {'Test Acc':<12} {'Top-5 Acc':<12} {'Loss':<10} {'Epochs':<8}")
    print("-" * 95)
    for data in comparison_data:
        print(f"{data['Model']:<20} {data['Parameters']:<15} {data['Test Accuracy']:<12} "
              f"{data['Test Top-5 Acc']:<12} {data['Test Loss']:<10} {data['Epochs Trained']:<8}")
    
    # Find best model
    best_model = max(comparison_data, key=lambda x: float(x['Test Accuracy']))
    print(f"\n🏆 Best Model: {best_model['Model']} (Accuracy: {best_model['Test Accuracy']})")
    
    # Save to file
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)
    
    report_file = save_path / 'model_comparison.txt'
    with open(report_file, 'w') as f:
        f.write("MODEL COMPARISON REPORT\n")
        f.write("="*70 + "\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write(f"{'Model':<20} {'Parameters':<15} {'Test Acc':<12} {'Top-5 Acc':<12} {'Loss':<10} {'Epochs':<8}\n")
        f.write("-" * 95 + "\n")
        for data in comparison_data:
            f.write(f"{data['Model']:<20} {data['Parameters']:<15} {data['Test Accuracy']:<12} "
                   f"{data['Test Top-5 Acc']:<12} {data['Test Loss']:<10} {data['Epochs Trained']:<8}\n")
        
        f.write(f"\nBest Model: {best_model['Model']} (Accuracy: {best_model['Test Accuracy']})\n")
    
    print(f"\n📄 Comparison report saved to: {report_file}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train Tiny ImageNet models')
    parser.add_argument('--config', type=str, default='./configs/training_config.yaml',
                       help='Path to training config file')
    parser.add_argument('--models', nargs='+', default=['basic_cnn', 'resnet18', 'resnet50', 'vit'],
                       help='Models to train (default: all)')
    parser.add_argument('--skip-trained', action='store_true',
                       help='Skip models that already have saved weights')
    
    args = parser.parse_args()
    
    # Load config
    print("\nLoading configuration...")
    config = load_config(args.config)
    print(f"✅ Configuration loaded from {args.config}")
    
    # Set GPU memory growth (prevent OOM errors)
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"✅ GPU memory growth enabled for {len(gpus)} GPU(s)")
        except RuntimeError as e:
            print(f"⚠️ Could not set GPU memory growth: {e}")
    
    # Prepare datasets
    train_ds, test_ds, val_ds, data_info = prepare_datasets(config)
    
    # Train models
    results = {}
    for model_name in args.models:
        if model_name not in config['models']:
            print(f"\n⚠️ Warning: {model_name} not in config, skipping...")
            continue
        
        # Check if already trained
        checkpoint_path = Path(config['paths']['checkpoint_dir']) / model_name / 'best_model.h5'
        if args.skip_trained and checkpoint_path.exists():
            print(f"\n⏭️ Skipping {model_name} (checkpoint exists)")
            continue
        
        try:
            model, history, test_metrics = train_model(
                model_name=model_name,
                train_ds=train_ds,
                test_ds=test_ds,
                config=config,
                data_info=data_info,
            )
            results[model_name] = (model, history, test_metrics)
        except KeyboardInterrupt:
            print(f"\n\n⚠️ Training interrupted by user for {model_name}")
            break
        except Exception as e:
            print(f"\n\n❌ Error training {model_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Generate comparison report
    if results:
        generate_comparison_report(results, save_path=config['paths']['log_dir'])
    
    print("\n" + "="*70)
    print("🎉 ALL TRAINING COMPLETE!")
    print("="*70)
    print(f"\nCheckpoints saved to: {config['paths']['checkpoint_dir']}")
    print(f"Logs saved to: {config['paths']['log_dir']}")
    print(f"\nNext steps:")
    print(f"  1. Review training logs in TensorBoard")
    print(f"  2. Evaluate best model on validation set")
    print(f"  3. Analyze per-class performance")
    print(f"  4. Generate final evaluation report")


if __name__ == "__main__":
    main()
