#!/usr/bin/env python3
"""
Evaluate trained Basic CNN and ResNet18 models and update comparison report.
"""

import os
import sys
import json
import time
import numpy as np
import tensorflow as tf
from pathlib import Path

# Add src to path
sys.path.insert(0, '/app')
from src.data.tfrecord_creator import TinyImageNetTFDataset
from src.models.model_architectures import get_model

def load_config(config_path):
    """Load YAML config file."""
    import yaml
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def evaluate_model(model_name, config_path, checkpoint_path):
    """Evaluate a trained model."""
    print(f"\n{'='*80}")
    print(f"Evaluating {model_name}")
    print(f"{'='*80}\n")
    
    # Load config
    config = load_config(config_path)
    
    # Create dataset
    print("Loading dataset...")
    dataset_creator = TinyImageNetTFDataset(
        data_dir=config['data']['data_dir'],
        batch_size=config['data']['batch_size'],
        img_size=tuple(config['data']['image_size']),
        num_classes=config['data']['num_classes'],
        augmentation_config=config['data'].get('augmentation', {}),
        cache=config['data'].get('cache', False)
    )
    
    train_dataset, val_dataset = dataset_creator.create_datasets()
    
    # Build model
    print(f"Building model: {model_name}...")
    model = get_model(
        model_name=model_name,
        input_shape=tuple(config['model']['input_shape']),
        num_classes=config['model']['num_classes']
    )
    
    # Load weights
    print(f"Loading weights from {checkpoint_path}...")
    model.load_weights(checkpoint_path)
    
    # Compile model (needed for evaluation)
    model.compile(
        optimizer='sgd',  # Doesn't matter for evaluation
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.SparseTopKCategoricalAccuracy(k=5, name='top5_accuracy')]
    )
    
    # Count parameters
    params = model.count_params()
    print(f"Model parameters: {params:,}")
    
    # Evaluate on validation set
    print("\nEvaluating on validation set...")
    val_results = model.evaluate(val_dataset, verbose=1, return_dict=True)
    
    val_accuracy = val_results['accuracy']
    val_top5 = val_results['top5_accuracy']
    
    print(f"\nValidation Accuracy: {val_accuracy*100:.2f}%")
    print(f"Validation Top-5: {val_top5*100:.2f}%")
    
    # Measure inference time
    print("\nMeasuring inference time...")
    # Create a single batch for timing
    sample_batch = next(iter(val_dataset.take(1)))
    images = sample_batch[0]
    
    # Warmup
    for _ in range(10):
        _ = model(images, training=False)
    
    # Time inference
    times = []
    for _ in range(100):
        start = time.time()
        _ = model(images, training=False)
        times.append((time.time() - start) * 1000)  # Convert to ms
    
    avg_inference_time = np.mean(times)
    print(f"Average inference time: {avg_inference_time:.2f} ms")
    
    return {
        'model_name': model_name,
        'parameters': int(params),
        'val_accuracy': float(val_accuracy),
        'val_top5': float(val_top5),
        'inference_time_ms': float(avg_inference_time)
    }

def update_comparison_report(results_list):
    """Update comparison report with all results."""

    # Load existing experiment_results.json
    results_file = Path('/app/experiments/logs/experiment_results.json')
    if results_file.exists():
        with open(results_file, 'r') as f:
            existing_results = json.load(f)
    else:
        existing_results = []
    
    # Merge results (keep existing ViT result, add new ones)
    all_results = []
    
    # Keep ViT result
    for res in existing_results:
        if res['model_name'] == 'vit_small_16':
            all_results.append(res)
    
    # Add new results for basic_cnn and resnet18
    for new_res in results_list:
        model_name = new_res['model_name']
        
        # Find corresponding config
        if model_name == 'basic_cnn':
            config_path = '/app/configs/experiments/exp0c_basic_cnn_30classes.yaml'
        elif model_name == 'resnet18':
            config_path = '/app/configs/experiments/exp0_quick_test_30classes.yaml'
        else:
            continue
        
        config = load_config(config_path)
        
        result_dict = {
            'experiment_name': config['experiment_name'],
            'model_name': model_name,
            'description': config['description'],
            'parameters': new_res['parameters'],
            'training_epochs': config['training']['epochs'],
            'training_time_hours': None,  # We don't have this from checkpoint
            'final_train_accuracy': None,
            'final_val_accuracy': new_res['val_accuracy'],
            'best_val_accuracy': new_res['val_accuracy'],  # Assume checkpoint is best
            'final_train_top5': None,
            'final_val_top5': new_res['val_top5'],
            'inference_time_ms': new_res['inference_time_ms'],
            'expected_results': config.get('expected_results', {})
        }
        all_results.append(result_dict)
    
    # Save updated results
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n✅ Updated {results_file}")
    
    # Generate comparison report
    report_file = Path('/app/experiments/logs/comparison_report.txt')
    report_file.parent.mkdir(parents=True, exist_ok=True)
    with open(report_file, 'w') as f:
        f.write("EXPERIMENT COMPARISON REPORT\n")
        f.write("="*80 + "\n\n")
        f.write(f"{'Model':<20} {'Params (M)':<12} {'Val Acc':<10} {'Top-5':<10} {'Infer (ms)':<12} {'Train (hrs)':<12}\n")
        f.write("-"*80 + "\n")
        
        for result in sorted(all_results, key=lambda x: x['model_name']):
            model = result['model_name']
            params = result['parameters'] / 1e6
            val_acc = result['best_val_accuracy'] * 100
            top5 = result['final_val_top5'] * 100 if result['final_val_top5'] else 0
            infer = result['inference_time_ms']
            train_hrs = result['training_time_hours'] if result['training_time_hours'] else 0
            
            f.write(f"{model:<20} {params:<12.2f} {val_acc:<10.2f} {top5:<10.2f} {infer:<12.2f} {train_hrs:<12.2f}\n")
    
    print(f"✅ Updated {report_file}\n")
    
    # Display report
    with open(report_file, 'r') as f:
        print(f.read())

def main():
    """Main evaluation function."""
    
    # Define models to evaluate
    models_to_evaluate = [
        {
            'name': 'basic_cnn',
            'config': '/app/configs/experiments/exp0c_basic_cnn_30classes.yaml',
            'checkpoint': '/app/experiments/checkpoints/basic_cnn/best_model.h5'
        },
        {
            'name': 'resnet18',
            'config': '/app/configs/experiments/exp0_quick_test_30classes.yaml',
            'checkpoint': '/app/experiments/checkpoints/resnet18/best_model.h5'
        }
    ]
    
    results = []
    
    for model_info in models_to_evaluate:
        try:
            result = evaluate_model(
                model_name=model_info['name'],
                config_path=model_info['config'],
                checkpoint_path=model_info['checkpoint']
            )
            results.append(result)
        except Exception as e:
            print(f"\n❌ Error evaluating {model_info['name']}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    if results:
        print(f"\n{'='*80}")
        print("Updating comparison report...")
        print(f"{'='*80}\n")
        update_comparison_report(results)
    else:
        print("\n❌ No models successfully evaluated")
        return 1
    
    return 0

if __name__ == '__main__':
    sys.exit(main())
