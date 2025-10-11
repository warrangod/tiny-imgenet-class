#!/usr/bin/env python3
"""
Debug script to verify dataset loading and identify validation accuracy issue.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

import tensorflow as tf
import yaml
from src.data.tfrecord_creator import TinyImageNetTFDataset

def test_dataset_loading():
    """Test dataset loading with the exact same config as exp0c."""

    print("="*80)
    print("DEBUGGING DATASET LOADING FOR EXP0C_BASIC_CNN_30CLASSES")
    print("="*80)

    # Load the exact same config
    config_path = "configs/experiments/exp0c_basic_cnn_30classes.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    print(f"Config: {config['experiment_name']}")
    print(f"Expected batch size: {config['data']['batch_size']}")
    print(f"Expected image size: {config['data']['image_size']}")
    print(f"Expected num_classes: {config['data']['num_classes']}")

    # Create dataset with exact same config
    print("\nCreating dataset with same config...")
    dataset_creator = TinyImageNetTFDataset(
        data_dir=config['data']['data_dir'],
        batch_size=config['data']['batch_size'],  # This should be 64
        img_size=tuple(config['data']['image_size']),
        cache=config['data'].get('cache', True),
        augmentation_config=config['data'].get('augmentation', {}),
        num_classes=config['data'].get('num_classes', None),
        selected_classes=config['data'].get('selected_classes', None),
        train_val_split_ratio=config['data'].get('train_val_split_ratio', 0.8),
    )

    # Create datasets
    train_dataset, val_dataset, test_dataset = dataset_creator.create_datasets()

    print(f"\nActual dataset info:")
    print(f"  Batch size: {dataset_creator.batch_size}")
    print(f"  Image size: {dataset_creator.img_size}")
    print(f"  Num classes: {dataset_creator.num_classes}")

    # Test training dataset
    print(f"\nTesting training dataset:")
    train_batch_count = 0
    for images, labels in train_dataset:
        train_batch_count += 1
        if train_batch_count == 1:
            print(f"  First batch - Images shape: {images.shape}, Labels shape: {labels.shape}")
            print(f"  Image dtype: {images.dtype}")
            print(f"  Image range: [{tf.reduce_min(images):.3f}, {tf.reduce_max(images):.3f}]")
            print(f"  Labels range: [{tf.reduce_min(labels)}, {tf.reduce_max(labels)}]")
            print(f"  Unique labels in batch: {tf.unique(labels)[0].numpy()}")
        if train_batch_count >= 3:  # Just test first few batches
            break

    print(f"  Training batches seen: {train_batch_count}")

    # Test validation dataset
    print(f"\nTesting validation dataset:")
    val_batch_count = 0
    val_labels_all = []
    for images, labels in val_dataset:
        val_batch_count += 1
        val_labels_all.extend(labels.numpy())

        if val_batch_count == 1:
            print(f"  First batch - Images shape: {images.shape}, Labels shape: {labels.shape}")
            print(f"  Image dtype: {images.dtype}")
            print(f"  Image range: [{tf.reduce_min(images):.3f}, {tf.reduce_max(images):.3f}]")
            print(f"  Labels range: [{tf.reduce_min(labels)}, {tf.reduce_max(labels)}]")
            print(f"  Unique labels in batch: {tf.unique(labels)[0].numpy()}")

        if val_batch_count >= 50:  # Check ALL validation batches (3,000 samples / 64 = ~47 batches)
            break

    print(f"  Validation batches seen: {val_batch_count}")
    print(f"  Total validation samples seen: {len(val_labels_all)}")
    print(f"  Unique validation labels: {sorted(set(val_labels_all))}")

    # Check if labels are in correct range [0, num_classes-1]
    expected_labels = list(range(config['data']['num_classes']))
    actual_unique_labels = sorted(set(val_labels_all))

    print(f"\nLabel range verification:")
    print(f"  Expected labels: {expected_labels}")
    print(f"  Actual unique labels in validation: {actual_unique_labels}")

    if actual_unique_labels != expected_labels:
        print(f"  ❌ LABEL MISMATCH! Expected {len(expected_labels)} classes, got {len(actual_unique_labels)}")
        print(f"  Missing labels: {set(expected_labels) - set(actual_unique_labels)}")
        print(f"  Extra labels: {set(actual_unique_labels) - set(expected_labels)}")
    else:
        print(f"  ✅ Labels are correct!")

    # Test model prediction on validation data
    print(f"\nTesting model prediction on validation data...")
    try:
        from src.models.model_architectures import get_model

        # Create model
        model = get_model(
            model_name=config['model']['name'],
            input_shape=tuple(config['model']['input_shape']),
            num_classes=config['model']['num_classes'],
        )

        # Compile model
        model.compile(
            optimizer='sgd',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy'],
        )

        print(f"  Model created with {model.count_params():,} parameters")

        # Test prediction on first validation batch
        val_images, val_labels = next(iter(val_dataset.take(1)))
        predictions = model.predict(val_images, verbose=0)
        predicted_classes = tf.argmax(predictions, axis=1)

        print(f"  Validation batch shape: {val_images.shape}")
        print(f"  Predictions shape: {predictions.shape}")
        print(f"  Predicted classes range: [{tf.reduce_min(predicted_classes)}, {tf.reduce_max(predicted_classes)}]")
        print(f"  True labels range: [{tf.reduce_min(val_labels)}, {tf.reduce_max(val_labels)}]")

        # Calculate accuracy manually
        accuracy = tf.reduce_mean(tf.cast(predicted_classes == val_labels, tf.float32))
        print(f"  Manual accuracy calculation: {accuracy:.4f}")

        # Try full evaluation
        print(f"\nTesting full model evaluation on validation set...")
        eval_results = model.evaluate(val_dataset, steps=val_batch_count, verbose=1)
        print(f"  Evaluation results: {dict(zip(['loss', 'accuracy'], eval_results))}")

    except Exception as e:
        print(f"  ❌ Error during model testing: {e}")
        import traceback
        traceback.print_exc()

    print(f"\n" + "="*80)
    print("DEBUGGING COMPLETE")
    print("="*80)

if __name__ == "__main__":
    test_dataset_loading()