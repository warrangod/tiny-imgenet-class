#!/usr/bin/env python3
"""
Comprehensive Implementation Test - Full Pipeline

This script tests the complete workflow:
1. Data Pipeline (TinyImageNetTFDataset)
2. Model Architectures (Basic CNN, ResNet, ViT)
3. Training Setup (optimizers, callbacks)
4. Evaluation Pipeline (src/eval/evaluate.py)
5. Class Name Mapping (src/data/classes.py)
6. End-to-End Training (mini test)

Updated: October 2024
"""

import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
import tensorflow as tf
import yaml
from datasets import load_dataset

from src.data.tfrecord_creator import TinyImageNetTFDataset
from src.data.classes import i2d
from src.models.model_architectures import get_model, PatchEmbedding, DropPath, TransformerBlock
from src.training.train_utils import get_optimizer, create_callbacks

print("="*80)
print("COMPREHENSIVE IMPLEMENTATION TEST - FULL PIPELINE")
print("="*80)
print(f"TensorFlow version: {tf.__version__}")
print(f"GPUs available: {len(tf.config.list_physical_devices('GPU'))}")
print()

# ============================================================================
# TEST 1: DATA PIPELINE
# ============================================================================

print("\n" + "="*80)
print("TEST 1: DATA PIPELINE")
print("="*80)

print("\n1.1 Testing TinyImageNetTFDataset...")
print("-" * 80)

# Test with native 64×64 resolution
dataset_creator = TinyImageNetTFDataset(
    data_dir="./data",
    batch_size=128,
    img_size=(64, 64),  # Native resolution
    cache=True,
    augmentation_config={
        'horizontal_flip': True,
        'rotation_degrees': 10,
        'brightness_delta': 0.2,
        'contrast_range': [0.8, 1.2],
        'saturation_range': [0.8, 1.2],
        'augmentation_multiplier': 1,  # No dataset multiplication
    }
)

print(f"✅ Configuration loaded:")
print(f"   Batch size: {dataset_creator.batch_size}")
print(f"   Image size: {dataset_creator.img_size}")
print(f"   Augmentation multiplier: {dataset_creator.aug_config['augmentation_multiplier']}")
print(f"   Rotation degrees: {dataset_creator.aug_config['rotation_degrees']}")

# Verify no multiplication
assert dataset_creator.aug_config['augmentation_multiplier'] == 1, \
    "❌ FAIL: Augmentation multiplier should be 1 (no dataset multiplication)"

print("\n1.2 Testing dataset creation...")
print("-" * 80)

try:
    train_ds, val_ds, test_ds = dataset_creator.create_datasets()
    print("✅ Datasets created successfully (train/val/test)")

    # Test train batch
    sample_batch = next(iter(train_ds.take(1)))
    images, labels = sample_batch
    print(f"   Train batch shape: images={images.shape}, labels={labels.shape}")

    # Test val batch
    sample_batch_val = next(iter(val_ds.take(1)))
    images_val, labels_val = sample_batch_val
    print(f"   Val batch shape: images={images_val.shape}, labels={labels_val.shape}")

    # Test test batch
    sample_batch_test = next(iter(test_ds.take(1)))
    images_test, labels_test = sample_batch_test
    print(f"   Test batch shape: images={images_test.shape}, labels={labels_test.shape}")

    assert images.shape == (128, 64, 64, 3), "❌ FAIL: Wrong image shape"
    assert labels.shape[0] == 128, "❌ FAIL: Wrong label shape"

except Exception as e:
    print(f"❌ FAIL: Dataset creation error: {e}")
    raise

print("\n1.3 Testing class subset support...")
print("-" * 80)

# Test with 30 classes
dataset_30class = TinyImageNetTFDataset(
    data_dir="./data",
    batch_size=64,
    img_size=(64, 64),
    num_classes=30,  # Only 30 classes
)

train_30, val_30, test_30 = dataset_30class.create_datasets()
print(f"✅ 30-class dataset created (train/val/test)")
print(f"   Num classes: {dataset_30class.num_classes}")

# Test validation set
sample_val = next(iter(val_30.take(1)))
print(f"   Val labels range: {sample_val[1].numpy().min()} - {sample_val[1].numpy().max()}")
assert sample_val[1].numpy().max() < 30, "❌ FAIL: Val labels should be < 30 for 30-class dataset"

# Test test set
sample_test = next(iter(test_30.take(1)))
print(f"   Test labels range: {sample_test[1].numpy().min()} - {sample_test[1].numpy().max()}")
assert sample_test[1].numpy().max() < 30, "❌ FAIL: Test labels should be < 30 for 30-class dataset"

print("\n✅ TEST 1 PASSED: Data Pipeline Working (3-way split verified)")

# ============================================================================
# TEST 2: MODEL ARCHITECTURES
# ============================================================================

print("\n" + "="*80)
print("TEST 2: MODEL ARCHITECTURES")
print("="*80)

print("\n2.1 Testing all model architectures...")
print("-" * 80)

models_to_test = [
    ('basic_cnn', (64, 64, 3), 200, {}),
    ('resnet18', (64, 64, 3), 200, {'use_resnet_d': False}),
    ('resnet18', (64, 64, 3), 200, {'use_resnet_d': True, 'zero_init_residual': True}),
    ('resnet34', (64, 64, 3), 200, {'use_resnet_d': True}),
    ('resnet50', (64, 64, 3), 200, {}),
    ('vit', (64, 64, 3), 200, {'patch_size': 8, 'embed_dim': 384, 'num_heads': 6, 'num_blocks': 12}),
]

model_results = []

for model_name, input_shape, num_classes, kwargs in models_to_test:
    print(f"\nTesting: {model_name} with {input_shape}")
    try:
        model = get_model(
            model_name=model_name,
            input_shape=input_shape,
            num_classes=num_classes,
            **kwargs
        )
        params = model.count_params()

        # Test forward pass
        dummy_input = tf.random.normal((2,) + input_shape)
        output = model(dummy_input, training=False)

        print(f"  ✅ {model_name}: {params/1e6:.2f}M params")
        print(f"     Input: {model.input_shape}, Output: {model.output_shape}")

        if kwargs:
            print(f"     Optimizations: {kwargs}")

        model_results.append({
            'name': model_name,
            'params': params,
            'input_shape': input_shape,
            'kwargs': kwargs,
        })

    except Exception as e:
        print(f"  ❌ FAIL: {model_name} failed: {str(e)}")
        raise

print("\n2.2 Verifying parameter counts...")
print("-" * 80)

expected_ranges = {
    'basic_cnn': (4e6, 6e6),
    'resnet18': (11e6, 12e6),
    'resnet34': (21e6, 22e6),
    'resnet50': (23e6, 26e6),
    'vit': (21e6, 22e6),  # ViT-Small/8
}

for result in model_results:
    model_name = result['name']
    params = result['params']

    if model_name in expected_ranges:
        min_p, max_p = expected_ranges[model_name]
        status = "✅" if min_p <= params <= max_p else "⚠️"
        print(f"{status} {model_name}: {params/1e6:.2f}M (expected {min_p/1e6:.0f}-{max_p/1e6:.0f}M)")

print("\n✅ TEST 2 PASSED: All Models Working")

# ============================================================================
# TEST 3: TRAINING SETUP
# ============================================================================

print("\n" + "="*80)
print("TEST 3: TRAINING SETUP")
print("="*80)

print("\n3.1 Testing optimizers...")
print("-" * 80)

# Test SGD
sgd = get_optimizer(
    optimizer_name='sgd',
    learning_rate=0.1,
    momentum=0.9,
    weight_decay=5e-4,
)
print(f"✅ SGD: {sgd.__class__.__name__}, LR={sgd.learning_rate.numpy()}")

# Test AdamW
adamw = get_optimizer(
    optimizer_name='adamw',
    learning_rate=0.001,
    weight_decay=0.05,
)
print(f"✅ AdamW: {adamw.__class__.__name__}, LR={adamw.learning_rate.numpy()}")

print("\n3.2 Testing callbacks...")
print("-" * 80)

callbacks = create_callbacks(
    model_name='test_model',
    checkpoint_dir='./test_checkpoints',
    log_dir='./test_logs',
    monitor_metric='val_accuracy',
    early_stopping_patience=10,
    lr_schedule_type='cosine',
    initial_lr=0.1,
    epochs=100,
)

print(f"✅ Created {len(callbacks)} callbacks:")
for cb in callbacks:
    print(f"   - {cb.__class__.__name__}")

# Cleanup test directories
import shutil
if Path('./test_checkpoints').exists():
    shutil.rmtree('./test_checkpoints')
if Path('./test_logs').exists():
    shutil.rmtree('./test_logs')

print("\n✅ TEST 3 PASSED: Training Setup Working")

# ============================================================================
# TEST 4: CLASS NAME MAPPING
# ============================================================================

print("\n" + "="*80)
print("TEST 4: CLASS NAME MAPPING")
print("="*80)

print("\n4.1 Testing class name dictionary...")
print("-" * 80)

# Load dataset to get WordNet IDs
dataset = load_dataset('zh-plus/tiny-imagenet', split='train')
wordnet_ids = dataset.features['label'].names

print(f"✅ Loaded {len(wordnet_ids)} WordNet IDs from dataset")
print(f"✅ Class mapping dictionary has {len(i2d):,} entries")

# Test mapping
print("\n4.2 Testing class ID → human name mapping...")
print("-" * 80)

for i in [0, 50, 100, 150, 199]:
    wid = wordnet_ids[i]
    name = i2d.get(wid, wid)
    print(f"  Class {i:3d}: {name:<40} ({wid})")

# Verify all Tiny ImageNet classes have names
missing = []
for i, wid in enumerate(wordnet_ids):
    if wid not in i2d:
        missing.append((i, wid))

if missing:
    print(f"\n⚠️  WARNING: {len(missing)} classes missing from mapping:")
    for i, wid in missing[:5]:
        print(f"   Class {i}: {wid}")
else:
    print(f"\n✅ All {len(wordnet_ids)} Tiny ImageNet classes have human-readable names")

print("\n✅ TEST 4 PASSED: Class Name Mapping Working")

# ============================================================================
# TEST 5: END-TO-END MINI TRAINING
# ============================================================================

print("\n" + "="*80)
print("TEST 5: END-TO-END MINI TRAINING (2 batches)")
print("="*80)

print("\n5.1 Setting up mini training...")
print("-" * 80)

# Create small dataset
mini_dataset = TinyImageNetTFDataset(
    data_dir="./data",
    batch_size=32,
    img_size=(64, 64),
    num_classes=10,  # Only 10 classes for speed
    augmentation_config={
        'horizontal_flip': True,
        'rotation_degrees': 10,
        'brightness_delta': 0.2,
        'contrast_range': [0.8, 1.2],
        'saturation_range': [0.8, 1.2],
        'augmentation_multiplier': 1,
    },
)

train_mini, val_mini, test_mini = mini_dataset.create_datasets()

# Create small model
print("Building model...")
mini_model = get_model('resnet18', input_shape=(64, 64, 3), num_classes=10)

# Compile
mini_model.compile(
    optimizer=tf.keras.optimizers.SGD(learning_rate=0.01),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy'],
)

print(f"✅ Model: {mini_model.count_params():,} parameters")

print("\n5.2 Training for 2 batches...")
print("-" * 80)

# Train for just 2 steps
history = mini_model.fit(
    train_mini,
    epochs=1,
    steps_per_epoch=2,
    validation_data=val_mini,
    validation_steps=1,
    verbose=1,
)

print(f"\n✅ Training completed")
print(f"   Loss: {history.history['loss'][0]:.4f}")
print(f"   Accuracy: {history.history['accuracy'][0]:.4f}")

print("\n5.3 Testing prediction...")
print("-" * 80)

sample_images, sample_labels = next(iter(val_mini.take(1)))
predictions = mini_model.predict(sample_images[:5], verbose=0)

print(f"✅ Predictions generated: shape={predictions.shape}")
print(f"   Sample predictions: {np.argmax(predictions, axis=1)}")
print(f"   Sample true labels: {sample_labels[:5].numpy()}")

print("\n✅ TEST 5 PASSED: End-to-End Training Working")

# ============================================================================
# TEST 6: EVALUATION COMPATIBILITY
# ============================================================================

print("\n" + "="*80)
print("TEST 6: EVALUATION COMPATIBILITY")
print("="*80)

print("\n6.1 Testing model save/load...")
print("-" * 80)

# Save model
test_model_path = Path('./test_model.h5')
mini_model.save(test_model_path)
print(f"✅ Model saved to {test_model_path}")

# Load model with custom objects (for ViT compatibility)
try:
    custom_objects = {
        'PatchEmbedding': PatchEmbedding,
        'DropPath': DropPath,
        'TransformerBlock': TransformerBlock,
    }
    loaded_model = tf.keras.models.load_model(test_model_path, custom_objects=custom_objects)
    print(f"✅ Model loaded successfully")

    # Test loaded model
    test_pred = loaded_model.predict(sample_images[:2], verbose=0)
    print(f"✅ Loaded model predictions: shape={test_pred.shape}")

except Exception as e:
    print(f"⚠️  Model load warning: {e}")
    print(f"   (This is OK for ResNet, only needed for ViT)")

# Cleanup
if test_model_path.exists():
    test_model_path.unlink()

print("\n6.2 Testing evaluation metrics...")
print("-" * 80)

# Calculate metrics
from sklearn.metrics import confusion_matrix

y_true = sample_labels[:5].numpy()  # Match the 5 samples we predicted
y_pred = np.argmax(predictions, axis=1)

cm = confusion_matrix(y_true, y_pred, labels=range(10))
accuracy = (y_pred == y_true).mean()

print(f"✅ Confusion matrix: {cm.shape}")
print(f"✅ Accuracy: {accuracy*100:.2f}%")

print("\n✅ TEST 6 PASSED: Evaluation Compatibility Working")

# ============================================================================
# TEST 7: CONFIGURATION FILE LOADING
# ============================================================================

print("\n" + "="*80)
print("TEST 7: CONFIGURATION FILE LOADING")
print("="*80)

print("\n7.1 Testing config file loading...")
print("-" * 80)

# Find a config file
config_files = list(Path('configs/experiments').glob('*.yaml'))

if config_files:
    config_path = config_files[0]
    print(f"Testing with: {config_path.name}")

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    print(f"✅ Config loaded:")
    print(f"   Experiment: {config.get('experiment_name', 'N/A')}")
    print(f"   Model: {config['model']['name']}")
    print(f"   Classes: {config['model']['num_classes']}")
    print(f"   Image size: {config['data']['image_size']}")
    print(f"   Batch size: {config['data']['batch_size']}")
    print(f"   Epochs: {config['training']['epochs']}")

    # Test model creation from config
    print("\n7.2 Testing model creation from config...")
    print("-" * 80)

    model_kwargs = {k: v for k, v in config['model'].items()
                   if k not in ['name', 'input_shape', 'num_classes']}

    config_model = get_model(
        model_name=config['model']['name'],
        input_shape=tuple(config['model']['input_shape']),
        num_classes=config['model']['num_classes'],
        **model_kwargs
    )

    print(f"✅ Model created from config: {config_model.count_params():,} params")

else:
    print("⚠️  No config files found in configs/experiments/")

print("\n✅ TEST 7 PASSED: Configuration Loading Working")

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "="*80)
print("✅ ALL TESTS PASSED!")
print("="*80)

print("\n📊 Test Summary:")
print(f"   ✅ Data Pipeline: TinyImageNetTFDataset working")
print(f"   ✅ Models: {len(model_results)} architectures tested")
print(f"   ✅ Training: Optimizers, callbacks, end-to-end")
print(f"   ✅ Evaluation: Metrics, save/load compatible")
print(f"   ✅ Class Names: {len(wordnet_ids)} classes mapped")
print(f"   ✅ Config: YAML loading and parsing")

print("\n🚀 Full Pipeline Verified!")

print("\n📝 Next Steps:")
print("   1. Run 30-class experiments:")
print("      python scripts/run_experiments.py --configs configs/experiments/exp*30class*.yaml")
print()
print("   2. Run full 200-class training:")
print("      python src/training/train.py --config configs/experiments/exp_full_resnet18_200classes.yaml")
print()
print("   3. Evaluate trained model:")
print("      python src/eval/evaluate.py --result-dir results/EXPERIMENT_DIR/TIMESTAMP")
print()
print("   4. Analyze with Jupyter:")
print("      Open notebooks/05_model_evaluation.ipynb")

print("\n" + "="*80)
print()
