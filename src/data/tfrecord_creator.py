"""
Convert Tiny ImageNet dataset to TensorFlow Dataset format.

This script converts the HuggingFace dataset to TensorFlow Dataset format
with proper preprocessing and augmentation pipelines.
"""

import os
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import tensorflow as tf
from datasets import load_dataset
from tqdm import tqdm


class TinyImageNetTFDataset:
    """Convert and prepare TensorFlow Dataset for Tiny ImageNet."""

    def __init__(
        self,
        data_dir: str = "./data",
        batch_size: int = 32,
        img_size: Tuple[int, int] = (64, 64),
        cache: bool = True,
        augmentation_config: Optional[Dict] = None,
    ):
        """
        Initialize TensorFlow dataset creator.

        Args:
            data_dir: Directory containing the dataset
            batch_size: Batch size for training
            img_size: Target image size (height, width)
            cache: Whether to cache the dataset in memory
            augmentation_config: Dictionary of augmentation parameters
        """
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.img_size = img_size
        self.cache = cache

        self.processed_dir = self.data_dir / "processed"
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        self.num_classes = 200  # Tiny ImageNet has 200 classes

        # Augmentation configuration (based on EDA insights: limited data requires augmentation)
        # Strategy: Augment training data from 500 samples/class to 10,000 samples/class
        self.aug_config = augmentation_config or {
            'horizontal_flip': True,
            'vertical_flip': True,
            'rotation_degrees': 20,
            'brightness_delta': 0.1,
            'contrast_range': (0.9, 1.1),
            'saturation_range': (0.9, 1.1),
            'augmentation_multiplier': 20,  # 500 * 20 = 10,000 samples per class
        }

    def load_hf_dataset(self) -> Dict:
        """
        Load the HuggingFace dataset.

        Returns:
            HuggingFace dataset dictionary
        """
        print("Loading Tiny ImageNet from HuggingFace...")
        dataset = load_dataset("zh-plus/tiny-imagenet")
        return dataset

    def preprocess_image(
        self, image: tf.Tensor, augment: bool = False
    ) -> tf.Tensor:
        """
        Preprocess image with normalization and optional augmentation.

        Args:
            image: Input image tensor
            augment: Whether to apply data augmentation

        Returns:
            Preprocessed image tensor
        """
        # Ensure image is the correct size
        image = tf.image.resize(image, self.img_size)

        if augment:
            # Random horizontal flip (natural for most objects)
            if self.aug_config['horizontal_flip']:
                image = tf.image.random_flip_left_right(image)

            # Random vertical flip (increases augmentation diversity)
            if self.aug_config['vertical_flip']:
                image = tf.image.random_flip_up_down(image)

            # Random rotation (helps with rotation invariance)
            if self.aug_config['rotation_degrees'] > 0:
                max_rotation = self.aug_config['rotation_degrees'] * (3.14159 / 180.0)
                random_angle = tf.random.uniform([], -max_rotation, max_rotation)
                image = self._rotate_image(image, random_angle)

            # Random brightness adjustment (handles lighting variations)
            if self.aug_config['brightness_delta'] > 0:
                image = tf.image.random_brightness(image, max_delta=self.aug_config['brightness_delta'])

            # Random contrast adjustment (handles exposure variations)
            contrast_range = self.aug_config['contrast_range']
            image = tf.image.random_contrast(image, lower=contrast_range[0], upper=contrast_range[1])

            # Random saturation adjustment (handles color variations)
            saturation_range = self.aug_config['saturation_range']
            image = tf.image.random_saturation(image, lower=saturation_range[0], upper=saturation_range[1])

            # Clip values to [0, 255]
            image = tf.clip_by_value(image, 0, 255)

        # Normalize to [0, 1]
        image = tf.cast(image, tf.float32) / 255.0

        # Standardize using ImageNet statistics
        # EDA insight: Using ImageNet stats as our pixel distribution is similar
        # Mean RGB from EDA: [123.3, 115.7, 104.4] normalized ≈ [0.48, 0.45, 0.41]
        mean = tf.constant([0.485, 0.456, 0.406])
        std = tf.constant([0.229, 0.224, 0.225])
        image = (image - mean) / std

        return image

    def _rotate_image(self, image: tf.Tensor, angle: tf.Tensor) -> tf.Tensor:
        """
        Rotate image by given angle in radians.

        Args:
            image: Input image tensor
            angle: Rotation angle in radians

        Returns:
            Rotated image tensor
        """
        # Use native TensorFlow rotation
        # Convert angle from radians to degrees for tf.raw_ops.ImageProjectiveTransformV3
        # We'll use a simple affine transformation matrix

        # Get image dimensions
        height = tf.cast(tf.shape(image)[0], tf.float32)
        width = tf.cast(tf.shape(image)[1], tf.float32)

        # Create rotation matrix
        cos_angle = tf.cos(angle)
        sin_angle = tf.sin(angle)

        # Center coordinates
        cx = width / 2.0
        cy = height / 2.0

        # Rotation matrix (rotate around center)
        # Transform: translate to origin, rotate, translate back
        transform = [
            cos_angle, -sin_angle, (1.0 - cos_angle) * cx + sin_angle * cy,
            sin_angle, cos_angle, (1.0 - cos_angle) * cy - sin_angle * cx,
            0.0, 0.0
        ]

        # Apply transformation
        image_rotated = tf.raw_ops.ImageProjectiveTransformV3(
            images=tf.expand_dims(image, 0),
            transforms=tf.expand_dims(transform, 0),
            output_shape=tf.shape(image)[:2],
            fill_mode='REFLECT',
            interpolation='BILINEAR',
            fill_value=0.0
        )

        return tf.squeeze(image_rotated, 0)

    def hf_to_tf_generator(self, hf_dataset, augment: bool = False):
        """
        Generator to convert HuggingFace dataset to TensorFlow format.

        Args:
            hf_dataset: HuggingFace dataset split
            augment: Whether to apply augmentation

        Yields:
            Tuple of (image, label)
        """
        for example in hf_dataset:
            # Convert PIL image to numpy array
            image = np.array(example['image'])

            # Ensure image is RGB (some images might be grayscale)
            if len(image.shape) == 2:
                image = np.stack([image] * 3, axis=-1)

            label = example['label']

            yield image, label

    def create_tf_dataset(
        self,
        hf_dataset,
        augment: bool = False,
        shuffle: bool = True,
        repeat: bool = False,
    ) -> tf.data.Dataset:
        """
        Create TensorFlow Dataset from HuggingFace dataset.

        Args:
            hf_dataset: HuggingFace dataset split
            augment: Whether to apply data augmentation
            shuffle: Whether to shuffle the dataset
            repeat: Whether to repeat the dataset indefinitely

        Returns:
            TensorFlow Dataset
        """
        # Create dataset from generator
        dataset = tf.data.Dataset.from_generator(
            lambda: self.hf_to_tf_generator(hf_dataset, augment),
            output_signature=(
                tf.TensorSpec(shape=(64, 64, 3), dtype=tf.uint8),
                tf.TensorSpec(shape=(), dtype=tf.int64),
            ),
        )

        # Cache the dataset before augmentation for efficiency
        if self.cache:
            dataset = dataset.cache()

        # For training with augmentation multiplier: repeat dataset to generate more samples
        # EDA insight: 500 samples/class is limited, so we augment to 10,000 samples/class
        if augment and self.aug_config.get('augmentation_multiplier', 1) > 1:
            multiplier = self.aug_config['augmentation_multiplier']
            dataset = dataset.repeat(multiplier)

        # Shuffle - important to shuffle AFTER repeat for diversity
        if shuffle:
            buffer_size = 10000 if not augment else 50000  # Larger buffer for augmented data
            dataset = dataset.shuffle(buffer_size=buffer_size, reshuffle_each_iteration=True)

        # Preprocess images (with augmentation if enabled)
        # Each repeat will get different augmentation due to random operations
        dataset = dataset.map(
            lambda img, label: (self.preprocess_image(img, augment), label),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

        # Batch
        dataset = dataset.batch(self.batch_size)

        # Repeat indefinitely if requested (for training loops)
        if repeat:
            dataset = dataset.repeat()

        # Prefetch for performance
        dataset = dataset.prefetch(tf.data.AUTOTUNE)

        return dataset

    def create_datasets(self) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
        """
        Create train and validation TensorFlow datasets.

        Returns:
            Tuple of (train_dataset, val_dataset)
        """
        print("Creating TensorFlow Datasets...")

        # Load HuggingFace dataset
        hf_dataset = self.load_hf_dataset()

        # Create training dataset (with augmentation)
        print("\nCreating training dataset...")
        train_dataset = self.create_tf_dataset(
            hf_dataset['train'],
            augment=True,
            shuffle=True,
            repeat=False,
        )

        # Create validation dataset (without augmentation)
        print("Creating validation dataset...")
        val_dataset = self.create_tf_dataset(
            hf_dataset['valid'],
            augment=False,
            shuffle=False,
            repeat=False,
        )

        # Calculate dataset sizes
        train_size_original = len(hf_dataset['train'])
        val_size = len(hf_dataset['valid'])

        # Calculate augmented training size
        augmentation_multiplier = self.aug_config.get('augmentation_multiplier', 1)
        train_size_augmented = train_size_original * augmentation_multiplier

        print(f"\nDataset creation completed!")
        print(f"Original training samples: {train_size_original:,}")
        print(f"Augmentation multiplier: {augmentation_multiplier}x")
        print(f"Augmented training samples: {train_size_augmented:,}")
        print(f"  → Samples per class: {train_size_augmented // self.num_classes} (from 500)")
        print(f"Validation samples: {val_size:,}")
        print(f"Batch size: {self.batch_size}")
        print(f"Training steps per epoch: {train_size_augmented // self.batch_size:,}")
        print(f"Validation steps: {val_size // self.batch_size}")

        # Save dataset info
        self._save_dataset_info(train_size_augmented, val_size)

        return train_dataset, val_dataset

    def _save_dataset_info(self, train_size: int, val_size: int):
        """
        Save dataset configuration information.

        Args:
            train_size: Number of training samples
            val_size: Number of validation samples
        """
        info_file = self.processed_dir / "tf_dataset_info.txt"

        augmentation_multiplier = self.aug_config.get('augmentation_multiplier', 1)

        with open(info_file, 'w') as f:
            f.write("TensorFlow Dataset Configuration\n")
            f.write("="*60 + "\n\n")
            f.write("EDA-Driven Preprocessing Strategy\n")
            f.write("-"*60 + "\n")
            f.write("Based on EDA findings:\n")
            f.write("  - Limited data: 500 samples/class → augment to 10,000/class\n")
            f.write("  - Balanced dataset → no class weighting needed\n")
            f.write("  - Small images (64×64) → preserve spatial information\n\n")

            f.write("Dataset Configuration\n")
            f.write("-"*60 + "\n")
            f.write(f"Batch size: {self.batch_size}\n")
            f.write(f"Image size: {self.img_size}\n")
            f.write(f"Number of classes: {self.num_classes}\n\n")

            f.write(f"Training samples (original): 100,000\n")
            f.write(f"Augmentation multiplier: {augmentation_multiplier}x\n")
            f.write(f"Training samples (augmented): {train_size:,}\n")
            f.write(f"  → Samples per class: {train_size // self.num_classes:,}\n")
            f.write(f"Validation samples: {val_size:,}\n")
            f.write(f"Training steps per epoch: {train_size // self.batch_size:,}\n")
            f.write(f"Validation steps: {val_size // self.batch_size}\n\n")

            f.write("Preprocessing (Train & Validation):\n")
            f.write("-"*60 + "\n")
            f.write("  - Ensure 64×64 size (already this size per EDA)\n")
            f.write("  - Convert grayscale to RGB (1.4% of images per EDA)\n")
            f.write("  - Normalize to [0, 1]\n")
            f.write("  - Standardize with ImageNet mean/std:\n")
            f.write("      Mean: [0.485, 0.456, 0.406]\n")
            f.write("      Std:  [0.229, 0.224, 0.225]\n\n")

            f.write("Augmentation (Training Only):\n")
            f.write("-"*60 + "\n")
            f.write(f"  - Dataset repetition: {augmentation_multiplier}x (same image, different augmentation)\n")
            f.write(f"  - Random horizontal flip (probability: 0.5)\n")
            f.write(f"  - Random vertical flip (probability: 0.5)\n")
            f.write(f"  - Random rotation: ±{self.aug_config['rotation_degrees']}°\n")
            f.write(f"  - Random brightness: ±{self.aug_config['brightness_delta']*100:.0f}%\n")
            f.write(f"  - Random contrast: {self.aug_config['contrast_range']}\n")
            f.write(f"  - Random saturation: {self.aug_config['saturation_range']}\n\n")

            f.write("Rationale:\n")
            f.write("-"*60 + "\n")
            f.write("  - Strong augmentation needed due to limited data\n")
            f.write("  - Each image seen 20x with different transformations\n")
            f.write("  - Augmentations chosen to match natural variations\n")
            f.write("  - No random crop needed (images already 64×64)\n")

        print(f"Dataset info saved to: {info_file}")

    def get_class_weights(self, hf_dataset) -> Dict[int, float]:
        """
        Calculate class weights for handling class imbalance.

        Args:
            hf_dataset: HuggingFace dataset split

        Returns:
            Dictionary mapping class indices to weights
        """
        labels = np.array(hf_dataset['label'])
        unique_labels, counts = np.unique(labels, return_counts=True)

        # Calculate weights inversely proportional to class frequencies
        total_samples = len(labels)
        weights = {
            int(label): total_samples / (len(unique_labels) * count)
            for label, count in zip(unique_labels, counts)
        }

        return weights


def main():
    """Main execution function."""
    # Initialize TF dataset creator
    tf_creator = TinyImageNetTFDataset(
        data_dir="./data",
        batch_size=32,
        img_size=(64, 64),
        cache=True,
    )

    # Create datasets
    train_dataset, val_dataset = tf_creator.create_datasets()

    print("\n" + "="*60)
    print("TensorFlow Datasets are ready for training!")
    print("="*60)

    # Test iteration
    print("\nTesting dataset iteration...")
    for images, labels in train_dataset.take(1):
        print(f"Batch shape: {images.shape}")
        print(f"Labels shape: {labels.shape}")
        print(f"Image dtype: {images.dtype}")
        print(f"Image range: [{tf.reduce_min(images):.3f}, {tf.reduce_max(images):.3f}]")

    print("\nDataset is ready for model training!")


if __name__ == "__main__":
    main()
