"""
Download and prepare Tiny ImageNet dataset from HuggingFace.

This script downloads the Tiny ImageNet dataset and prepares it for training.
Dataset: 100,000 images of 200 classes (500 images per class)
Image size: 64x64 RGB
"""

import os
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from datasets import load_dataset
from tqdm import tqdm


class TinyImageNetDownloader:
    """Download and prepare Tiny ImageNet dataset."""

    def __init__(self, data_dir: str = "./data"):
        """
        Initialize the dataset downloader.

        Args:
            data_dir: Directory to save the dataset
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"

        self.raw_dir.mkdir(exist_ok=True)
        self.processed_dir.mkdir(exist_ok=True)

    def download_dataset(self) -> Dict:
        """
        Download Tiny ImageNet dataset from HuggingFace.

        Returns:
            Dictionary containing train, validation, and test splits
        """
        print("Downloading Tiny ImageNet dataset from HuggingFace...")

        # Load the dataset
        dataset = load_dataset("zh-plus/tiny-imagenet")

        print(f"Dataset downloaded successfully!")
        print(f"Train samples: {len(dataset['train'])}")
        print(f"Validation samples: {len(dataset['valid'])}")

        return dataset

    def explore_dataset(self, dataset: Dict) -> Dict:
        """
        Explore and analyze the dataset structure.

        Args:
            dataset: HuggingFace dataset object

        Returns:
            Dictionary with dataset statistics
        """
        print("\n" + "="*60)
        print("Dataset Exploration")
        print("="*60)

        train_data = dataset['train']

        # Get basic statistics
        stats = {
            'num_classes': len(set(train_data['label'])),
            'train_size': len(train_data),
            'valid_size': len(dataset['valid']),
            'image_shape': None,
            'label_distribution': {}
        }

        # Get image shape from first sample
        first_image = train_data[0]['image']
        stats['image_shape'] = (first_image.height, first_image.width, 3)

        # Calculate label distribution
        labels = train_data['label']
        unique_labels, counts = np.unique(labels, return_counts=True)
        stats['label_distribution'] = dict(zip(unique_labels.tolist(), counts.tolist()))

        print(f"\nNumber of classes: {stats['num_classes']}")
        print(f"Train size: {stats['train_size']}")
        print(f"Validation size: {stats['valid_size']}")
        print(f"Image shape: {stats['image_shape']}")
        print(f"\nLabel distribution (first 5 classes):")
        for label, count in list(stats['label_distribution'].items())[:5]:
            print(f"  Class {label}: {count} samples")

        # Save statistics
        stats_file = self.processed_dir / "dataset_stats.txt"
        with open(stats_file, 'w') as f:
            f.write("Tiny ImageNet Dataset Statistics\n")
            f.write("="*60 + "\n")
            f.write(f"Number of classes: {stats['num_classes']}\n")
            f.write(f"Train size: {stats['train_size']}\n")
            f.write(f"Validation size: {stats['valid_size']}\n")
            f.write(f"Image shape: {stats['image_shape']}\n")
            f.write(f"\nLabel Distribution:\n")
            for label, count in stats['label_distribution'].items():
                f.write(f"  Class {label}: {count} samples\n")

        print(f"\nStatistics saved to: {stats_file}")

        return stats

    def save_dataset_info(self, dataset: Dict):
        """
        Save dataset metadata and class information.

        Args:
            dataset: HuggingFace dataset object
        """
        info_file = self.processed_dir / "dataset_info.txt"

        with open(info_file, 'w') as f:
            f.write("Tiny ImageNet Dataset Information\n")
            f.write("="*60 + "\n\n")
            f.write("Dataset: zh-plus/tiny-imagenet\n")
            f.write("Source: HuggingFace Datasets\n")
            f.write("URL: https://huggingface.co/datasets/zh-plus/tiny-imagenet\n\n")
            f.write("Dataset Structure:\n")
            f.write(f"  - train: {len(dataset['train'])} samples\n")
            f.write(f"  - valid: {len(dataset['valid'])} samples\n\n")
            f.write("Features:\n")
            f.write(f"  {dataset['train'].features}\n")

        print(f"Dataset info saved to: {info_file}")

    def prepare(self) -> Tuple[Dict, Dict]:
        """
        Main preparation pipeline.

        Returns:
            Tuple of (dataset, statistics)
        """
        print("Starting Tiny ImageNet dataset preparation...")

        # Download dataset
        dataset = self.download_dataset()

        # Explore and analyze
        stats = self.explore_dataset(dataset)

        # Save metadata
        self.save_dataset_info(dataset)

        print("\n" + "="*60)
        print("Dataset preparation completed!")
        print("="*60)
        print(f"Data directory: {self.data_dir}")
        print(f"Processed data: {self.processed_dir}")

        return dataset, stats


def main():
    """Main execution function."""
    # Initialize downloader
    downloader = TinyImageNetDownloader(data_dir="./data")

    # Prepare dataset
    dataset, stats = downloader.prepare()

    print("\nDataset is ready for TensorFlow conversion!")
    print("Next step: Run tfrecord_creator.py to convert to TensorFlow Dataset format")


if __name__ == "__main__":
    main()
