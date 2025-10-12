"""
Convert Tiny ImageNet dataset to TensorFlow Dataset format.

This script converts the HuggingFace dataset to TensorFlow Dataset format
with proper preprocessing and augmentation pipelines.
"""

import os
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import numpy as np
import tensorflow as tf
from datasets import load_dataset
from tqdm import tqdm


def _fill_rectangle(image: tf.Tensor,
                    center_width: tf.Tensor,
                    center_height: tf.Tensor,
                    half_width: tf.Tensor,
                    half_height: tf.Tensor,
                    replace: Optional[tf.Tensor] = None) -> tf.Tensor:
    """
    Fill blank area - exact copy from TensorFlow official reference.

    Args:
        image: Input image tensor
        center_width: Center x-coordinate of the rectangle
        center_height: Center y-coordinate of the rectangle
        half_width: Half width of the rectangle
        half_height: Half height of the rectangle
        replace: Replacement values (if None, uses random noise)

    Returns:
        Image with rectangle filled
    """
    image_height = tf.shape(image)[0]
    image_width = tf.shape(image)[1]

    lower_pad = tf.maximum(0, center_height - half_height)
    upper_pad = tf.maximum(0, image_height - center_height - half_height)
    left_pad = tf.maximum(0, center_width - half_width)
    right_pad = tf.maximum(0, image_width - center_width - half_width)

    # FIXED: Use tf.stack to create shape tensor instead of Python list with tensor values
    # This avoids "unknown TensorShape" error when TensorFlow tries to call as_list()
    cutout_height = image_height - (lower_pad + upper_pad)
    cutout_width = image_width - (left_pad + right_pad)
    cutout_shape = tf.stack([cutout_height, cutout_width])

    padding_dims = [[lower_pad, upper_pad], [left_pad, right_pad]]
    mask = tf.pad(
        tf.zeros(cutout_shape, dtype=image.dtype),
        padding_dims,
        constant_values=1)
    mask = tf.expand_dims(mask, -1)
    mask = tf.tile(mask, [1, 1, 3])

    if replace is None:
        fill = tf.random.normal(tf.shape(image), dtype=image.dtype)
    elif isinstance(replace, tf.Tensor):
        fill = replace
    else:
        fill = tf.ones_like(image, dtype=image.dtype) * replace

    image = tf.where(tf.equal(mask, 0), fill, image)
    return image


class TinyImageNetTFDataset:
    """Convert and prepare TensorFlow Dataset for Tiny ImageNet."""

    def __init__(
        self,
        data_dir: str = "./data",
        batch_size: int = 128,
        img_size: Tuple[int, int] = (224, 224),
        cache: bool = True,
        augmentation_config: Optional[Dict] = None,
        num_classes: Optional[int] = None,
        selected_classes: Optional[List[int]] = None,
        train_val_split_ratio: float = 0.8,
    ):
        """
        Initialize TensorFlow dataset creator.

        Args:
            data_dir: Directory containing the dataset
            batch_size: Batch size for training (paper uses 128)
            img_size: Target image size (paper uses 224×224 for ViT)
            cache: Whether to cache the dataset in memory
            augmentation_config: Dictionary of augmentation parameters
            num_classes: Number of classes to use (None = all 200, or specify subset like 30)
            selected_classes: Specific class indices to use (None = use first num_classes)
            train_val_split_ratio: Ratio for train/validation split from HF 'train' (default: 0.8)
                                   Test set always uses 100% of HF 'valid'
        """
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.img_size = img_size
        self.cache = cache
        self.train_val_split_ratio = train_val_split_ratio

        self.processed_dir = self.data_dir / "processed"
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        # Class selection (paper used 30 classes for faster experiments)
        self.num_classes = num_classes if num_classes is not None else 200
        self.selected_classes = selected_classes

        # If num_classes specified but no selected_classes, use first N classes
        if self.num_classes < 200 and self.selected_classes is None:
            self.selected_classes = list(range(self.num_classes))

        # Paper's augmentation configuration (Simple & Effective)
        # Key changes from old approach:
        # 1. Dataset multiplication support (augmentation_multiplier: 1=paper, 3=more data)
        # 2. Rotation reduced to ±10° (paper uses 10, not 20)
        # 3. No vertical flip (not in paper)
        # 4. Increased color jitter to match paper (0.2 instead of 0.1)
        # 5. Advanced augmentations: MixUp and CutMix (optional, disabled by default)
        self.aug_config = augmentation_config or {
            # Basic augmentations (existing)
            'horizontal_flip': True,
            'rotation_degrees': 10,  # Paper uses ±10°
            'brightness_delta': 0.2,  # Paper uses 0.2
            'contrast_range': (0.8, 1.2),  # Paper uses 0.2 range
            'saturation_range': (0.8, 1.2),  # Paper uses 0.2 range
            'augmentation_multiplier': 1,  # Paper default: 1 (on-the-fly), can use 3+ for more data

            # Advanced augmentations (MixUp and CutMix) - optional
            # Documentation recommends MixUp α=0.2-0.4, CutMix α=1.0
            'mixup_alpha': 0.0,  # 0 = disabled, recommended 0.2-0.4
            'cutmix_alpha': 0.0,  # 0 = disabled, recommended 1.0
            'mixup_prob': 0.5,    # Probability of choosing MixUp when enabled
            'cutmix_prob': 0.5,   # Probability of choosing CutMix when enabled
            'advanced_aug_prob': 0.8,  # Overall probability of applying advanced augmentation

            # Random Erasing (Cutout) augmentation - optional
            # Documentation recommends 0.25-0.5 probability for small images
            'random_erasing_prob': 0.0,  # 0 = disabled, recommended 0.25-0.5
            'random_erasing_area_ratio': (0.02, 0.2),  # Min/max area ratio for erased region
            'random_erasing_fill': 'random',  # Fill method: 'random', 'mean', 'noise'
            'min_aspect': 0.3,  # Minimum aspect ratio for erased rectangle
            'max_aspect': None,  # Maximum aspect ratio (None = 1/min_aspect)
            'min_count': 1,  # Minimum number of rectangles to erase
            'max_count': 1,  # Maximum number of rectangles to erase
            'trials': 10,  # Maximum trials for finding valid rectangle placement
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
        
        Smart resizing:
        - If target size matches native 64×64: NO resize (preserves quality, faster)
        - If target size differs: Resize to target (e.g., 224×224 for ViT)
        
        Paper's augmentation strategy (Simple & Effective):
        - RandomHorizontalFlip (p=0.5)
        - RandomRotation (±10°)
        - ColorJitter (brightness=0.2, contrast=0.2, saturation=0.2)
        - Normalize with ImageNet stats

        Args:
            image: Input image tensor (native 64×64×3 from Tiny-ImageNet)
            augment: Whether to apply data augmentation

        Returns:
            Preprocessed image tensor
        """
        # Smart resize: Only resize if target size differs from native 64×64
        # This preserves image quality and is faster when training at native resolution
        native_size = 64
        if self.img_size[0] != native_size or self.img_size[1] != native_size:
            # Resize needed (e.g., 224×224 for ViT)
            image = tf.image.resize(image, self.img_size)
        # else: Keep native 64×64 (no resize needed for ResNet-18 at native resolution)

        if augment:
            # Random horizontal flip (paper uses this)
            if self.aug_config['horizontal_flip']:
                image = tf.image.random_flip_left_right(image)

            # Random rotation ±10° (paper uses this, not ±20°)
            if self.aug_config['rotation_degrees'] > 0:
                max_rotation = self.aug_config['rotation_degrees'] * (3.14159 / 180.0)
                random_angle = tf.random.uniform([], -max_rotation, max_rotation)
                image = self._rotate_image(image, random_angle)

            # Color jitter - brightness (paper uses 0.2)
            if self.aug_config['brightness_delta'] > 0:
                image = tf.image.random_brightness(image, max_delta=self.aug_config['brightness_delta'])

            # Color jitter - contrast (paper uses 0.2 range)
            contrast_range = self.aug_config['contrast_range']
            image = tf.image.random_contrast(image, lower=contrast_range[0], upper=contrast_range[1])

            # Color jitter - saturation (paper uses 0.2 range)
            saturation_range = self.aug_config['saturation_range']
            image = tf.image.random_saturation(image, lower=saturation_range[0], upper=saturation_range[1])

            # Clip values to [0, 255]
            image = tf.clip_by_value(image, 0, 255)

        # Normalize to [0, 1]
        image = tf.cast(image, tf.float32) / 255.0

        # Apply Random Erasing (Cutout) if enabled
        if augment and self.aug_config.get('random_erasing_prob', 0.0) > 0:
            image = self._random_erasing_augmentation(image)

        # Standardize using ImageNet statistics (paper uses this)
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

    def _sample_from_beta(self, alpha: float, beta: float, shape) -> tf.Tensor:
        """
        Sample from Beta distribution using Gamma distributions.

        This is the efficient way to sample from Beta(α, β) distribution.
        If X ~ Gamma(α, 1) and Y ~ Gamma(β, 1), then X/(X+Y) ~ Beta(α, β)

        Args:
            alpha: Alpha parameter of Beta distribution
            beta: Beta parameter of Beta distribution
            shape: Shape of the output tensor

        Returns:
            Tensor with samples from Beta(alpha, beta) distribution
        """
        sample_alpha = tf.random.gamma(shape, alpha, beta=1.0)
        sample_beta = tf.random.gamma(shape, beta, beta=1.0)
        return sample_alpha / (sample_alpha + sample_beta)

    
    def _mixup_augmentation(self, images: tf.Tensor, labels: tf.Tensor, alpha: float) -> Tuple[tf.Tensor, tf.Tensor]:
        """
        Apply MixUp augmentation to a batch of images and labels.

        MixUp creates new training samples by linearly interpolating between two random
        images and their labels: λ * image_i + (1-λ) * image_j.

        Args:
            images: Batch of images (batch_size, height, width, channels)
            labels: Batch of labels (batch_size,)
            alpha: MixUp hyperparameter (recommended 0.2-0.4)

        Returns:
            Tuple of (mixed_images, mixed_labels)
        """
        if alpha <= 0:
            return images, labels

        # Sample λ from Beta(α, α) distribution efficiently
        lam = self._sample_from_beta(alpha, alpha, tf.shape(labels))

        # Reshape lambda for broadcasting based on STATIC tensor rank (not dynamic tf.rank)
        # Use Python if on .shape.rank (static) instead of tf.cond on tf.rank() (dynamic)
        # This matches the official TensorFlow implementation
        if images.shape.rank == 4:
            lam_images = tf.reshape(lam, [-1, 1, 1, 1])
        elif images.shape.rank == 5:
            lam_images = tf.reshape(lam, [-1, 1, 1, 1, 1])
        else:
            raise ValueError(f'Bad image rank: {images.shape.rank}')

        # Apply MixUp to images
        lam_cast = tf.cast(lam_images, dtype=images.dtype)
        mixed_images = lam_cast * images + (1. - lam_cast) * tf.reverse(images, [0])

        # Apply MixUp to labels
        # Convert labels to one-hot encoding
        num_classes = tf.cast(self.num_classes, tf.int32)
        labels_one_hot = tf.one_hot(labels, depth=num_classes)
        shuffled_labels_one_hot = tf.one_hot(tf.reverse(labels, [0]), depth=num_classes)

        # Mix labels - use original lam (not reshaped version for images)
        # Official TF implementation returns tf.squeeze(lam) and reshapes here
        # Direct reshape works because lam has concrete shape [batch_size]
        lam_labels = tf.reshape(lam, [-1, 1])
        mixed_labels = lam_labels * labels_one_hot + (1. - lam_labels) * shuffled_labels_one_hot

        return mixed_images, mixed_labels

    def _cutmix_augmentation(self, images: tf.Tensor, labels: tf.Tensor, alpha: float) -> Tuple[tf.Tensor, tf.Tensor]:
        """
        Apply CutMix augmentation to a batch of images and labels.

        CutMix cuts a random rectangular patch from one image and pastes it onto another.
        The labels are mixed proportionally to the patch area.

        Args:
            images: Batch of images (batch_size, height, width, channels)
            labels: Batch of labels (batch_size,)
            alpha: CutMix hyperparameter (recommended 1.0)

        Returns:
            Tuple of (mixed_images, mixed_labels)
        """
        if alpha <= 0:
            return images, labels

        # Sample λ from Beta(α, α) distribution efficiently
        lam = self._sample_from_beta(alpha, alpha, tf.shape(labels))

        batch_size = tf.shape(images)[0]

        # Handle different tensor ranks
        image_rank = tf.rank(images)
        image_height = tf.cond(
            tf.equal(image_rank, 4),
            lambda: tf.shape(images)[1],
            lambda: tf.shape(images)[2]
        )
        image_width = tf.cond(
            tf.equal(image_rank, 4),
            lambda: tf.shape(images)[2],
            lambda: tf.shape(images)[3]
        )

        # Calculate ratio for bounding box
        ratio = tf.math.sqrt(1 - lam)

        # Calculate cut dimensions - FIXED BUG: using correct reference (our fix!)
        cut_height = tf.cast(ratio * tf.cast(image_height, dtype=tf.float32), dtype=tf.int32)
        cut_width = tf.cast(ratio * tf.cast(image_width, dtype=tf.float32), dtype=tf.int32)

        # Generate random center positions
        random_center_height = tf.random.uniform(
            shape=[batch_size], minval=0, maxval=image_height, dtype=tf.int32)
        random_center_width = tf.random.uniform(
            shape=[batch_size], minval=0, maxval=image_width, dtype=tf.int32)

        # Apply CutMix using exact reference approach with external _fill_rectangle
        # FIXED: Use None for dynamic dimensions to avoid "unknown TensorShape" error
        # tf.map_fn processes one element at a time, so we specify shape without batch dimension
        mixed_images = tf.map_fn(
            lambda x: _fill_rectangle(*x),
            (images, random_center_width, random_center_height, cut_width // 2,
             cut_height // 2, tf.reverse(images, [0])),
            dtype=(
                images.dtype, tf.int32, tf.int32, tf.int32, tf.int32, images.dtype),
            fn_output_signature=tf.TensorSpec(shape=[None, None, None], dtype=images.dtype)
        )

        # Calculate lambda based on actual patch area
        bbox_area = cut_height * cut_width
        lam = 1. - tf.cast(bbox_area, dtype=tf.float32) / tf.cast(image_height * image_width, dtype=tf.float32)

        # Convert labels to one-hot encoding
        num_classes = tf.cast(self.num_classes, tf.int32)
        labels_one_hot = tf.one_hot(labels, depth=num_classes)
        shuffled_labels_one_hot = tf.one_hot(tf.reverse(labels, [0]), depth=num_classes)

        # Mix labels based on actual lambda
        lam_labels = tf.reshape(lam, [-1, 1])
        mixed_labels = lam_labels * labels_one_hot + (1. - lam_labels) * shuffled_labels_one_hot

        return mixed_images, mixed_labels

    def _apply_advanced_augmentation(self, images: tf.Tensor, labels: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        """
        Apply optional advanced augmentations (MixUp/CutMix) to a batch of images and labels.

        This method applies either MixUp or CutMix based on the configuration probabilities.
        If both are enabled, one is chosen randomly for each batch.

        Args:
            images: Batch of images (batch_size, height, width, channels)
            labels: Batch of labels (batch_size,) - integer labels

        Returns:
            Tuple of (augmented_images, augmented_labels)
            augmented_labels may be one-hot encoded if MixUp/CutMix is applied
        """
        mixup_alpha = self.aug_config.get('mixup_alpha', 0.0)
        cutmix_alpha = self.aug_config.get('cutmix_alpha', 0.0)
        advanced_aug_prob = self.aug_config.get('advanced_aug_prob', 0.0)
        mixup_prob = self.aug_config.get('mixup_prob', 0.5)
        cutmix_prob = self.aug_config.get('cutmix_prob', 0.5)

        # Check if any advanced augmentation is enabled
        if mixup_alpha <= 0 and cutmix_alpha <= 0:
            return images, labels

        # Determine if we should apply advanced augmentation for this batch
        apply_aug = tf.random.uniform([]) < advanced_aug_prob

        # Use tf.cond for consistent return types in graph mode
        # Convert original labels to one-hot for consistent return types
        num_classes = tf.cast(self.num_classes, tf.int32)
        labels_one_hot = tf.one_hot(labels, depth=num_classes)

        return tf.cond(
            apply_aug,
            lambda: self._apply_mixup_or_cutmix(images, labels, mixup_alpha, cutmix_alpha, mixup_prob, cutmix_prob),
            lambda: (images, labels_one_hot)
        )

    def _apply_mixup_or_cutmix(self, images: tf.Tensor, labels: tf.Tensor,
                              mixup_alpha: float, cutmix_alpha: float,
                              mixup_prob: float, cutmix_prob: float) -> Tuple[tf.Tensor, tf.Tensor]:
        """
        Apply either MixUp or CutMix based on configuration.

        Args:
            images: Batch of images
            labels: Batch of labels
            mixup_alpha: MixUp alpha parameter
            cutmix_alpha: CutMix alpha parameter
            mixup_prob: Probability of choosing MixUp
            cutmix_prob: Probability of choosing CutMix

        Returns:
            Tuple of (augmented_images, augmented_labels)
        """
        # Choose between MixUp and CutMix if both are enabled
        if mixup_alpha > 0 and cutmix_alpha > 0:
            # Both enabled: choose randomly
            use_mixup = tf.random.uniform([]) < (mixup_prob / (mixup_prob + cutmix_prob))
            return tf.cond(
                use_mixup,
                lambda: self._mixup_augmentation(images, labels, mixup_alpha),
                lambda: self._cutmix_augmentation(images, labels, cutmix_alpha)
            )
        elif mixup_alpha > 0:
            # Only MixUp enabled
            return self._mixup_augmentation(images, labels, mixup_alpha)
        else:
            # Only CutMix enabled
            return self._cutmix_augmentation(images, labels, cutmix_alpha)

    def _random_erasing_augmentation(self, image: tf.Tensor) -> tf.Tensor:
        """
        Apply Random Erasing (Cutout) augmentation to a single image.

        Random Erasing randomly selects a rectangular region in an image and erases its pixels
        with random values. This forces the model to learn from incomplete information and
        improves robustness to occlusion.

        Args:
            image: Input image tensor (height, width, channels)

        Returns:
            Image with random region erased
        """
        # Get configuration
        prob = self.aug_config.get('random_erasing_prob', 0.25)

        # Apply random erasing with specified probability using tf.cond
        uniform_random = tf.random.uniform(shape=[], minval=0., maxval=1.0)
        mirror_cond = tf.less(uniform_random, prob)
        return tf.cond(mirror_cond, lambda: self._erase_area_simple(image), lambda: image)

    @tf.function
    def _erase_area_simple(self, image: tf.Tensor) -> tf.Tensor:
        """
        Simple erase area implementation based on TensorFlow reference.

        Args:
            image: Input image tensor

        Returns:
            Image with erased area
        """
        # Get configuration
        area_ratio_range = self.aug_config.get('random_erasing_area_ratio', (0.02, 0.2))
        min_aspect = self.aug_config.get('min_aspect', 0.3)
        max_aspect = self.aug_config.get('max_aspect', None) or 1.0 / min_aspect
        fill_method = self.aug_config.get('random_erasing_fill', 'random')
        trials = self.aug_config.get('trials', 10)
        min_count = self.aug_config.get('min_count', 1)
        max_count = self.aug_config.get('max_count', 1)

        # Determine number of rectangles to erase
        if min_count == max_count:
            count = min_count
        else:
            count = tf.random.uniform(
                shape=[],
                minval=int(min_count),
                maxval=int(max_count - min_count + 1),
                dtype=tf.int32
            )

        image_height = tf.shape(image)[0]
        image_width = tf.shape(image)[1]
        area = tf.cast(image_width * image_height, tf.float32)

        # Precompute log aspect range for efficiency
        min_log_aspect = tf.math.log(min_aspect)
        max_log_aspect = tf.math.log(max_aspect)

        # Helper function to fill rectangle based on fill method
        def get_fill_value():
            if fill_method == 'random':
                return tf.random.normal(tf.shape(image), dtype=image.dtype)
            elif fill_method == 'mean':
                # ImageNet mean in normalized space
                return tf.constant([0.485, 0.456, 0.406], dtype=image.dtype)
            elif fill_method == 'noise':
                return tf.random.normal(
                    tf.shape(image), mean=0.5, stddev=0.2, dtype=image.dtype
                )
            else:
                return None

        # Try to erase rectangles (simplified loop)
        for _ in range(max_count):  # Use max_count as upper bound
            # Generate target area
            erase_area = tf.random.uniform(
                shape=[],
                minval=area * area_ratio_range[0],
                maxval=area * area_ratio_range[1]
            )

            # Log-uniform aspect ratio sampling
            log_aspect = tf.random.uniform(
                shape=[],
                minval=min_log_aspect,
                maxval=max_log_aspect
            )
            aspect_ratio = tf.math.exp(log_aspect)

            # Calculate rectangle dimensions
            half_height = tf.cast(
                tf.math.round(tf.math.sqrt(erase_area * aspect_ratio) / 2),
                dtype=tf.int32
            )
            half_width = tf.cast(
                tf.math.round(tf.math.sqrt(erase_area / aspect_ratio) / 2),
                dtype=tf.int32
            )

            # Check if rectangle fits within image bounds
            can_fit = tf.logical_and(
                2 * half_height < image_height,
                2 * half_width < image_width
            )

            def apply_erase():
                """Apply the rectangle erasing."""
                center_height = tf.random.uniform(
                    shape=[],
                    minval=0,
                    maxval=image_height - 2 * half_height,
                    dtype=tf.int32
                )
                center_width = tf.random.uniform(
                    shape=[],
                    minval=0,
                    maxval=image_width - 2 * half_width,
                    dtype=tf.int32
                )

                fill_value = get_fill_value()
                return _fill_rectangle(
                    image, center_width, center_height, half_width, half_height, fill_value
                )

            # Apply erase if it fits
            image = tf.cond(can_fit, apply_erase, lambda: image)

        return image

    @tf.function
    def _erase_area(self, image: tf.Tensor, area_ratio_range: tuple,
                   min_aspect: float, max_aspect: float, fill_method: str,
                   trials: int, min_count: int, max_count: int) -> tf.Tensor:
        """
        Erase an area from the image with trial mechanism for valid placement.

        Args:
            image: Input image tensor
            area_ratio_range: Tuple of (min_area, max_area) ratios
            min_aspect: Minimum aspect ratio
            max_aspect: Maximum aspect ratio
            fill_method: Fill method for erased area
            trials: Maximum number of trials for valid placement
            min_count: Minimum number of rectangles to erase
            max_count: Maximum number of rectangles to erase

        Returns:
            Image with erased area(s)
        """
        image_height = tf.shape(image)[0]
        image_width = tf.shape(image)[1]
        area = tf.cast(image_width * image_height, tf.float32)

        # Determine number of rectangles to erase
        if min_count == max_count:
            count = min_count
        else:
            count = tf.random.uniform(
                shape=[],
                minval=int(min_count),
                maxval=int(max_count - min_count + 1),
                dtype=tf.int32
            )

        # Log-uniform aspect ratio sampling (more efficient than uniform)
        min_log_aspect = tf.math.log(min_aspect)
        max_log_aspect = tf.math.log(max_aspect)

        # Helper function to erase a single rectangle
        def erase_single_rectangle(img, trial_idx):
            """Attempt to erase a single rectangle with retry mechanism."""
            # Work around since break is not supported in tf.function
            is_trial_successful = tf.constant(False)

            def try_erase_attempt(args):
                """Single attempt to erase a rectangle."""
                current_img, success = args

                # Generate target area
                erase_area = tf.random.uniform(
                    shape=[],
                    minval=area * area_ratio_range[0],
                    maxval=area * area_ratio_range[1]
                )

                # Log-uniform aspect ratio sampling
                log_aspect = tf.random.uniform(
                    shape=[],
                    minval=min_log_aspect,
                    maxval=max_log_aspect
                )
                aspect_ratio = tf.math.exp(log_aspect)

                # Calculate rectangle dimensions
                half_height = tf.cast(
                    tf.math.round(tf.math.sqrt(erase_area * aspect_ratio) / 2),
                    dtype=tf.int32
                )
                half_width = tf.cast(
                    tf.math.round(tf.math.sqrt(erase_area / aspect_ratio) / 2),
                    dtype=tf.int32
                )

                # Check if rectangle fits within image bounds
                can_fit = tf.logical_and(
                    2 * half_height < image_height,
                    2 * half_width < image_width
                )

                def apply_erase():
                    """Apply the rectangle erasing."""
                    center_height = tf.random.uniform(
                        shape=[],
                        minval=0,
                        maxval=image_height - 2 * half_height,
                        dtype=tf.int32
                    )
                    center_width = tf.random.uniform(
                        shape=[],
                        minval=0,
                        maxval=image_width - 2 * half_width,
                        dtype=tf.int32
                    )

                    # Generate fill values based on method
                    if fill_method == 'random':
                        replace = tf.random.normal(tf.shape(img), dtype=img.dtype)
                    elif fill_method == 'mean':
                        replace = tf.constant([0.485, 0.456, 0.406], dtype=img.dtype)
                        replace = tf.broadcast_to(replace, tf.shape(img))
                    elif fill_method == 'noise':
                        replace = tf.random.normal(
                            tf.shape(img), mean=0.5, stddev=0.2, dtype=img.dtype
                        )
                        replace = tf.clip_by_value(replace, 0.0, 1.0)
                    else:
                        replace = None

                    return _fill_rectangle(
                        img, center_width, center_height, half_width, half_height, replace
                    )

                def no_change():
                    """Return original image if can't fit."""
                    return current_img

                return tf.cond(can_fit, apply_erase, no_change)

            # Perform trials with retry mechanism
            def loop_condition(img, i, success):
                return tf.logical_and(tf.less(i, trials), tf.logical_not(success))

            def loop_body(current_img, i, success):
                new_img = try_erase_attempt((current_img, success))
                # For simplicity, we'll consider it successful (could be improved with success detection)
                return new_img, i + 1, tf.constant(True)

            _, _, final_success = tf.while_loop(
                loop_condition,
                loop_body,
                (img, tf.constant(0), tf.constant(False)),
                parallel_iterations=1
            )

            return img

        # Simplified approach: apply single rectangle erasure if count > 0
        if count > 0:
            return erase_single_rectangle(image, trials)
        else:
            return image

    def hf_to_tf_generator(self, hf_dataset, augment: bool = False):
        """
        Generator to convert HuggingFace dataset to TensorFlow format.
        
        If selected_classes is specified, only yields samples from those classes.

        Args:
            hf_dataset: HuggingFace dataset split
            augment: Whether to apply augmentation

        Yields:
            Tuple of (image, label)
        """
        for sample in hf_dataset:
            image = sample['image']
            label = sample['label']
            
            # Filter by selected classes if specified
            if self.selected_classes is not None:
                if label not in self.selected_classes:
                    continue
                # Remap label to 0-indexed for selected classes
                label = self.selected_classes.index(label)
            
            # Convert PIL image to numpy array
            image_array = np.array(image)
            
            # Ensure RGB (some images might be grayscale)
            if len(image_array.shape) == 2:
                image_array = np.stack([image_array] * 3, axis=-1)
            
            yield image_array, label
    
    def filter_dataset_by_classes(self, hf_dataset, selected_classes: List[int]):
        """
        Filter HuggingFace dataset to only include selected classes.
        
        Paper's approach: Use 30 classes instead of 200 for faster experiments.
        
        Args:
            hf_dataset: HuggingFace dataset split
            selected_classes: List of class indices to keep
            
        Returns:
            Filtered dataset info (for counting)
        """
        filtered_samples = []
        class_counts = {cls: 0 for cls in selected_classes}
        
        for sample in hf_dataset:
            if sample['label'] in selected_classes:
                filtered_samples.append(sample)
                class_counts[sample['label']] += 1
        
        return {
            'total_samples': len(filtered_samples),
            'class_counts': class_counts,
            'num_classes': len(selected_classes),
        }

    def split_train_val(self, hf_train_dataset, split_ratio: float = 0.8):
        """
        Split HuggingFace train dataset into train and validation sets.

        Uses stratified splitting to preserve class distribution across train/val splits.
        This is critical when using class subsets to ensure all classes are represented
        in both training and validation sets.

        Args:
            hf_train_dataset: HuggingFace 'train' split (already filtered if needed)
            split_ratio: Ratio of data to use for training (default: 0.8)

        Returns:
            Tuple of (train_samples, val_samples) as lists
        """
        all_samples = list(hf_train_dataset)

        # Group samples by class for stratified splitting
        samples_by_class = {}
        for sample in all_samples:
            label = sample['label']
            if label not in samples_by_class:
                samples_by_class[label] = []
            samples_by_class[label].append(sample)

        train_samples = []
        val_samples = []

        # Split each class separately to maintain class distribution
        for label, class_samples in samples_by_class.items():
            # Sort by a deterministic hash for reproducible splitting
            # This ensures consistent splits across runs without random seeds
            class_samples_sorted = sorted(class_samples, key=lambda x: hash(str(x)))

            # Calculate split for this class
            class_size = len(class_samples_sorted)
            split_idx = int(class_size * split_ratio)

            # Add to train/val
            train_samples.extend(class_samples_sorted[:split_idx])
            val_samples.extend(class_samples_sorted[split_idx:])

            # print(f"    Class {label}: {len(class_samples_sorted)} samples → "
            #       f"{split_idx} train, {class_size - split_idx} val")

        print(f"  Stratified split completed: {len(train_samples)} train, {len(val_samples)} val samples")

        return train_samples, val_samples

    def create_tf_dataset(
        self,
        hf_dataset,
        augment: bool = False,
        shuffle: bool = True,
        repeat: bool = False,
    ) -> tf.data.Dataset:
        """
        Create TensorFlow Dataset from HuggingFace dataset.

        Data augmentation strategy:
        - Paper's default: augmentation_multiplier = 1 (on-the-fly random augmentation)
        - Optional: augmentation_multiplier > 1 (e.g., 3 for 3× data)
          → Each image repeated N times, then EACH copy gets different random augmentation
          → Pipeline: Cache originals → Repeat N× → Shuffle all → Random augment → Batch
        - All augmentation uses random TF ops, ensuring variety across copies and epochs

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

        # Cache the dataset BEFORE augmentation for efficiency
        # This caches the original images, augmentation happens after
        if self.cache:
            dataset = dataset.cache()

        # Dataset multiplication for data augmentation
        # Each original image is repeated N times, then each copy gets DIFFERENT random augmentation
        # Pipeline: Cache originals → Repeat N× → Shuffle → Random augment → Batch
        if augment and self.aug_config.get('augmentation_multiplier', 1) > 1:
            multiplier = self.aug_config['augmentation_multiplier']
            dataset = dataset.repeat(multiplier)
            print(f"   💡 Dataset multiplied {multiplier}× (each image → {multiplier} different augmented versions)")

        # Shuffle
        # Buffer size increased for multiplied datasets (3× data needs larger buffer)
        if shuffle:
            augmentation_multiplier = self.aug_config.get('augmentation_multiplier', 1) if augment else 1
            buffer_size = min(50000, 10000 * augmentation_multiplier)  # Scale buffer with multiplier
            dataset = dataset.shuffle(buffer_size=buffer_size, reshuffle_each_iteration=True)

        # Preprocess images (with basic augmentation if enabled)
        # Random augmentation ops ensure different variations each epoch
        dataset = dataset.map(
            lambda img, label: (self.preprocess_image(img, augment), label),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

        # Batch
        dataset = dataset.batch(self.batch_size)

        # Apply advanced augmentations (MixUp/CutMix) if enabled and this is training data
        # These operate on batches for better performance
        if augment:
            # Check if any advanced augmentation is enabled
            mixup_alpha = self.aug_config.get('mixup_alpha', 0.0)
            cutmix_alpha = self.aug_config.get('cutmix_alpha', 0.0)

            if mixup_alpha > 0 or cutmix_alpha > 0:
                # Print advanced augmentation info once
                print(f"   🎯 Advanced augmentations enabled: MixUp(α={mixup_alpha}), CutMix(α={cutmix_alpha})")

                # Apply advanced augmentations at batch level
                dataset = dataset.map(
                    lambda imgs, lbls: self._apply_advanced_augmentation(imgs, lbls),
                    num_parallel_calls=tf.data.AUTOTUNE,
                )

        # Repeat indefinitely if requested (for training loops)
        if repeat:
            dataset = dataset.repeat()

        # Prefetch for performance
        dataset = dataset.prefetch(tf.data.AUTOTUNE)

        return dataset

    def create_datasets(self) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
        """
        Create train, validation, and test TensorFlow datasets.

        Split strategy:
        - Training set (80% of HF 'train'): Used for training with augmentation
        - Validation set (20% of HF 'train'): Used for monitoring during training (no augmentation)
        - Test set (100% of HF 'valid'): Used for final evaluation only (no augmentation)

        This ensures proper ML evaluation with no data leakage between val and test sets.

        If num_classes or selected_classes is specified, filters to subset.

        Returns:
            Tuple of (train_dataset, val_dataset, test_dataset)
        """
        print("Creating TensorFlow Datasets...")
        print(f"\n Dataset Split Strategy:")
        print(f"   - Training: {self.train_val_split_ratio*100:.0f}% of HF 'train' (with augmentation)")
        print(f"   - Validation: {(1-self.train_val_split_ratio)*100:.0f}% of HF 'train' (no augmentation)")
        print(f"   - Test: 100% of HF 'valid' (no augmentation, for final evaluation only)")

        # Print dataset configuration
        if self.selected_classes is not None:
            print(f"\n Using {len(self.selected_classes)} classes (paper approach for faster experiments)")
            print(f"   Selected classes: {self.selected_classes[:10]}{'...' if len(self.selected_classes) > 10 else ''}")
        else:
            print(f"\n Using all {self.num_classes} classes (full dataset)")

        # Load HuggingFace dataset
        hf_dataset = self.load_hf_dataset()

        # Filter by classes FIRST (if needed), THEN split
        # This ensures proper class distribution in train/val/test splits
        if self.selected_classes is not None:
            print(f"\nFiltering for {len(self.selected_classes)} classes...")
            hf_train_filtered = [s for s in hf_dataset['train'] if s['label'] in self.selected_classes]
            hf_test_filtered = [s for s in hf_dataset['valid'] if s['label'] in self.selected_classes]

            print(f"   → HF 'train' after filtering: {len(hf_train_filtered):,} samples")
            print(f"   → HF 'valid' after filtering: {len(hf_test_filtered):,} samples")

            # Now split the FILTERED train data into train/val
            # print(f"\nSplitting filtered HF 'train' into train/val ({self.train_val_split_ratio*100:.0f}/{(1-self.train_val_split_ratio)*100:.0f})...")
            train_samples, val_samples = self.split_train_val(
                hf_train_filtered,
                split_ratio=self.train_val_split_ratio
            )
            test_samples = hf_test_filtered
        else:
            # No filtering - use full dataset
            print(f"\nSplitting HF 'train' dataset ({len(hf_dataset['train']):,} samples)...")
            train_samples, val_samples = self.split_train_val(
                hf_dataset['train'],
                split_ratio=self.train_val_split_ratio
            )
            test_samples = list(hf_dataset['valid'])

        print(f"   → Training: {len(train_samples):,} samples")
        print(f"   → Validation: {len(val_samples):,} samples")
        print(f"   → Test: {len(test_samples):,} samples (from HF 'valid')")

        # Create training dataset (with augmentation)
        print("\nCreating training dataset...")
        train_dataset = self.create_tf_dataset(
            train_samples,
            augment=True,
            shuffle=True,
            repeat=True,  # Fixed: Repeat indefinitely for on-the-fly augmentation variety
        )

        # Create validation dataset (without augmentation)
        print("Creating validation dataset...")
        val_dataset = self.create_tf_dataset(
            val_samples,
            augment=False,
            shuffle=False,
            repeat=False,
        )

        # Create test dataset (without augmentation)
        print("Creating test dataset...")
        test_dataset = self.create_tf_dataset(
            test_samples,
            augment=False,
            shuffle=False,
            repeat=False,
        )

        # Calculate dataset sizes (after filtering and splitting)
        train_size_original = len(train_samples)
        val_size = len(val_samples)
        test_size = len(test_samples)

        # Calculate augmented training size
        augmentation_multiplier = self.aug_config.get('augmentation_multiplier', 1)
        train_size_augmented = train_size_original * augmentation_multiplier

        print(f"\nDataset creation completed!")
        print(f"Training samples (original): {train_size_original:,}")
        print(f"Augmentation multiplier: {augmentation_multiplier}x")
        print(f"Training samples (augmented): {train_size_augmented:,}")
        print(f"  → Samples per class: {train_size_augmented // self.num_classes}")
        print(f"Validation samples: {val_size:,}")
        print(f"Test samples: {test_size:,}")
        print(f"Batch size: {self.batch_size}")
        print(f"Training steps per epoch: {train_size_augmented // self.batch_size:,}")
        print(f"Validation steps: {val_size // self.batch_size}")
        print(f"Test steps: {test_size // self.batch_size}")

        # Save dataset info
        self._save_dataset_info(train_size_augmented, val_size, test_size)

        return train_dataset, val_dataset, test_dataset

    def _save_dataset_info(self, train_size: int, val_size: int, test_size: int):
        """
        Save dataset configuration information.

        Args:
            train_size: Number of training samples (after augmentation)
            val_size: Number of validation samples
            test_size: Number of test samples
        """
        info_file = self.processed_dir / "tf_dataset_info.txt"

        augmentation_multiplier = self.aug_config.get('augmentation_multiplier', 1)

        with open(info_file, 'w') as f:
            f.write("TensorFlow Dataset Configuration\n")
            f.write("="*60 + "\n\n")
            f.write("Train/Val/Test Split Strategy\n")
            f.write("-"*60 + "\n")
            f.write(f"  - Training: {self.train_val_split_ratio*100:.0f}% of HF 'train' (80,000 samples)\n")
            f.write(f"  - Validation: {(1-self.train_val_split_ratio)*100:.0f}% of HF 'train' (20,000 samples)\n")
            f.write(f"  - Test: 100% of HF 'valid' (10,000 samples)\n")
            f.write("  → Test set never seen during training (proper ML evaluation)\n\n")

            f.write("EDA-Driven Preprocessing Strategy\n")
            f.write("-"*60 + "\n")
            f.write("Based on EDA findings:\n")
            f.write("  - Limited data: ~400 samples/class (training) → strong augmentation\n")
            f.write("  - Balanced dataset → no class weighting needed\n")
            f.write("  - Small images (64×64) → preserve spatial information\n\n")

            f.write("Dataset Configuration\n")
            f.write("-"*60 + "\n")
            f.write(f"Batch size: {self.batch_size}\n")
            f.write(f"Image size: {self.img_size}\n")
            f.write(f"Number of classes: {self.num_classes}\n")
            f.write(f"Train/Val split ratio: {self.train_val_split_ratio:.1%}\n\n")

            f.write(f"Training samples (before augmentation): {train_size // augmentation_multiplier:,}\n")
            f.write(f"Augmentation multiplier: {augmentation_multiplier}x\n")
            f.write(f"Training samples (after augmentation): {train_size:,}\n")
            f.write(f"  → Samples per class: {train_size // self.num_classes:,}\n")
            f.write(f"Validation samples: {val_size:,}\n")
            f.write(f"Test samples: {test_size:,}\n")
            f.write(f"Training steps per epoch: {train_size // self.batch_size:,}\n")
            f.write(f"Validation steps: {val_size // self.batch_size}\n")
            f.write(f"Test steps: {test_size // self.batch_size}\n\n")

            f.write("Preprocessing (All datasets):\n")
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
            f.write(f"  - Random rotation: ±{self.aug_config['rotation_degrees']}°\n")
            f.write(f"  - Random brightness: ±{self.aug_config['brightness_delta']*100:.0f}%\n")
            f.write(f"  - Random contrast: {self.aug_config['contrast_range']}\n")
            f.write(f"  - Random saturation: {self.aug_config['saturation_range']}\n")

            # Advanced augmentations (MixUp and CutMix)
            mixup_alpha = self.aug_config.get('mixup_alpha', 0.0)
            cutmix_alpha = self.aug_config.get('cutmix_alpha', 0.0)
            advanced_aug_prob = self.aug_config.get('advanced_aug_prob', 0.0)

            if mixup_alpha > 0 or cutmix_alpha > 0:
                f.write("\nAdvanced Augmentations (Batch-level):\n")
                f.write("-"*60 + "\n")
                if mixup_alpha > 0:
                    f.write(f"  - MixUp: α={mixup_alpha} (linear blending of images and labels)\n")
                if cutmix_alpha > 0:
                    f.write(f"  - CutMix: α={cutmix_alpha} (patch replacement with label mixing)\n")
                f.write(f"  - Application probability: {advanced_aug_prob:.1%}\n")
                f.write("  - Mutual exclusion: MixUp and CutMix applied alternately\n")
            else:
                f.write("\nAdvanced Augmentations: DISABLED (mixup_alpha=0, cutmix_alpha=0)\n")

            # Random Erasing augmentation
            random_erasing_prob = self.aug_config.get('random_erasing_prob', 0.0)
            if random_erasing_prob > 0:
                f.write("\nRandom Erasing (Cutout):\n")
                f.write("-"*60 + "\n")
                f.write(f"  - Probability: {random_erasing_prob:.1%}\n")
                f.write(f"  - Area ratio: {self.aug_config.get('random_erasing_area_ratio', (0.02, 0.2))}\n")
                f.write(f"  - Fill method: {self.aug_config.get('random_erasing_fill', 'random')}\n")
                f.write("  - Applied after basic augmentations, before normalization\n")
            else:
                f.write("\nRandom Erasing: DISABLED (random_erasing_prob=0)\n")
            f.write("\n")

            f.write("Rationale:\n")
            f.write("-"*60 + "\n")
            f.write("  - Proper train/val/test split prevents data leakage\n")
            f.write("  - Strong augmentation needed due to limited training data\n")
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

    # Create datasets (now returns 3 datasets: train, val, test)
    train_dataset, val_dataset, test_dataset = tf_creator.create_datasets()

    print("\n" + "="*60)
    print("TensorFlow Datasets are ready!")
    print("="*60)

    # Test iteration
    print("\nTesting dataset iteration...")
    for images, labels in train_dataset.take(1):
        print(f"Train batch shape: {images.shape}")
        print(f"Train labels shape: {labels.shape}")
        print(f"Image dtype: {images.dtype}")
        print(f"Image range: [{tf.reduce_min(images):.3f}, {tf.reduce_max(images):.3f}]")

    for images, labels in test_dataset.take(1):
        print(f"Test batch shape: {images.shape}")
        print(f"Test labels shape: {labels.shape}")

    print("\n✅ All datasets ready!")
    print("   - Training set: for model training (with augmentation)")
    print("   - Validation set: for monitoring during training (no augmentation)")
    print("   - Test set: for final evaluation only (no augmentation, never seen during training)")


if __name__ == "__main__":
    main()
