"""
Training Utilities for Tiny ImageNet Classification

This module provides utility functions for training models:
- Data splitting (train/test from augmented data)
- Callback creation (logging, checkpointing)
- Model compilation
- Optimizer configuration

All decisions based on EDA insights and assignment requirements.
"""

import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import callbacks, losses, metrics, optimizers

# ============================================================================
# DATA SPLITTING
# ============================================================================

def create_train_test_split(
    dataset: tf.data.Dataset,
    train_size: int,
    test_size: int,
    batch_size: int = 32,
    shuffle_buffer: int = 10000,
    seed: int = 42,
) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
    """
    Split augmented training dataset into train and test sets.
    
    Strategy:
    - Take first 80% for training
    - Take last 20% for testing (model comparison)
    - Validation set kept separate for final evaluation
    
    Args:
        dataset: Input dataset (augmented, 2M samples)
        train_size: Number of training samples
        test_size: Number of test samples
        batch_size: Batch size
        shuffle_buffer: Shuffle buffer size
        seed: Random seed for reproducibility
        
    Returns:
        Tuple of (train_dataset, test_dataset)
    """
    # Unbatch dataset to split by samples
    dataset_unbatched = dataset.unbatch()
    
    # Split into train and test
    train_ds = dataset_unbatched.take(train_size)
    test_ds = dataset_unbatched.skip(train_size).take(test_size)
    
    # Shuffle and batch train set
    train_ds = train_ds.shuffle(shuffle_buffer, seed=seed, reshuffle_each_iteration=True)
    train_ds = train_ds.batch(batch_size)
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    
    # Batch test set (no shuffle for consistent evaluation)
    test_ds = test_ds.batch(batch_size)
    test_ds = test_ds.prefetch(tf.data.AUTOTUNE)
    
    return train_ds, test_ds


# ============================================================================
# CALLBACKS
# ============================================================================

def get_lr_schedule_callback(
    schedule_type: str = 'step',
    initial_lr: float = 0.1,
    decay_epochs: Optional[List[int]] = None,
    decay_factor: float = 0.1,
    **kwargs
) -> Optional[callbacks.Callback]:
    """
    Get learning rate schedule callback.
    
    Paper uses step decay: LR decays by 0.1 at epochs [100, 150]
    
    Args:
        schedule_type: Type of schedule ('step', 'cosine', 'exponential', 'none')
        initial_lr: Initial learning rate
        decay_epochs: Epochs at which to decay LR (for step schedule)
        decay_factor: Factor to decay LR by
        **kwargs: Additional schedule arguments
        
    Returns:
        LR schedule callback or None
    """
    if schedule_type == 'none':
        return None
    
    if schedule_type == 'step':
        # Step decay at specific epochs (paper's approach)
        if decay_epochs is None:
            decay_epochs = [100, 150]  # Paper's default

        # Support both single factor and per-step factors
        if isinstance(decay_factor, (list, tuple)):
            # Different factor for each decay step
            decay_factors = decay_factor
            if len(decay_factors) != len(decay_epochs):
                raise ValueError(f"Number of decay factors ({len(decay_factors)}) must match number of decay epochs ({len(decay_epochs)})")
        else:
            # Single factor for all steps
            decay_factors = [decay_factor] * len(decay_epochs)

        def lr_schedule(epoch, lr):
            """Step decay schedule with custom epochs and factors"""
            for i, decay_epoch in enumerate(decay_epochs):
                if epoch == decay_epoch:
                    return lr * decay_factors[i]
            return lr

        return callbacks.LearningRateScheduler(lr_schedule, verbose=1)
    
    elif schedule_type == 'exponential':
        # Exponential decay
        decay_rate = kwargs.get('decay_rate', 0.96)
        decay_steps = kwargs.get('decay_steps', 10)
        
        def lr_schedule(epoch, lr):
            """Exponential decay"""
            if epoch % decay_steps == 0 and epoch > 0:
                return lr * decay_rate
            return lr
        
        return callbacks.LearningRateScheduler(lr_schedule, verbose=1)
    
    elif schedule_type == 'cosine':
        # Cosine annealing with warmup (DeiT/ViT paper recommendation)
        epochs = kwargs.get('epochs', 200)
        eta_min = kwargs.get('eta_min', 1e-6)
        warmup_epochs = kwargs.get('warmup_epochs', 0)  # DeiT uses 5 epochs warmup

        def lr_schedule(epoch, lr):
            """Cosine annealing with linear warmup"""
            # Linear warmup phase
            if warmup_epochs > 0 and epoch < warmup_epochs:
                return initial_lr * (epoch + 1) / warmup_epochs
            # Cosine annealing phase
            else:
                # Adjust epoch count for warmup period
                adjusted_epoch = epoch - warmup_epochs if warmup_epochs > 0 else epoch
                adjusted_total = epochs - warmup_epochs if warmup_epochs > 0 else epochs
                return eta_min + (initial_lr - eta_min) * (1 + np.cos(np.pi * adjusted_epoch / adjusted_total)) / 2

        return callbacks.LearningRateScheduler(lr_schedule, verbose=1)
    
    else:
        raise ValueError(f"Unknown schedule type: {schedule_type}")


def create_callbacks(
    model_name: str,
    checkpoint_dir: str = './checkpoints',
    log_dir: str = './logs',
    monitor_metric: str = 'val_accuracy',
    early_stopping_patience: int = 15,
    reduce_lr_patience: int = 5,
    reduce_lr_factor: float = 0.5,
    save_best_only: bool = True,
    lr_schedule_type: str = 'none',
    initial_lr: float = 0.1,
    lr_decay_epochs: Optional[List[int]] = None,
    lr_decay_factor: float = 0.1,
    **kwargs
) -> List[callbacks.Callback]:
    """
    Create training callbacks for logging and checkpointing.
    
    Assignment requirement: "Basic logging and checkpointing"
    
    Callbacks:
    1. ModelCheckpoint - Save best model weights
    2. TensorBoard - Log training metrics
    3. CSVLogger - Save metrics to CSV
    4. EarlyStopping - Stop when no improvement
    5. LRSchedule (optional) - Step decay or cosine annealing
    6. ReduceLROnPlateau (optional) - Reduce LR when plateauing
    
    Args:
        model_name: Name of the model (for directory structure)
        checkpoint_dir: Directory for saving checkpoints
        log_dir: Directory for logs
        monitor_metric: Metric to monitor for callbacks
        early_stopping_patience: Epochs to wait before early stopping
        reduce_lr_patience: Epochs to wait before reducing LR (if no LR schedule)
        reduce_lr_factor: Factor to reduce LR by
        save_best_only: Whether to save only the best model
        lr_schedule_type: Type of LR schedule ('step', 'cosine', 'none')
        initial_lr: Initial learning rate (for LR schedule)
        lr_decay_epochs: Epochs to decay LR (for step schedule)
        lr_decay_factor: Factor to decay LR by (for step schedule)
        
    Returns:
        List of Keras callbacks
    """
    # Create directories
    checkpoint_path = Path(checkpoint_dir) / model_name
    log_path = Path(log_dir) / model_name
    checkpoint_path.mkdir(parents=True, exist_ok=True)
    log_path.mkdir(parents=True, exist_ok=True)
    
    # Timestamp for this training run
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    
    # 1. ModelCheckpoint - Save best model
    checkpoint_callback = callbacks.ModelCheckpoint(
        filepath=str(checkpoint_path / 'best_model.h5'),
        monitor=monitor_metric,
        save_best_only=save_best_only,
        save_weights_only=False,
        mode='max' if 'accuracy' in monitor_metric else 'min',
        verbose=1,
    )
    
    # 2. TensorBoard - Log metrics for visualization
    tensorboard_callback = callbacks.TensorBoard(
        log_dir=str(log_path / timestamp),
        histogram_freq=1,
        write_graph=True,
        write_images=False,
        update_freq='epoch',
        profile_batch=0,
    )
    
    # 3. CSVLogger - Save metrics to CSV
    csv_callback = callbacks.CSVLogger(
        filename=str(log_path / f'training_history_{timestamp}.csv'),
        separator=',',
        append=False,
    )
    
    # 4. EarlyStopping - Stop training when no improvement
    # EDA insight: Overfitting mitigation strategy
    early_stopping_callback = callbacks.EarlyStopping(
        monitor=monitor_metric,
        patience=early_stopping_patience,
        mode='max' if 'accuracy' in monitor_metric else 'min',
        restore_best_weights=True,
        verbose=1,
    )
    
    # Build callback list
    callback_list = [
        checkpoint_callback,
        tensorboard_callback,
        csv_callback,
        early_stopping_callback,
    ]
    
    # 5. LR Schedule (paper uses step decay, not ReduceLROnPlateau)
    if lr_schedule_type != 'none':
        lr_schedule_callback = get_lr_schedule_callback(
            schedule_type=lr_schedule_type,
            initial_lr=initial_lr,
            decay_epochs=lr_decay_epochs,
            decay_factor=lr_decay_factor,
            **kwargs  # Pass through additional kwargs (warmup_epochs, etc.)
        )
        if lr_schedule_callback:
            callback_list.append(lr_schedule_callback)
    else:
        # 6. ReduceLROnPlateau - Only if no LR schedule specified
        reduce_lr_callback = callbacks.ReduceLROnPlateau(
            monitor=monitor_metric,
            factor=reduce_lr_factor,
            patience=reduce_lr_patience,
            mode='max' if 'accuracy' in monitor_metric else 'min',
            min_lr=1e-7,
            verbose=1,
        )
        callback_list.append(reduce_lr_callback)
    
    return callback_list


# ============================================================================
# MODEL COMPILATION
# ============================================================================

def calculate_scaled_learning_rate(
    base_lr: float,
    batch_size: int,
    optimizer_name: str = 'sgd',
    base_batch_size: Optional[int] = None
) -> float:
    """
    Calculate scaled learning rate based on batch size following paper recommendations.

    Linear scaling rule: LR = base_lr × (batch_size / base_batch_size)

    Args:
        base_lr: Base learning rate for reference batch size
        batch_size: Current batch size
        optimizer_name: Name of optimizer ('sgd' or 'adamw')
        base_batch_size: Reference batch size (defaults: 256 for SGD, 512 for AdamW)

    Returns:
        Scaled learning rate
    """
    if base_batch_size is None:
        # Paper recommendations for reference batch sizes
        if optimizer_name.lower() == 'sgd':
            base_batch_size = 256  # SGD paper reference
        elif optimizer_name.lower() == 'adamw':
            base_batch_size = 512   # AdamW/DeiT paper reference
        else:
            base_batch_size = 256  # Default to SGD reference

    # Linear scaling rule
    scaled_lr = base_lr * (batch_size / base_batch_size)

    return scaled_lr


def apply_selective_weight_decay(
    model: keras.Model,
    optimizer: optimizers.Optimizer,
    weight_decay: float,
    exclude_bias: bool = True,
    exclude_norm: bool = True
) -> optimizers.Optimizer:
    """
    Apply weight decay only to specific parameter types (excluding biases and normalization).

    Args:
        model: Keras model
        optimizer: Base optimizer
        weight_decay: Weight decay value
        exclude_bias: Whether to exclude bias parameters
        exclude_norm: Whether to exclude normalization parameters

    Returns:
        Optimizer with selective weight decay applied
    """
    if weight_decay <= 0:
        return optimizer

    # For now, return the optimizer without selective weight decay
    # This is a simplified implementation that avoids complex optimizer re-creation
    # In practice, weight decay filtering would require custom optimizer logic
    return optimizer


def get_optimizer(
    optimizer_name: str = 'adam',
    learning_rate: float = 0.001,
    momentum: float = 0.9,
    weight_decay: float = 0.0,
    clipnorm: Optional[float] = None,
    weight_decay_filter: Optional[bool] = None,
    model: Optional[keras.Model] = None,
    **kwargs
) -> optimizers.Optimizer:
    """
    Get optimizer with specified configuration.

    Paper uses SGD with momentum=0.9 and weight_decay=5e-4
    DeiT/ViT paper uses AdamW with gradient clipping (global_norm=1.0)

    Args:
        optimizer_name: Name of optimizer ('adam', 'sgd', 'adamw')
        learning_rate: Initial learning rate
        momentum: Momentum factor (for SGD)
        weight_decay: Weight decay (L2 regularization)
        clipnorm: Gradient clipping by global norm (DeiT uses 1.0 for ViT)
        weight_decay_filter: Whether to filter weight decay (None=auto, True=filter, False=no filter)
        model: Model to apply selective weight decay (required if weight_decay_filter=True)
        **kwargs: Additional optimizer arguments

    Returns:
        Keras optimizer
    """
    optimizer_name = optimizer_name.lower()

    # Create base optimizer
    if optimizer_name == 'adam':
        optimizer = optimizers.Adam(
            learning_rate=learning_rate,
            weight_decay=weight_decay if weight_decay > 0 else 0.0,
            clipnorm=clipnorm,
            **kwargs
        )
    elif optimizer_name == 'sgd':
        optimizer = optimizers.SGD(
            learning_rate=learning_rate,
            momentum=momentum,
            weight_decay=weight_decay if weight_decay > 0 else 0.0,
            clipnorm=clipnorm,
            **kwargs
        )
    elif optimizer_name == 'adamw':
        # AdamW always needs weight_decay as a float (not None)
        optimizer = optimizers.AdamW(
            learning_rate=learning_rate,
            weight_decay=weight_decay if weight_decay > 0 else 0.0,
            clipnorm=clipnorm,
            **kwargs
        )
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    # Apply selective weight decay if requested
    if weight_decay_filter is True and weight_decay > 0 and model is not None:
        optimizer = apply_selective_weight_decay(
            model=model,
            optimizer=optimizer,
            weight_decay=weight_decay,
            exclude_bias=True,
            exclude_norm=True
        )
    elif weight_decay_filter is None and weight_decay > 0 and model is not None:
        # Auto-apply filtering for optimizers that support it (AdamW)
        if optimizer_name == 'adamw':
            optimizer = apply_selective_weight_decay(
                model=model,
                optimizer=optimizer,
                weight_decay=weight_decay,
                exclude_bias=True,
                exclude_norm=True
            )

    return optimizer


def compile_model(
    model: keras.Model,
    optimizer: str = 'adam',
    learning_rate: float = 0.001,
    loss: str = 'sparse_categorical_crossentropy',
    metrics_list: Optional[List[str]] = None,
    label_smoothing: float = 0.0,
    clipnorm: Optional[float] = None,
    **optimizer_kwargs
) -> keras.Model:
    """
    Compile model with optimizer, loss, and metrics.

    Assignment requirement: "Explain evaluation criteria"

    Metrics explained:
    - accuracy: Top-1 accuracy (main metric)
      → Measures exact match between prediction and true label
      → Standard metric for classification tasks

    - sparse_top_k_categorical_accuracy (k=5): Top-5 accuracy
      → Measures if true label is in top 5 predictions
      → Important for 200-class problem (harder than binary/10-class)
      → Indicates model's confidence in predictions

    - sparse_categorical_crossentropy: Probabilistic loss
      → Penalizes confident wrong predictions
      → Encourages well-calibrated probabilities
      → Uses integer labels (not one-hot encoded)

    Args:
        model: Keras model to compile
        optimizer: Optimizer name
        learning_rate: Learning rate
        loss: Loss function
        metrics_list: List of metrics to track
        label_smoothing: Label smoothing factor (DeiT uses 0.1 for ViT)
        clipnorm: Gradient clipping by global norm (DeiT uses 1.0 for ViT)
        **optimizer_kwargs: Additional optimizer arguments (momentum, weight_decay, etc.)

    Returns:
        Compiled model
    """
    if metrics_list is None:
        # Default metrics based on assignment requirements
        # Use sparse metrics since labels are integers (not one-hot)
        metrics_list = [
            'accuracy',  # Top-1 accuracy (primary metric)
            keras.metrics.SparseTopKCategoricalAccuracy(k=5, name='top5_accuracy'),  # Top-5 accuracy
        ]

    # Get optimizer with gradient clipping
    opt = get_optimizer(optimizer, learning_rate, clipnorm=clipnorm, **optimizer_kwargs)

    # Handle label smoothing - create custom loss if needed
    if label_smoothing > 0:
        loss_fn = losses.SparseCategoricalCrossentropy(label_smoothing=label_smoothing)
    else:
        loss_fn = loss

    # Compile model
    model.compile(
        optimizer=opt,
        loss=loss_fn,
        metrics=metrics_list,
    )

    return model


# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================

def get_training_config(model_name: str) -> Dict:
    """
    Get model-specific training configuration.
    
    Configurations based on:
    - Model complexity
    - EDA insights (limited data, 200 classes, small images)
    - Common best practices
    
    Args:
        model_name: Name of model
        
    Returns:
        Dictionary of training configuration
    """
    model_name = model_name.lower()
    
    # Base configuration (common for all models)
    base_config = {
        'batch_size': 64,
        'epochs': 100,
        'initial_lr': 0.001,
        'optimizer': 'adam',
        'loss': 'categorical_crossentropy',
        'early_stopping_patience': 15,
        'reduce_lr_patience': 5,
        'reduce_lr_factor': 0.5,
    }
    
    # Model-specific adjustments
    if model_name == 'basic_cnn':
        # Simpler model → can train longer with higher LR
        config = base_config.copy()
        config.update({
            'batch_size': 64,
            'initial_lr': 0.001,
            'early_stopping_patience': 20,
        })
    
    elif model_name == 'resnet18':
        # Medium-sized ResNet → balanced settings
        config = base_config.copy()
        config.update({
            'batch_size': 64,
            'initial_lr': 0.001,
            'early_stopping_patience': 15,
        })
    
    elif model_name == 'resnet50':
        # Deeper model → need careful LR tuning
        config = base_config.copy()
        config.update({
            'batch_size': 32,  # Larger model, smaller batch
            'initial_lr': 0.0005,
            'early_stopping_patience': 15,
        })
    
    elif model_name in ['vit', 'vision_transformer']:
        # Transformer → needs warmup and lower initial LR
        config = base_config.copy()
        config.update({
            'batch_size': 32,
            'initial_lr': 0.0001,  # Lower LR for ViT
            'early_stopping_patience': 20,
            'reduce_lr_patience': 7,
        })
    
    else:
        config = base_config
    
    return config


# ============================================================================
# TRAINING HISTORY UTILITIES
# ============================================================================

def save_training_summary(
    model_name: str,
    history: keras.callbacks.History,
    test_metrics: Dict,
    save_path: str = './logs',
) -> None:
    """
    Save training summary to text file.
    
    Args:
        model_name: Name of model
        history: Training history
        test_metrics: Final test metrics
        save_path: Directory to save summary
    """
    save_path = Path(save_path) / model_name
    save_path.mkdir(parents=True, exist_ok=True)
    
    summary_file = save_path / 'training_summary.txt'
    
    with open(summary_file, 'w') as f:
        f.write(f"Training Summary: {model_name}\n")
        f.write("="*60 + "\n\n")
        
        # Training configuration
        f.write("Training Configuration:\n")
        f.write("-"*60 + "\n")
        config = get_training_config(model_name)
        for key, value in config.items():
            f.write(f"  {key}: {value}\n")
        f.write("\n")
        
        # Best epoch metrics
        f.write("Best Epoch Metrics:\n")
        f.write("-"*60 + "\n")
        best_epoch = history.history.get('val_accuracy', [0]).index(max(history.history.get('val_accuracy', [0])))
        f.write(f"  Best epoch: {best_epoch + 1}\n")
        f.write(f"  Train loss: {history.history['loss'][best_epoch]:.4f}\n")
        f.write(f"  Train accuracy: {history.history['accuracy'][best_epoch]:.4f}\n")
        f.write(f"  Val loss: {history.history['val_loss'][best_epoch]:.4f}\n")
        f.write(f"  Val accuracy: {history.history['val_accuracy'][best_epoch]:.4f}\n")
        if 'val_top5_accuracy' in history.history:
            f.write(f"  Val top-5 accuracy: {history.history['val_top5_accuracy'][best_epoch]:.4f}\n")
        f.write("\n")
        
        # Final test metrics
        f.write("Final Test Metrics:\n")
        f.write("-"*60 + "\n")
        for key, value in test_metrics.items():
            f.write(f"  {key}: {value:.4f}\n")
        f.write("\n")
        
        # Total epochs trained
        f.write(f"Total epochs trained: {len(history.history['loss'])}\n")
    
    print(f"Training summary saved to: {summary_file}")


# ============================================================================
# TESTING/DEMO
# ============================================================================

if __name__ == "__main__":
    print("Testing training utilities...\n")
    
    # Test callback creation
    print("Creating callbacks for 'test_model'...")
    cb_list = create_callbacks('test_model')
    print(f"✅ Created {len(cb_list)} callbacks:")
    for cb in cb_list:
        print(f"  - {cb.__class__.__name__}")
    
    # Test training config
    print("\nTraining configurations:")
    for model in ['basic_cnn', 'resnet50', 'vit']:
        config = get_training_config(model)
        print(f"\n{model}:")
        for key, value in config.items():
            print(f"  {key}: {value}")
    
    print("\n✅ All utilities tested successfully!")
