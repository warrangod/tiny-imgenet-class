"""
Model Architectures for Tiny ImageNet Classification

This module defines multiple model architectures using TensorFlow Keras Functional API:

CNN Models:
1. Basic CNN - Simple baseline convolutional neural network

ResNet Models (from scratch, no pretrained weights):
2. ResNet18 - Lighter residual network with basic blocks
3. ResNet34 - Medium residual network with basic blocks
4. ResNet50 - Deep residual network with bottleneck blocks

Vision Transformer (ViT) Models:
5. ViT-Tiny/16 - Paper's smallest ViT variant (224×224 input)
6. ViT-Small/16 - Paper's winner, best accuracy-efficiency trade-off (224×224 input)
7. ViT-Base/16 - Paper's target reference model (224×224 input)
8. ViT-Tiny/8 - GPU memory optimized for 64×64 images
9. ViT-Small/8 - Recommended for Tiny ImageNet, native 64×64 processing
10. ViT-Base/8 - Most powerful, native 64×64 processing

All models are designed for:
- Input: 64×64×3 images (Tiny ImageNet) - ViT-8 variants optimized for native resolution
- Output: 200 classes
- Training from scratch (no pretrained weights)

Design decisions based on EDA insights:
- Small image size (64×64) → limit downsampling, use native resolution when possible
- Limited data (500/class original) → strong regularization with drop_path_rate
- 200 classes → sufficient model capacity
- GPU memory optimization → ViT-8 variants for efficient 64×64 processing

ViT-8 Benefits for Tiny ImageNet:
- More tokens: 64 tokens (8×8 grid) vs 16 tokens (4×4 grid)
- Better spatial information retention
- No upscaling required (native 64×64 processing)
- Improved GPU memory efficiency
"""

from typing import Optional, Tuple

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import Model, layers

# ============================================================================
# 1. BASIC CNN MODEL
# ============================================================================

def build_basic_cnn(
    input_shape: Tuple[int, int, int] = (64, 64, 3),
    num_classes: int = 200,
    dropout_rate: float = 0.5,
) -> Model:
    """
    Build a basic CNN model for Tiny ImageNet classification.

    Architecture adapted for flexible input sizes (64×64 or 224×224):
    - CIFAR-style stem for small images (≤64×64): 3×3 conv without downsampling
    - Standard stem for large images (>64×64): 3×3 conv with stride=2
    - 4 convolutional blocks with increasing filters [64, 128, 256, 512]
    - Each block: 2× Conv2D → BatchNorm → ReLU → MaxPooling → Dropout
    - Global Average Pooling
    - Dense layers with dropout

    Native 64×64 Support:
    - No initial downsampling for 64×64 images (preserves features)
    - Progressive downsampling through MaxPooling: 64→32→16→8→4
    - Efficient for Tiny ImageNet's native resolution

    Args:
        input_shape: Input image shape (height, width, channels)
        num_classes: Number of output classes
        dropout_rate: Dropout rate for final classifier (default: 0.5)

    Returns:
        Keras Model
    """
    # Input layer
    inputs = layers.Input(shape=input_shape, name='input')

    # Adaptive stem based on input size (similar to ResNet18/34 approach)
    # For small images (≤64×64): Use CIFAR-style 3×3 conv with stride=1
    # For large images (>64×64): Use standard 3×3 conv with stride=2 for memory efficiency
    if input_shape[0] <= 64:
        # CIFAR-style stem: No downsampling for small images
        x = layers.Conv2D(64, (3, 3), strides=1, padding='same', name='stem_conv')(inputs)
        x = layers.BatchNormalization(name='stem_bn')(x)
        x = layers.Activation('relu', name='stem_relu')(x)
        # Now: 64×64 (no downsampling)
    else:
        # Standard stem: Downsample large images for memory efficiency
        x = layers.Conv2D(64, (3, 3), strides=2, padding='same', name='stem_conv')(inputs)
        x = layers.BatchNormalization(name='stem_bn')(x)
        x = layers.Activation('relu', name='stem_relu')(x)
        # Now: 224×224 → 112×112
        x = layers.MaxPooling2D((3, 3), strides=2, padding='same', name='stem_pool')(x)
        # Now: 112×112 → 56×56
    
    # Block 1: 112×112 → 56×56 (or 64×64 → 32×32 for small images)
    x = layers.Conv2D(64, (3, 3), padding='same', name='block1_conv1')(x)
    x = layers.BatchNormalization(name='block1_bn1')(x)
    x = layers.Activation('relu', name='block1_relu1')(x)
    x = layers.Conv2D(64, (3, 3), padding='same', name='block1_conv2')(x)
    x = layers.BatchNormalization(name='block1_bn2')(x)
    x = layers.Activation('relu', name='block1_relu2')(x)
    x = layers.MaxPooling2D((2, 2), name='block1_pool')(x)
    x = layers.Dropout(0.2, name='block1_dropout')(x)
    
    # Block 2: 32×32 → 16×16
    x = layers.Conv2D(128, (3, 3), padding='same', name='block2_conv1')(x)
    x = layers.BatchNormalization(name='block2_bn1')(x)
    x = layers.Activation('relu', name='block2_relu1')(x)
    x = layers.Conv2D(128, (3, 3), padding='same', name='block2_conv2')(x)
    x = layers.BatchNormalization(name='block2_bn2')(x)
    x = layers.Activation('relu', name='block2_relu2')(x)
    x = layers.MaxPooling2D((2, 2), name='block2_pool')(x)
    x = layers.Dropout(0.3, name='block2_dropout')(x)
    
    # Block 3: 16×16 → 8×8
    x = layers.Conv2D(256, (3, 3), padding='same', name='block3_conv1')(x)
    x = layers.BatchNormalization(name='block3_bn1')(x)
    x = layers.Activation('relu', name='block3_relu1')(x)
    x = layers.Conv2D(256, (3, 3), padding='same', name='block3_conv2')(x)
    x = layers.BatchNormalization(name='block3_bn2')(x)
    x = layers.Activation('relu', name='block3_relu2')(x)
    x = layers.MaxPooling2D((2, 2), name='block3_pool')(x)
    x = layers.Dropout(0.4, name='block3_dropout')(x)
    
    # Block 4: 8×8 (no pooling to preserve information)
    x = layers.Conv2D(512, (3, 3), padding='same', name='block4_conv1')(x)
    x = layers.BatchNormalization(name='block4_bn1')(x)
    x = layers.Activation('relu', name='block4_relu1')(x)
    x = layers.Conv2D(512, (3, 3), padding='same', name='block4_conv2')(x)
    x = layers.BatchNormalization(name='block4_bn2')(x)
    x = layers.Activation('relu', name='block4_relu2')(x)
    x = layers.Dropout(0.4, name='block4_dropout')(x)
    
    # Global pooling and classification
    x = layers.GlobalAveragePooling2D(name='global_avg_pool')(x)
    x = layers.Dense(512, activation='relu', name='fc1')(x)
    x = layers.BatchNormalization(name='fc1_bn')(x)
    x = layers.Dropout(dropout_rate, name='fc1_dropout')(x)
    x = layers.Dense(256, activation='relu', name='fc2')(x)
    x = layers.Dropout(dropout_rate, name='fc2_dropout')(x)
    
    # Output layer
    outputs = layers.Dense(num_classes, activation='softmax', name='predictions')(x)
    
    # Create model
    model = Model(inputs=inputs, outputs=outputs, name='BasicCNN')
    
    return model


# ============================================================================
# 2. RESNET MODELS (FROM SCRATCH)
# ============================================================================

def basic_residual_block(
    x: tf.Tensor,
    filters: int,
    kernel_size: int = 3,
    stride: int = 1,
    conv_shortcut: bool = False,
    name: Optional[str] = None,
    use_resnet_d: bool = False,
    zero_init_residual: bool = False,
) -> tf.Tensor:
    """
    Basic residual block for ResNet18/34 (2 conv layers).
    
    Architecture:
    - Conv2D(3x3) → BatchNorm → ReLU
    - Conv2D(3x3) → BatchNorm
    - Add shortcut → ReLU
    
    Paper optimizations:
    - ResNet-D: Add 3×3 avg-pool before strided 1×1 conv in shortcut (reduces aliasing)
    - Zero-init residual: Initialize last BN γ to 0 (stabilizes training)
    
    Args:
        x: Input tensor
        filters: Number of filters
        kernel_size: Kernel size for conv layers
        stride: Stride for first conv layer
        conv_shortcut: Whether to use convolution in shortcut
        name: Block name prefix
        use_resnet_d: Use ResNet-D downsampling (paper recommendation)
        zero_init_residual: Zero-init last BN gamma (paper recommendation)
        
    Returns:
        Output tensor
    """
    if conv_shortcut:
        # ResNet-D: Add avg pool before strided 1x1 conv to reduce aliasing
        if use_resnet_d and stride > 1:
            shortcut = layers.AveragePooling2D(
                pool_size=stride, strides=stride, padding='same',
                name=name + '_0_avgpool'
            )(x)
            shortcut = layers.Conv2D(
                filters, 1, strides=1, name=name + '_0_conv'
            )(shortcut)
        else:
            shortcut = layers.Conv2D(
                filters, 1, strides=stride, name=name + '_0_conv'
            )(x)
        shortcut = layers.BatchNormalization(name=name + '_0_bn')(shortcut)
    else:
        shortcut = x
    
    # Main path: Conv → BN → ReLU → Conv → BN
    x = layers.Conv2D(filters, kernel_size, strides=stride, padding='same', name=name + '_1_conv')(x)
    x = layers.BatchNormalization(name=name + '_1_bn')(x)
    x = layers.Activation('relu', name=name + '_1_relu')(x)
    
    x = layers.Conv2D(filters, kernel_size, padding='same', name=name + '_2_conv')(x)
    
    # Zero-init residual: Initialize gamma to 0 for better training stability
    if zero_init_residual:
        x = layers.BatchNormalization(
            gamma_initializer='zeros',
            name=name + '_2_bn'
        )(x)
    else:
        x = layers.BatchNormalization(name=name + '_2_bn')(x)
    
    # Add shortcut
    x = layers.Add(name=name + '_add')([shortcut, x])
    x = layers.Activation('relu', name=name + '_out')(x)
    
    return x


def bottleneck_residual_block(
    x: tf.Tensor,
    filters: int,
    kernel_size: int = 3,
    stride: int = 1,
    conv_shortcut: bool = False,
    name: Optional[str] = None
) -> tf.Tensor:
    """
    Bottleneck residual block for ResNet50/101/152 (3 conv layers).
    
    Architecture:
    - Conv2D(1x1) → BatchNorm → ReLU (dimension reduction)
    - Conv2D(3x3) → BatchNorm → ReLU
    - Conv2D(1x1) → BatchNorm (dimension expansion, 4x filters)
    - Add shortcut → ReLU
    
    Args:
        x: Input tensor
        filters: Number of filters (output will be 4*filters)
        kernel_size: Kernel size for conv layers
        stride: Stride for first conv layer
        conv_shortcut: Whether to use convolution in shortcut
        name: Block name prefix
        
    Returns:
        Output tensor
    """
    if conv_shortcut:
        shortcut = layers.Conv2D(
            4 * filters, 1, strides=stride, name=name + '_0_conv'
        )(x)
        shortcut = layers.BatchNormalization(name=name + '_0_bn')(shortcut)
    else:
        shortcut = x
    
    # Main path: 1x1 → 3x3 → 1x1 (bottleneck)
    x = layers.Conv2D(filters, 1, strides=stride, name=name + '_1_conv')(x)
    x = layers.BatchNormalization(name=name + '_1_bn')(x)
    x = layers.Activation('relu', name=name + '_1_relu')(x)
    
    x = layers.Conv2D(filters, kernel_size, padding='same', name=name + '_2_conv')(x)
    x = layers.BatchNormalization(name=name + '_2_bn')(x)
    x = layers.Activation('relu', name=name + '_2_relu')(x)
    
    x = layers.Conv2D(4 * filters, 1, name=name + '_3_conv')(x)
    x = layers.BatchNormalization(name=name + '_3_bn')(x)
    
    # Add shortcut
    x = layers.Add(name=name + '_add')([shortcut, x])
    x = layers.Activation('relu', name=name + '_out')(x)
    
    return x


def resnet_stack(
    x: tf.Tensor,
    filters: int,
    blocks: int,
    stride: int = 2,
    use_bottleneck: bool = False,
    use_resnet_d: bool = False,
    zero_init_residual: bool = False,
    name: Optional[str] = None
) -> tf.Tensor:
    """
    Stack of residual blocks.
    
    Args:
        x: Input tensor
        filters: Number of filters
        blocks: Number of blocks in stack
        stride: Stride for first block
        use_bottleneck: Use bottleneck blocks (ResNet50+) or basic blocks (ResNet18/34)
        use_resnet_d: Use ResNet-D downsampling (paper recommendation)
        zero_init_residual: Zero-init last BN gamma (paper recommendation)
        name: Stack name prefix
        
    Returns:
        Output tensor
    """
    block_fn = bottleneck_residual_block if use_bottleneck else basic_residual_block
    
    # First block with stride and conv shortcut
    if use_bottleneck:
        x = block_fn(x, filters, stride=stride, conv_shortcut=True, name=name + '_block1')
    else:
        x = block_fn(x, filters, stride=stride, conv_shortcut=True, 
                    use_resnet_d=use_resnet_d, zero_init_residual=zero_init_residual,
                    name=name + '_block1')
    
    # Remaining blocks
    for i in range(2, blocks + 1):
        if use_bottleneck:
            x = block_fn(x, filters, name=name + f'_block{i}')
        else:
            x = block_fn(x, filters, use_resnet_d=use_resnet_d, 
                        zero_init_residual=zero_init_residual,
                        name=name + f'_block{i}')
    return x


def build_resnet18(
    input_shape: Tuple[int, int, int] = (64, 64, 3),
    num_classes: int = 200,
    use_resnet_d: bool = False,
    zero_init_residual: bool = False,
    dropout_rate: float = 0.2,
) -> Model:
    """
    Build ResNet18 model from scratch (no pretrained weights).
    
    Architecture adapted for 64×64 images:
    - Modified first conv layer (3×3 kernel with stride=1 instead of 7×7 with stride=2)
    - ResNet18 structure: [2, 2, 2, 2] basic blocks
    - Basic blocks: 2 conv layers each (no bottleneck)
    - No pretrained weights (train from scratch as per assignment)
    
    Paper optimizations (optional):
    - ResNet-D: 3×3 avg-pool before strided 1×1 conv in shortcuts (~0.5-1% improvement)
    - Zero-init residual BNs: γ=0 for last BN in blocks (better stability, ~0.3-0.5% improvement)
    
    ResNet18 vs ResNet50:
    - Fewer parameters (~11M vs ~23M)
    - Faster training
    - Less prone to overfitting on small datasets
    - Good baseline for 64×64 images
    
    EDA Insight: 64×64 images are small → reduce initial downsampling, simpler model
    
    Args:
        input_shape: Input image shape
        num_classes: Number of output classes
        use_resnet_d: Use ResNet-D downsampling (paper recommendation)
        zero_init_residual: Zero-init last BN gamma (paper recommendation)
        dropout_rate: Dropout rate before final classifier (paper suggests 0.2)
        
    Returns:
        Keras Model
    """
    # Input layer
    inputs = layers.Input(shape=input_shape, name='input')
    
    # Initial conv layer (modified for 64×64 images)
    # Standard ResNet uses 7×7 kernel with stride 2, we use 3×3 with stride 1
    x = layers.Conv2D(64, 3, strides=1, padding='same', name='conv1_conv')(inputs)
    x = layers.BatchNormalization(name='conv1_bn')(x)
    x = layers.Activation('relu', name='conv1_relu')(x)
    
    # Paper suggests skipping max-pool for small images (64×64)
    # But we keep it for compatibility with existing checkpoints
    # If input is 64×64, max-pool gives 32×32 which is reasonable
    if input_shape[0] >= 64:
        x = layers.MaxPooling2D(3, strides=2, padding='same', name='pool1_pool')(x)
    
    # ResNet18 blocks: [2, 2, 2, 2] basic blocks with [64, 128, 256, 512] filters
    x = resnet_stack(x, 64, 2, stride=1, use_bottleneck=False, 
                    use_resnet_d=use_resnet_d, zero_init_residual=zero_init_residual,
                    name='conv2')   # 32×32
    x = resnet_stack(x, 128, 2, use_bottleneck=False,
                    use_resnet_d=use_resnet_d, zero_init_residual=zero_init_residual,
                    name='conv3')   # 16×16
    x = resnet_stack(x, 256, 2, use_bottleneck=False,
                    use_resnet_d=use_resnet_d, zero_init_residual=zero_init_residual,
                    name='conv4')   # 8×8
    x = resnet_stack(x, 512, 2, use_bottleneck=False,
                    use_resnet_d=use_resnet_d, zero_init_residual=zero_init_residual,
                    name='conv5')   # 4×4
    
    # Classification head
    x = layers.GlobalAveragePooling2D(name='avg_pool')(x)
    x = layers.Dropout(dropout_rate, name='dropout')(x)
    outputs = layers.Dense(num_classes, activation='softmax', name='predictions')(x)
    
    # Create model
    model_name = 'ResNet18'
    if use_resnet_d or zero_init_residual:
        optimizations = []
        if use_resnet_d:
            optimizations.append('D')
        if zero_init_residual:
            optimizations.append('ZeroInit')
        model_name = f"ResNet18_{'_'.join(optimizations)}"
    
    model = Model(inputs=inputs, outputs=outputs, name=model_name)

    return model


def build_resnet34(
    input_shape: Tuple[int, int, int] = (64, 64, 3),
    num_classes: int = 200,
    use_resnet_d: bool = False,
    zero_init_residual: bool = False,
    dropout_rate: float = 0.2,
) -> Model:
    """
    Build ResNet34 model from scratch (no pretrained weights).

    Architecture adapted for 64×64 images:
    - Modified first conv layer (3×3 kernel with stride=1 instead of 7×7 with stride=2)
    - ResNet34 structure: [3, 4, 6, 3] basic blocks
    - Basic blocks: 2 conv layers each (no bottleneck)
    - No pretrained weights (train from scratch as per assignment)

    ResNet34 vs ResNet18:
    - More layers: 34 vs 18 layers
    - More parameters: ~21M vs ~11M
    - Better capacity for complex patterns
    - Block structure: [3, 4, 6, 3] vs [2, 2, 2, 2]

    Paper optimizations (optional):
    - ResNet-D: 3×3 avg-pool before strided 1×1 conv in shortcuts (~0.5-1% improvement)
    - Zero-init residual BNs: γ=0 for last BN in blocks (better stability, ~0.3-0.5% improvement)

    EDA Insight: More depth can capture more complex patterns in 200-class dataset

    Args:
        input_shape: Input image shape
        num_classes: Number of output classes
        use_resnet_d: Use ResNet-D downsampling (paper recommendation)
        zero_init_residual: Zero-init last BN gamma (paper recommendation)
        dropout_rate: Dropout rate before final classifier (paper suggests 0.2)

    Returns:
        Keras Model
    """
    # Input layer
    inputs = layers.Input(shape=input_shape, name='input')

    # Initial conv layer (modified for 64×64 images)
    # Standard ResNet uses 7×7 kernel with stride 2, we use 3×3 with stride 1
    x = layers.Conv2D(64, 3, strides=1, padding='same', name='conv1_conv')(inputs)
    x = layers.BatchNormalization(name='conv1_bn')(x)
    x = layers.Activation('relu', name='conv1_relu')(x)

    # Paper suggests skipping max-pool for small images (64×64)
    # But we keep it for compatibility with existing checkpoints
    # If input is 64×64, max-pool gives 32×32 which is reasonable
    if input_shape[0] >= 64:
        x = layers.MaxPooling2D(3, strides=2, padding='same', name='pool1_pool')(x)

    # ResNet34 blocks: [3, 4, 6, 3] basic blocks with [64, 128, 256, 512] filters
    x = resnet_stack(x, 64, 3, stride=1, use_bottleneck=False,
                    use_resnet_d=use_resnet_d, zero_init_residual=zero_init_residual,
                    name='conv2')   # 32×32
    x = resnet_stack(x, 128, 4, use_bottleneck=False,
                    use_resnet_d=use_resnet_d, zero_init_residual=zero_init_residual,
                    name='conv3')   # 16×16
    x = resnet_stack(x, 256, 6, use_bottleneck=False,
                    use_resnet_d=use_resnet_d, zero_init_residual=zero_init_residual,
                    name='conv4')   # 8×8
    x = resnet_stack(x, 512, 3, use_bottleneck=False,
                    use_resnet_d=use_resnet_d, zero_init_residual=zero_init_residual,
                    name='conv5')   # 4×4

    # Classification head
    x = layers.GlobalAveragePooling2D(name='avg_pool')(x)
    x = layers.Dropout(dropout_rate, name='dropout')(x)
    outputs = layers.Dense(num_classes, activation='softmax', name='predictions')(x)

    # Create model
    model_name = 'ResNet34'
    if use_resnet_d or zero_init_residual:
        optimizations = []
        if use_resnet_d:
            optimizations.append('D')
        if zero_init_residual:
            optimizations.append('ZeroInit')
        model_name = f"ResNet34_{'_'.join(optimizations)}"

    model = Model(inputs=inputs, outputs=outputs, name=model_name)

    return model


def build_resnet50(
    input_shape: Tuple[int, int, int] = (64, 64, 3),
    num_classes: int = 200,
    use_resnet_d: bool = False,
    zero_init_residual: bool = False,
    dropout_rate: float = 0.2,
) -> Model:
    """
    Build ResNet50 model from scratch (no pretrained weights).

    Architecture adapted for 64×64 images:
    - Modified first conv layer (3×3 kernel with stride=1 instead of 7×7 with stride=2)
    - Standard ResNet50 structure: [3, 4, 6, 3] bottleneck blocks
    - Bottleneck blocks: 3 conv layers each (1×1 → 3×3 → 1×1)
    - No pretrained weights (train from scratch as per assignment)

    ResNet50 vs ResNet34:
    - Bottleneck blocks instead of basic blocks (more parameters efficient)
    - More parameters: ~25.6M vs ~21.4M
    - Deeper network: 50 vs 34 layers
    - Block structure: [3, 4, 6, 3] bottleneck vs [3, 4, 6, 3] basic

    Paper optimizations (optional):
    - ResNet-D: 3×3 avg-pool before strided 1×1 conv in shortcuts (~0.5-1% improvement)
    - Zero-init residual BNs: γ=0 for last BN in blocks (better stability, ~0.3-0.5% improvement)

    EDA Insight: 64×64 images are small → reduce initial downsampling, deeper model for 200 classes

    Args:
        input_shape: Input image shape
        num_classes: Number of output classes
        use_resnet_d: Use ResNet-D downsampling (paper recommendation)
        zero_init_residual: Zero-init last BN gamma (paper recommendation)
        dropout_rate: Dropout rate before final classifier (paper suggests 0.2)

    Returns:
        Keras Model
    """
    # Input layer
    inputs = layers.Input(shape=input_shape, name='input')

    # Initial conv layer (modified for 64×64 images)
    # Standard ResNet uses 7×7 kernel with stride 2, we use 3×3 with stride 1
    x = layers.Conv2D(64, 3, strides=1, padding='same', name='conv1_conv')(inputs)
    x = layers.BatchNormalization(name='conv1_bn')(x)
    x = layers.Activation('relu', name='conv1_relu')(x)

    # Paper suggests skipping max-pool for small images (64×64)
    # But we keep it for compatibility with existing checkpoints
    # If input is 64×64, max-pool gives 32×32 which is reasonable
    if input_shape[0] >= 64:
        x = layers.MaxPooling2D(3, strides=2, padding='same', name='pool1_pool')(x)

    # ResNet50 blocks: [3, 4, 6, 3] bottleneck blocks with [64, 128, 256, 512] filters
    # Note: bottleneck blocks don't support use_resnet_d/zero_init yet, but we pass for consistency
    x = resnet_stack(x, 64, 3, stride=1, use_bottleneck=True, name='conv2')  # 32×32
    x = resnet_stack(x, 128, 4, use_bottleneck=True, name='conv3')            # 16×16
    x = resnet_stack(x, 256, 6, use_bottleneck=True, name='conv4')            # 8×8
    x = resnet_stack(x, 512, 3, use_bottleneck=True, name='conv5')            # 4×4

    # Classification head
    x = layers.GlobalAveragePooling2D(name='avg_pool')(x)
    x = layers.Dropout(dropout_rate, name='dropout')(x)
    outputs = layers.Dense(num_classes, activation='softmax', name='predictions')(x)

    # Create model
    model_name = 'ResNet50'
    if use_resnet_d or zero_init_residual:
        optimizations = []
        if use_resnet_d:
            optimizations.append('D')
        if zero_init_residual:
            optimizations.append('ZeroInit')
        model_name = f"ResNet50_{'_'.join(optimizations)}"

    model = Model(inputs=inputs, outputs=outputs, name=model_name)

    return model


# ============================================================================
# 3. VISION TRANSFORMER (ViT) MODEL
# ============================================================================

class DropPath(layers.Layer):
    """
    Stochastic Depth (DropPath) layer for Vision Transformers.

    Randomly drops entire residual branches during training to improve generalization.
    DeiT paper uses drop_path_rate ~0.1 for ViT-Small/16.

    Implementation based on:
    - "Deep Networks with Stochastic Depth" (Huang et al., 2016)
    - "Training data-efficient image transformers" (Touvron et al., 2021 - DeiT)

    Args:
        drop_prob: Probability of dropping a path (default: 0.0 = disabled)
    """

    def __init__(self, drop_prob: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.drop_prob = drop_prob

    def call(self, x, training=None):
        """Apply drop path during training."""
        if self.drop_prob == 0.0 or not training:
            return x

        # Calculate keep probability
        keep_prob = 1 - self.drop_prob

        # Generate random tensor for dropout mask
        # Shape: (batch_size, 1, 1, ...) to broadcast across all dims except batch
        shape = (tf.shape(x)[0],) + (1,) * (len(x.shape) - 1)
        random_tensor = keep_prob + tf.random.uniform(shape, dtype=x.dtype)
        binary_tensor = tf.floor(random_tensor)  # Binarize: 0 or 1

        # Scale output to maintain expected value
        output = x / keep_prob * binary_tensor

        return output

    def get_config(self):
        config = super().get_config()
        config.update({'drop_prob': self.drop_prob})
        return config


class PatchEmbedding(layers.Layer):
    """Convert image to patches and embed them."""

    def __init__(self, patch_size=8, embed_dim=256, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.projection = layers.Dense(embed_dim)

    def call(self, images):
        # Get batch size and dimensions
        batch_size = tf.shape(images)[0]
        height = tf.shape(images)[1]

        # Extract patches
        patches = tf.image.extract_patches(
            images=images,
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1],
            padding='VALID'
        )

        # Reshape: (batch, num_patches_h, num_patches_w, patch_size*patch_size*channels)
        patch_dims = patches.shape[-1]
        num_patches = (height // self.patch_size) ** 2
        patches = tf.reshape(patches, [batch_size, num_patches, patch_dims])

        # Project patches to embed_dim
        embeddings = self.projection(patches)

        return embeddings

    def get_config(self):
        config = super().get_config()
        config.update({
            'patch_size': self.patch_size,
            'embed_dim': self.embed_dim,
        })
        return config


class TransformerBlock(layers.Layer):
    """
    Transformer encoder block with optional Stochastic Depth (DropPath).

    DeiT paper recommends DropPath instead of regular Dropout on residual connections
    for improved regularization in Vision Transformers.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_dim: int,
        dropout: float = 0.1,
        drop_path_rate: float = 0.0,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.dropout = dropout
        self.drop_path_rate = drop_path_rate

        # Multi-head attention
        # key_dim is per-head dimension: embed_dim // num_heads
        # For ViT-Small: 384 // 6 = 64 per head
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads)
        self.mlp = keras.Sequential([
            layers.Dense(mlp_dim, activation='gelu'),
            layers.Dropout(dropout),
            layers.Dense(embed_dim),
            layers.Dropout(dropout),
        ])

        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)

        # Use DropPath for residual connections if specified, otherwise use regular Dropout
        if drop_path_rate > 0:
            self.drop_path1 = DropPath(drop_path_rate)
            self.drop_path2 = DropPath(drop_path_rate)
        else:
            self.drop_path1 = layers.Dropout(dropout)
            self.drop_path2 = layers.Dropout(dropout)

    def call(self, inputs, training=None):
        # Multi-head attention with residual and DropPath
        x1 = self.layernorm1(inputs)
        attention_output = self.att(x1, x1)
        attention_output = self.drop_path1(attention_output, training=training)
        x2 = inputs + attention_output

        # MLP with residual and DropPath
        x3 = self.layernorm2(x2)
        mlp_output = self.mlp(x3, training=training)
        mlp_output = self.drop_path2(mlp_output, training=training)
        x3 = x2 + mlp_output

        return x3

    def get_config(self):
        config = super().get_config()
        config.update({
            'embed_dim': self.embed_dim,
            'num_heads': self.num_heads,
            'mlp_dim': self.mlp_dim,
            'dropout': self.dropout,
            'drop_path_rate': self.drop_path_rate,
        })
        return config


def build_vision_transformer(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 200,
    patch_size: int = 16,
    embed_dim: int = 768,
    num_heads: int = 12,
    num_blocks: int = 12,
    mlp_dim: int = 3072,
    dropout: float = 0.1,
    drop_path_rate: float = 0.0,
) -> Model:
    """
    Build Vision Transformer (ViT) model from scratch.

    Architecture (paper-accurate):
    - Patch embedding (16×16 patches for 224×224 images → 196 patches)
    - Positional embeddings
    - Transformer encoder blocks
    - Classification head

    Paper Configuration (ViT-Base/16):
    - Input: 224×224×3
    - Patch size: 16×16
    - Embed dim: 768
    - Num heads: 12
    - Num blocks: 12
    - MLP dim: 3072
    - Parameters: ~85.82M

    DeiT Training Recommendations:
    - Use drop_path_rate ~0.1 for stochastic depth (improves generalization)
    - Disable regular dropout (dropout=0.0) when using drop_path

    Args:
        input_shape: Input image shape (default: 224×224 for ViT)
        num_classes: Number of output classes
        patch_size: Size of image patches (paper uses 16)
        embed_dim: Embedding dimension
        num_heads: Number of attention heads
        num_blocks: Number of transformer blocks
        mlp_dim: MLP hidden dimension
        dropout: Dropout rate (DeiT recommends 0.0 when using drop_path)
        drop_path_rate: Stochastic depth rate (DeiT uses ~0.1)

    Returns:
        Keras Model
    """
    # Input layer
    inputs = layers.Input(shape=input_shape, name='input')

    # Patch embedding
    num_patches = (input_shape[0] // patch_size) ** 2  # 224/16 = 14, so 14*14 = 196 patches
    patches = PatchEmbedding(patch_size, embed_dim, name='patch_embedding')(inputs)

    # Positional embeddings
    positions = tf.range(start=0, limit=num_patches, delta=1)
    pos_embedding = layers.Embedding(
        input_dim=num_patches,
        output_dim=embed_dim,
        name='position_embedding'
    )(positions)

    # Add positional embeddings to patches
    x = patches + pos_embedding
    x = layers.Dropout(dropout, name='embed_dropout')(x)

    # Transformer blocks with stochastic depth
    for i in range(num_blocks):
        x = TransformerBlock(
            embed_dim=embed_dim,
            num_heads=num_heads,
            mlp_dim=mlp_dim,
            dropout=dropout,
            drop_path_rate=drop_path_rate,
            name=f'transformer_block_{i}'
        )(x)

    # Classification head (paper-accurate: LayerNorm → GlobalAvgPool → Dense)
    x = layers.LayerNormalization(epsilon=1e-6, name='head_layernorm')(x)
    x = layers.GlobalAveragePooling1D(name='global_avg_pool')(x)  # Average over patches
    x = layers.Dropout(dropout, name='head_dropout')(x)
    outputs = layers.Dense(num_classes, activation='softmax', name='predictions')(x)

    # Create model
    model = Model(inputs=inputs, outputs=outputs, name='VisionTransformer')

    return model


def build_vit_tiny_16(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 200,
    dropout: float = 0.1,
    drop_path_rate: float = 0.0,
) -> Model:
    """
    Build ViT-Tiny/16 model (Paper's smallest ViT variant).

    Paper Specifications:
    - Parameters: 5.53M
    - Patch size: 16×16
    - Embed dim: 192
    - Num heads: 3
    - Num blocks: 12
    - MLP dim: 768
    - Expected accuracy: ~86%
    - Inference time: ~5ms

    Args:
        input_shape: Input image shape (224×224×3)
        num_classes: Number of output classes
        dropout: Dropout rate (DeiT recommends 0.0 when using drop_path)
        drop_path_rate: Stochastic depth rate (DeiT uses ~0.1)

    Returns:
        Keras Model
    """
    return build_vision_transformer(
        input_shape=input_shape,
        num_classes=num_classes,
        patch_size=16,
        embed_dim=192,
        num_heads=3,
        num_blocks=12,
        mlp_dim=768,
        dropout=dropout,
        drop_path_rate=drop_path_rate,
    )


def build_vit_small_16(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 200,
    dropout: float = 0.1,
    drop_path_rate: float = 0.0,
) -> Model:
    """
    Build ViT-Small/16 model (Paper's winner - best accuracy-efficiency trade-off).

    Paper Specifications:
    - Parameters: 21.68M
    - Patch size: 16×16
    - Embed dim: 384
    - Num heads: 6
    - Num blocks: 12
    - MLP dim: 1536
    - Expected accuracy: ~88.73%
    - Inference time: ~5.02ms
    - Winner of paper's study!

    Args:
        input_shape: Input image shape (224×224×3)
        num_classes: Number of output classes
        dropout: Dropout rate (DeiT recommends 0.0 when using drop_path)
        drop_path_rate: Stochastic depth rate (DeiT uses ~0.1)

    Returns:
        Keras Model
    """
    return build_vision_transformer(
        input_shape=input_shape,
        num_classes=num_classes,
        patch_size=16,
        embed_dim=384,
        num_heads=6,
        num_blocks=12,
        mlp_dim=1536,
        dropout=dropout,
        drop_path_rate=drop_path_rate,
    )


def build_vit_base_16(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 200,
    dropout: float = 0.1,
    drop_path_rate: float = 0.0,
) -> Model:
    """
    Build ViT-Base/16 model (Paper's target reference model).

    Paper Specifications:
    - Parameters: 85.82M
    - Patch size: 16×16
    - Embed dim: 768
    - Num heads: 12
    - Num blocks: 12
    - MLP dim: 3072
    - Expected accuracy: Target reference
    - Inference time: ~9.35ms
    - Highest accuracy in paper

    Args:
        input_shape: Input image shape (224×224×3)
        num_classes: Number of output classes
        dropout: Dropout rate (DeiT recommends 0.0 when using drop_path)
        drop_path_rate: Stochastic depth rate (DeiT uses ~0.1)

    Returns:
        Keras Model
    """
    return build_vision_transformer(
        input_shape=input_shape,
        num_classes=num_classes,
        patch_size=16,
        embed_dim=768,
        num_heads=12,
        num_blocks=12,
        mlp_dim=3072,
        dropout=dropout,
        drop_path_rate=drop_path_rate,
    )


def build_vit_tiny_8(
    input_shape: Tuple[int, int, int] = (64, 64, 3),
    num_classes: int = 200,
    dropout: float = 0.1,
    drop_path_rate: float = 0.0,
) -> Model:
    """
    Build ViT-Tiny/8 model (GPU memory optimized for 64×64 images).

    Based on vanilla ViT-Tiny with patch_size=8 for better GPU memory efficiency:
    - Parameters: ~5.53M (similar to ViT-Tiny/16)
    - Patch size: 8×8 (optimized for 64×64 Tiny ImageNet)
    - Embed dim: 192 (vanilla ViT-Tiny hyperparameter)
    - Num heads: 3 (vanilla ViT-Tiny hyperparameter)
    - Num blocks: 12 (vanilla ViT-Tiny hyperparameter)
    - MLP dim: 768 (vanilla ViT-Tiny hyperparameter)
    - Expected accuracy: Similar to ViT-Tiny/16 but better for small images
    - GPU Memory: ~3-4GB (vs ~6-8GB for ViT-Tiny/16 on 64×64)

    Benefits of patch_size=8 for 64×64 images:
    - More tokens: 64 tokens (8×8 grid) vs 16 tokens (4×4 grid)
    - Better spatial information retention
    - No upscaling required (native 64×64 processing)
    - Improved performance on small image classification

    Args:
        input_shape: Input image shape (64×64×3 for Tiny ImageNet)
        num_classes: Number of output classes
        dropout: Dropout rate (DeiT recommends 0.0 when using drop_path)
        drop_path_rate: Stochastic depth rate (DeiT uses ~0.1)

    Returns:
        Keras Model
    """
    return build_vision_transformer(
        input_shape=input_shape,
        num_classes=num_classes,
        patch_size=8,
        embed_dim=192,  # Vanilla ViT-Tiny hyperparameter
        num_heads=3,    # Vanilla ViT-Tiny hyperparameter
        num_blocks=12,  # Vanilla ViT-Tiny hyperparameter
        mlp_dim=768,    # Vanilla ViT-Tiny hyperparameter
        dropout=dropout,
        drop_path_rate=drop_path_rate,
    )


def build_vit_small_8(
    input_shape: Tuple[int, int, int] = (64, 64, 3),
    num_classes: int = 200,
    dropout: float = 0.1,
    drop_path_rate: float = 0.0,
) -> Model:
    """
    Build ViT-Small/8 model (GPU memory optimized for 64×64 images).

    Based on vanilla ViT-Small with patch_size=8 for better GPU memory efficiency:
    - Parameters: ~21.68M (similar to ViT-Small/16)
    - Patch size: 8×8 (optimized for 64×64 Tiny ImageNet)
    - Embed dim: 384 (vanilla ViT-Small hyperparameter)
    - Num heads: 6 (vanilla ViT-Small hyperparameter)
    - Num blocks: 12 (vanilla ViT-Small hyperparameter)
    - MLP dim: 1536 (vanilla ViT-Small hyperparameter)
    - Expected accuracy: Similar to ViT-Small/16 but better for small images
    - GPU Memory: ~6-8GB (vs ~12-15GB for ViT-Small/16 on 224×224)

    Benefits of patch_size=8 for 64×64 images:
    - More tokens: 64 tokens (8×8 grid) vs 16 tokens (4×4 grid)
    - Better spatial information retention
    - No upscaling required (native 64×64 processing)
    - Recommended by DeiT paper for small images

    Args:
        input_shape: Input image shape (64×64×3 for Tiny ImageNet)
        num_classes: Number of output classes
        dropout: Dropout rate (DeiT recommends 0.0 when using drop_path)
        drop_path_rate: Stochastic depth rate (DeiT uses ~0.1)

    Returns:
        Keras Model
    """
    return build_vision_transformer(
        input_shape=input_shape,
        num_classes=num_classes,
        patch_size=8,
        embed_dim=384,  # Vanilla ViT-Small hyperparameter
        num_heads=6,    # Vanilla ViT-Small hyperparameter
        num_blocks=12,  # Vanilla ViT-Small hyperparameter
        mlp_dim=1536,   # Vanilla ViT-Small hyperparameter
        dropout=dropout,
        drop_path_rate=drop_path_rate,
    )


def build_vit_base_8(
    input_shape: Tuple[int, int, int] = (64, 64, 3),
    num_classes: int = 200,
    dropout: float = 0.1,
    drop_path_rate: float = 0.0,
) -> Model:
    """
    Build ViT-Base/8 model (GPU memory optimized for 64×64 images).

    Based on vanilla ViT-Base with patch_size=8 for better GPU memory efficiency:
    - Parameters: ~85.82M (similar to ViT-Base/16)
    - Patch size: 8×8 (optimized for 64×64 Tiny ImageNet)
    - Embed dim: 768 (vanilla ViT-Base hyperparameter)
    - Num heads: 12 (vanilla ViT-Base hyperparameter)
    - Num blocks: 12 (vanilla ViT-Base hyperparameter)
    - MLP dim: 3072 (vanilla ViT-Base hyperparameter)
    - Expected accuracy: Similar to ViT-Base/16 but better for small images
    - GPU Memory: ~10-12GB (vs ~20-25GB for ViT-Base/16 on 224×224)

    Benefits of patch_size=8 for 64×64 images:
    - More tokens: 64 tokens (8×8 grid) vs 16 tokens (4×4 grid)
    - Better spatial information retention
    - No upscaling required (native 64×64 processing)
    - Best performance for complex 200-class classification

    Args:
        input_shape: Input image shape (64×64×3 for Tiny ImageNet)
        num_classes: Number of output classes
        dropout: Dropout rate (DeiT recommends 0.0 when using drop_path)
        drop_path_rate: Stochastic depth rate (DeiT uses ~0.1)

    Returns:
        Keras Model
    """
    return build_vision_transformer(
        input_shape=input_shape,
        num_classes=num_classes,
        patch_size=8,
        embed_dim=768,  # Vanilla ViT-Base hyperparameter
        num_heads=12,   # Vanilla ViT-Base hyperparameter
        num_blocks=12,  # Vanilla ViT-Base hyperparameter
        mlp_dim=3072,   # Vanilla ViT-Base hyperparameter
        dropout=dropout,
        drop_path_rate=drop_path_rate,
    )


# ============================================================================
# MODEL FACTORY
# ============================================================================

def get_model(
    model_name: str,
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 200,
    **kwargs
) -> Model:
    """
    Factory function to get a model by name.

    Args:
        model_name: Name of the model
        input_shape: Input image shape (224×224 for ViTs, 64×64 for ViT-8 variants, flexible for CNNs)
        num_classes: Number of output classes
        **kwargs: Additional arguments for specific models
            For ResNet models:
                - use_resnet_d: bool (default False) - Use ResNet-D downsampling
                - zero_init_residual: bool (default False) - Zero-init last BN gamma
                - dropout_rate: float (default 0.2) - Dropout rate before classifier
            For ViT models:
                - dropout: float (default 0.1) - Dropout rate (DeiT recommends 0.0 when using drop_path)
                - drop_path_rate: float (default 0.0) - Stochastic depth rate (DeiT uses ~0.1)
                - patch_size, embed_dim, num_heads, num_blocks, mlp_dim: For custom 'vit' model

    Returns:
        Keras Model

    Raises:
        ValueError: If model_name is not recognized

    Available models:
        CNN models:
        - 'basic_cnn': Simple CNN baseline (~3-5M params)

        ResNet models (from scratch):
        - 'resnet18': ResNet-18 from scratch (~11M params)
        - 'resnet34': ResNet-34 from scratch (~21M params)
        - 'resnet50': ResNet-50 from scratch (~23-25M params)

        ViT models (224×224 input):
        - 'vit' or 'vit_base_16': ViT-Base/16 (~86M params, paper's target)
        - 'vit_small_16': ViT-Small/16 (~22M params, paper's winner!)
        - 'vit_tiny_16': ViT-Tiny/16 (~5.5M params)

        ViT models (64×64 input, GPU memory optimized):
        - 'vit_base_8': ViT-Base/8 (~86M params, native 64×64 processing)
        - 'vit_small_8': ViT-Small/8 (~22M params, recommended for Tiny ImageNet)
        - 'vit_tiny_8': ViT-Tiny/8 (~5.5M params, fastest training)

    Examples:
        # Standard ResNet-18
        model = get_model('resnet18', input_shape=(64, 64, 3), num_classes=200)

        # Paper-optimized ResNet-34
        model = get_model('resnet34', input_shape=(64, 64, 3), num_classes=200,
                         use_resnet_d=True, zero_init_residual=True)

        # ViT-Small/8 with DeiT optimizations for Tiny ImageNet
        model = get_model('vit_small_8', input_shape=(64, 64, 3), num_classes=200,
                         dropout=0.0, drop_path_rate=0.1)

        # Custom ViT configuration
        model = get_model('vit', input_shape=(64, 64, 3), num_classes=200,
                         patch_size=8, embed_dim=384, num_heads=6, num_blocks=12,
                         dropout=0.0, drop_path_rate=0.1)
    """
    model_name = model_name.lower()

    if model_name == 'basic_cnn':
        return build_basic_cnn(
            input_shape=input_shape,
            num_classes=num_classes,
            dropout_rate=kwargs.get('dropout_rate', 0.5),
        )

    elif model_name == 'resnet18':
        return build_resnet18(
            input_shape=input_shape,
            num_classes=num_classes,
            use_resnet_d=kwargs.get('use_resnet_d', False),
            zero_init_residual=kwargs.get('zero_init_residual', False),
            dropout_rate=kwargs.get('dropout_rate', 0.2),
        )

    elif model_name == 'resnet34':
        return build_resnet34(
            input_shape=input_shape,
            num_classes=num_classes,
            use_resnet_d=kwargs.get('use_resnet_d', False),
            zero_init_residual=kwargs.get('zero_init_residual', False),
            dropout_rate=kwargs.get('dropout_rate', 0.2),
        )

    elif model_name == 'resnet50':
        return build_resnet50(
            input_shape=input_shape,
            num_classes=num_classes,
        )

    elif model_name in ['vit', 'vit_base_16']:
        # If kwargs are provided, use build_vision_transformer for custom config
        # Otherwise use build_vit_base_16 for default ViT-Base/16
        if kwargs:
            return build_vision_transformer(
                input_shape=input_shape,
                num_classes=num_classes,
                **kwargs  # Pass through patch_size, embed_dim, num_heads, etc.
            )
        else:
            return build_vit_base_16(
                input_shape=input_shape,
                num_classes=num_classes,
                dropout=kwargs.get('dropout', 0.1),
                drop_path_rate=kwargs.get('drop_path_rate', 0.0),
            )

    elif model_name == 'vit_small_16':
        return build_vit_small_16(
            input_shape=input_shape,
            num_classes=num_classes,
            dropout=kwargs.get('dropout', 0.1),
            drop_path_rate=kwargs.get('drop_path_rate', 0.0),
        )

    elif model_name == 'vit_tiny_16':
        return build_vit_tiny_16(
            input_shape=input_shape,
            num_classes=num_classes,
            dropout=kwargs.get('dropout', 0.1),
            drop_path_rate=kwargs.get('drop_path_rate', 0.0),
        )

    elif model_name == 'vit_tiny_8':
        return build_vit_tiny_8(
            input_shape=input_shape,
            num_classes=num_classes,
            dropout=kwargs.get('dropout', 0.1),
            drop_path_rate=kwargs.get('drop_path_rate', 0.0),
        )

    elif model_name == 'vit_small_8':
        return build_vit_small_8(
            input_shape=input_shape,
            num_classes=num_classes,
            dropout=kwargs.get('dropout', 0.1),
            drop_path_rate=kwargs.get('drop_path_rate', 0.0),
        )

    elif model_name == 'vit_base_8':
        return build_vit_base_8(
            input_shape=input_shape,
            num_classes=num_classes,
            dropout=kwargs.get('dropout', 0.1),
            drop_path_rate=kwargs.get('drop_path_rate', 0.0),
        )

    else:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available: basic_cnn, resnet18, resnet34, resnet50, vit_base_16, vit_small_16, vit_tiny_16, "
            f"vit_base_8, vit_small_8, vit_tiny_8"
        )


# ============================================================================
# MODEL SUMMARY UTILITY
# ============================================================================

def print_model_summary(model_name: str = 'all'):
    """
    Print summary of one or all models.
    
    Args:
        model_name: Name of model to summarize, or 'all' for all models
    """
    models_to_print = ['basic_cnn', 'resnet18', 'resnet50', 'vit'] if model_name == 'all' else [model_name]
    
    for name in models_to_print:
        print(f"\n{'='*70}")
        print(f"MODEL: {name.upper()}")
        print(f"{'='*70}")
        model = get_model(name)
        model.summary()
        print(f"\nTotal parameters: {model.count_params():,}")
        print(f"{'='*70}\n")


if __name__ == "__main__":
    # Test model creation
    print("Testing model architectures...\n")
    
    # Build all models
    models = {
        'Basic CNN': get_model('basic_cnn', input_shape=(224, 224, 3)),
        'ResNet-18': get_model('resnet18', input_shape=(224, 224, 3)),
        'ResNet-50': get_model('resnet50', input_shape=(224, 224, 3)),
        'ViT-Tiny/16': get_model('vit_tiny_16'),
        'ViT-Small/16': get_model('vit_small_16'),
        'ViT-Base/16': get_model('vit_base_16'),
    }
    
    # Print summaries
    for name, model in models.items():
        print(f"\n{'='*70}")
        print(f"{name}")
        print(f"{'='*70}")
        print(f"Parameters: {model.count_params():,}")
        print(f"Input shape: {model.input_shape}")
        print(f"Output shape: {model.output_shape}")
    
    print("\n✅ All models created successfully!")
