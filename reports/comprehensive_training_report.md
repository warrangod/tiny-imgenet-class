# Comprehensive Training Report

**Generated**: 2025-10-11 05:33:08
**Total Experiments**: 4

## 📊 Model Comparison Summary

| Experiment | Model | Classes | Params (M) | Val Acc | Top-5 Acc | Training Time | Inference (ms) |
|------------|-------|---------|------------|---------|-----------|---------------|----------------|
| exp_full_resnet34_200classes_augment | resnet34 | 200 | 21.4 | 54.39% | 76.06% | 3h 52m | 77.08 |
| exp_full_resnet18_200classes_augment | resnet18 | 200 | 11.3 | 52.02% | 74.38% | 3h 54m | 63.72 |
| exp_full_resnet18_200classes_optimized | resnet18 | 200 | 11.3 | 48.34% | 72.06% | 1h 13m | 63.08 |
| exp_vit_small8_200classes_deit | vit | 200 | 21.4 | 30.44% | 50.42% | 3h 45m | 75.31 |

## 📝 Detailed Experiment Reports

### 1. exp_full_resnet18_200classes_optimized

**Timestamp**: 20251008-235238
**Path**: `results/exp_full_resnet18_200classes_optimized/20251008-235238`
**Description**: Full training on 200 classes with ALL paper optimizations - ResNet-D + Zero-init + Native 64×64 + Cosine LR

#### Model Architecture

- **Model**: resnet18
- **Classes**: 200
- **Parameters**: 11,290,248
- **Optimizations**: ResNet-D downsampling, Zero-init residual, Dropout: 0.2

#### Training Configuration

- **Optimizer**: sgd
- **Learning Rate**: 0.05
- **Batch Size**: 128
- **Epochs**: 300 (trained: 248)
- **Weight Decay**: 0.0001
- **LR Schedule**: cosine

#### Performance Metrics

- **Val Loss**: 3.3606
- **Val Accuracy**: 48.34%
- **Val Top-5 Accuracy**: 72.06%
- **Mean Class Accuracy**: 48.35%
- **Best Class Accuracy**: 88.00%
- **Worst Class Accuracy**: 12.00%

#### Timing

- **Training Duration**: 1h 13m
  - Total: 1.22 hours
  - Per Epoch: 0.3 minutes
- **Inference Time (mean)**: 63.08 ms
- **Inference Time (median)**: 62.54 ms
- **Time per Image**: 0.493 ms

---

### 2. exp_full_resnet18_200classes_augment

**Timestamp**: 20251009-043617
**Path**: `results/exp_full_resnet18_200classes_augment/20251009-043617`
**Description**: Full training on 200 classes 3time Augmentataion - ResNet-D + Zero-init + Native 64×64 + Cosine LR

#### Model Architecture

- **Model**: resnet18
- **Classes**: 200
- **Parameters**: 11,290,248
- **Optimizations**: ResNet-D downsampling, Zero-init residual, Dropout: 0.2

#### Training Configuration

- **Optimizer**: sgd
- **Learning Rate**: 0.05
- **Batch Size**: 128
- **Epochs**: 300 (trained: 277)
- **Weight Decay**: 0.0001
- **LR Schedule**: cosine

#### Performance Metrics

- **Val Loss**: 3.4666
- **Val Accuracy**: 52.02%
- **Val Top-5 Accuracy**: 74.38%
- **Mean Class Accuracy**: 52.01%
- **Best Class Accuracy**: 90.00%
- **Worst Class Accuracy**: 8.00%

#### Timing

- **Training Duration**: 3h 54m
  - Total: 3.92 hours
  - Per Epoch: 0.8 minutes
- **Inference Time (mean)**: 63.72 ms
- **Inference Time (median)**: 63.37 ms
- **Time per Image**: 0.498 ms

---

### 3. exp_vit_small8_200classes_deit

**Timestamp**: 20251009-160353
**Path**: `results/exp_vit_small8_200classes_deit/20251009-160353`
**Description**: ViT-Small/8 with DeiT training recipe - Native 64×64 + Patch 8 + AdamW + Cosine LR + Warmup + DropPath Augmentataionx3

#### Model Architecture

- **Model**: vit
- **Classes**: 200
- **Parameters**: 21,445,448

#### Training Configuration

- **Optimizer**: adamw
- **Learning Rate**: 0.0005
- **Batch Size**: 128
- **Epochs**: 300 (trained: 111)
- **Weight Decay**: 0.05
- **LR Schedule**: cosine

#### Performance Metrics

- **Val Loss**: 3.6119
- **Val Accuracy**: 30.44%
- **Val Top-5 Accuracy**: 50.42%
- **Mean Class Accuracy**: 30.46%
- **Best Class Accuracy**: 82.00%
- **Worst Class Accuracy**: 2.00%

#### Timing

- **Training Duration**: 3h 45m
  - Total: 3.77 hours
  - Per Epoch: 2.0 minutes
- **Inference Time (mean)**: 75.31 ms
- **Inference Time (median)**: 74.71 ms
- **Time per Image**: 0.588 ms

---

### 4. exp_full_resnet34_200classes_augment

**Timestamp**: 20251010-000935
**Path**: `results/exp_full_resnet34_200classes_augment/20251010-000935`
**Description**: Full training on 200 classes - ResNet-34 with ResNet-D + Zero-init + 3x Augmentation + Cosine LR

#### Model Architecture

- **Model**: resnet34
- **Classes**: 200
- **Parameters**: 21,409,544
- **Optimizations**: ResNet-D downsampling, Zero-init residual, Dropout: 0.2

#### Training Configuration

- **Optimizer**: sgd
- **Learning Rate**: 0.05
- **Batch Size**: 128
- **Epochs**: 250 (trained: 161)
- **Weight Decay**: 0.0001
- **LR Schedule**: cosine

#### Performance Metrics

- **Val Loss**: 3.2715
- **Val Accuracy**: 54.39%
- **Val Top-5 Accuracy**: 76.06%
- **Mean Class Accuracy**: 54.40%
- **Best Class Accuracy**: 90.00%
- **Worst Class Accuracy**: 16.00%

#### Timing

- **Training Duration**: 3h 52m
  - Total: 3.88 hours
  - Per Epoch: 1.4 minutes
- **Inference Time (mean)**: 77.08 ms
- **Inference Time (median)**: 76.52 ms
- **Time per Image**: 0.602 ms

---

## 📈 Statistics Summary

- **Total Training Time**: 12.8 hours
- **Total Model Parameters**: 65.4M (across all experiments)
- **Best Accuracy**: 54.39%
- **Average Accuracy**: 46.30%
- **Accuracy Range**: 30.44% - 54.39%

## 🏆 Best Model

**Experiment**: exp_full_resnet34_200classes_augment
**Model**: resnet34
**Accuracy**: 54.39%
**Parameters**: 21.4M
**Training Time**: 3h 52m
