# Quick Reference: All 4 Models

## Model Overview

| # | Model | Parameters | Description |
|---|-------|------------|-------------|
| 1 | **Basic CNN** | ~5M | Simple 4-block CNN baseline |
| 2 | **ResNet18** | ~11M | Lighter ResNet with basic blocks |
| 3 | **ResNet50** | ~23M | Deep ResNet with bottleneck blocks |
| 4 | **ViT** | ~8M | Vision Transformer |

---

## Quick Commands

### Train All Models
```bash
docker exec -it tiny-imagenet-dev bash
cd /app
python src/training/train.py
```

### Train Specific Models
```bash
# ResNet18 only
python src/training/train.py --models resnet18

# ResNet18 and ResNet50
python src/training/train.py --models resnet18 resnet50

# Basic CNN and ResNet18
python src/training/train.py --models basic_cnn resnet18
```

### Skip Already Trained
```bash
python src/training/train.py --skip-trained
```

---

## Model Selection Guide

### Choose **Basic CNN** if:
- ✅ Need fast baseline
- ✅ Limited GPU resources
- ✅ Quick experimentation
- ⏱️ Training time: ~5-8 hours

### Choose **ResNet18** if:
- ✅ **RECOMMENDED for Tiny ImageNet** 🌟
- ✅ Good accuracy-speed balance
- ✅ 64×64 images (sweet spot)
- ✅ Limited training time
- ⏱️ Training time: ~8-12 hours

### Choose **ResNet50** if:
- ✅ Need maximum accuracy
- ✅ Have GPU resources
- ✅ Can wait longer
- ⏱️ Training time: ~15-20 hours

### Choose **ViT** if:
- ✅ Research/experimental
- ✅ Transformer architecture interest
- ✅ Future scaling plans
- ⏱️ Training time: ~10-15 hours

---

## Training Configuration

| Model | Batch Size | Learning Rate | Early Stop Patience |
|-------|------------|---------------|---------------------|
| Basic CNN | 64 | 0.001 | 20 |
| ResNet18 | 64 | 0.001 | 15 |
| ResNet50 | 32 | 0.0005 | 15 |
| ViT | 32 | 0.0001 | 20 |

---

## Expected Results

Based on similar Tiny ImageNet implementations:

| Model | Expected Accuracy | Top-5 Accuracy |
|-------|------------------|----------------|
| Basic CNN | 55-60% | 80-85% |
| ResNet18 | **60-65%** | **84-88%** |
| ResNet50 | 63-68% | 87-91% |
| ViT | 60-65% | 84-88% |

**ResNet18 often provides the best value for Tiny ImageNet!**

---

## Test Model Creation

```python
# In Python or Jupyter
from src.models.model_architectures import get_model

# Get ResNet18
model = get_model('resnet18')
print(f"Parameters: {model.count_params():,}")
model.summary()
```

---

## Files Modified

- ✅ `src/models/model_architectures.py` - Added ResNet18
- ✅ `configs/training_config.yaml` - Added ResNet18 config
- ✅ `src/training/train_utils.py` - Added ResNet18 training config
- ✅ `src/training/train.py` - Updated default models list
- ✅ `RESNET18_ADDED.md` - Complete documentation

---

## Recommendation

**For Tiny ImageNet (64×64, 200 classes):**

1. **Start with ResNet18** - Best balance
2. Compare with ResNet50 if time permits
3. Use Basic CNN for quick baselines
4. Try ViT for research/learning

**Fastest path to good results:**
```bash
python src/training/train.py --models resnet18
```

---

*Last updated: After adding ResNet18 architecture*
