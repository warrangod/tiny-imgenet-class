# Data Preprocessing Strategy

**Project:** Tiny ImageNet Classification
**Strategy:** EDA-Driven Preprocessing with 20x Data Augmentation

---

## Executive Summary

Based on comprehensive Exploratory Data Analysis (EDA), we implemented a preprocessing strategy that augments the training dataset from **500 samples/class to 10,000 samples/class** (20x multiplier). This addresses the primary challenge of limited training data while leveraging insights about dataset balance, image properties, and quality.

**Key Metrics:**
- Original training data: 100,000 images
- Augmented training data: 2,000,000 images
- Samples per class: 500 → 10,000
- Validation data: 10,000 images (no augmentation)

---

## EDA Insights → Preprocessing Decisions

### 1. Limited Data (500 samples/class)

**EDA Finding:**
- Only 500 training samples per class
- Insufficient for deep learning models to generalize well
- High risk of overfitting

**Decision:**
✅ **Augment to 10,000 samples/class (20x multiplier)**

**Rationale:**
- Each original image is seen 20 times with different random augmentations
- Increases effective dataset size without collecting new data
- Acts as strong regularization
- Proven effective for small datasets in computer vision

**Implementation:**
```python
augmentation_config = {
    'augmentation_multiplier': 20,  # 500 * 20 = 10,000
    ...
}
```

---

### 2. Perfectly Balanced Dataset

**EDA Finding:**
- Every class has exactly 500 training samples and 50 validation samples
- Zero class imbalance (std = 0.00)

**Decision:**
✅ **No class weighting needed**

**Rationale:**
- Standard categorical cross-entropy loss will work optimally
- No need for specialized sampling or loss weighting
- Simplifies training pipeline

---

### 3. Small Image Size (64×64)

**EDA Finding:**
- All images are uniformly 64×64×3 (RGB)
- Much smaller than typical ImageNet (224×224)
- Limited spatial information available

**Decision:**
✅ **No random cropping**
✅ **Preserve full 64×64 size**

**Rationale:**
- Random cropping would discard valuable spatial information
- 64×64 is already small; further reduction would hurt performance
- Model architecture must be adapted for small input size

**Implications for Model Design:**
- Use shallow networks or adapt deep networks for small images
- Avoid too many pooling/stride layers (max 3-4 downsampling operations)
- Consider architectures designed for CIFAR-10 (32×32) as reference

---

### 4. Grayscale Images (1.4%)

**EDA Finding:**
- 98.6% RGB images, 1.4% grayscale images
- Inconsistent channel count

**Decision:**
✅ **Convert all grayscale to RGB**

**Rationale:**
- Ensures consistent 3-channel input
- Minimal overhead (only 1.4% of images)
- Prevents model architecture complexity

**Implementation:**
```python
if len(img_array.shape) == 2:
    image = np.stack([image] * 3, axis=-1)  # Replicate to 3 channels
```

---

### 5. Pixel Distribution

**EDA Finding:**
- Mean RGB: [123.3, 115.7, 104.4] (0-255 scale)
- Std RGB: [69.5, 67.9, 71.1]
- Similar to ImageNet distribution

**Decision:**
✅ **Use ImageNet normalization statistics**

**Rationale:**
- Our pixel distribution is close to ImageNet
- Enables better transfer of architectural insights from ImageNet
- Standard mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225]

**Implementation:**
```python
# Normalize to [0, 1]
image = image / 255.0

# Standardize
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]
image = (image - mean) / std
```

---

### 6. Data Quality

**EDA Finding:**
- Only 0.6% very dark images (mean < 30)
- Only 0.1% very bright images (mean > 225)
- No low-variance images
- Excellent overall quality

**Decision:**
✅ **No special quality handling needed**
✅ **Standard augmentations sufficient**

**Rationale:**
- Dataset is already clean
- No need for outlier removal or special preprocessing
- Focus on augmentation for robustness

---

## Preprocessing Pipeline

### For All Images (Train & Validation)

1. **Resize Check**
   - Ensure image is 64×64
   - In practice, all images already this size per EDA

2. **Grayscale Conversion**
   - Convert 1-channel to 3-channel RGB
   - Affects 1.4% of images

3. **Normalization**
   - Scale pixel values from [0, 255] to [0, 1]
   - Formula: `pixel / 255.0`

4. **Standardization**
   - Apply ImageNet mean/std normalization
   - Mean: `[0.485, 0.456, 0.406]`
   - Std: `[0.229, 0.224, 0.225]`

### Additional for Training Only

5. **Random Augmentations** (applied in this order):

   a. **Random Horizontal Flip** (probability: 0.5)
      - Natural for most object categories
      - Doubles effective dataset size

   b. **Random Vertical Flip** (probability: 0.5)
      - Increases augmentation diversity
      - Useful for objects without clear orientation

   c. **Random Rotation** (±20 degrees)
      - Helps with rotation invariance
      - Range chosen to avoid extreme distortions

   d. **Random Brightness** (±10%)
      - Handles lighting variations
      - Range: `[0.9, 1.1] × original`

   e. **Random Contrast** (0.9-1.1)
      - Handles exposure variations
      - Multiplier range: `[0.9, 1.1]`

   f. **Random Saturation** (0.9-1.1)
      - Handles color intensity variations
      - Multiplier range: `[0.9, 1.1]`

6. **Dataset Repetition**
   - Repeat dataset 20× with different augmentations
   - Each original image appears 20 times with random transforms
   - Total: 100,000 × 20 = 2,000,000 training samples

---

## Augmentation Configuration

```python
augmentation_config = {
    'horizontal_flip': True,
    'vertical_flip': True,
    'rotation_degrees': 20,
    'brightness_delta': 0.1,
    'contrast_range': (0.9, 1.1),
    'saturation_range': (0.9, 1.1),
    'augmentation_multiplier': 20,  # 500 → 10,000 samples/class
}
```

---

## Dataset Statistics

### Original Dataset
- Training samples: 100,000
- Validation samples: 10,000
- Classes: 200
- Samples per class (train): 500
- Samples per class (val): 50

### Augmented Dataset
- Training samples: 2,000,000
- Validation samples: 10,000 (unchanged)
- Classes: 200
- Samples per class (train): 10,000
- Samples per class (val): 50

### Training Configuration
- Batch size: 32
- Steps per epoch: 62,500
- Each epoch sees all 2M augmented samples
- Each original image seen 20× per epoch with different augmentations

---

## Expected Benefits

### 1. Reduced Overfitting
- **Problem:** 500 samples/class is insufficient for deep networks
- **Solution:** 20x augmentation provides 10,000 diverse samples/class
- **Mechanism:** Augmentation acts as implicit regularization

### 2. Improved Generalization
- **Problem:** Model might memorize training samples
- **Solution:** Each image appears with different transformations
- **Mechanism:** Forces model to learn robust, transformation-invariant features

### 3. Better Robustness
- **Problem:** Real-world images have variations (rotation, lighting, etc.)
- **Solution:** Training on augmented data exposes model to variations
- **Mechanism:** Model learns invariance to common transformations

### 4. Reduced Validation Gap
- **Problem:** Large gap between train and validation performance
- **Solution:** Augmented training data closer to real-world distribution
- **Expected:** Smaller train-val performance gap

---

## Implementation Details

### Dataset Creation
```python
from src.data.tfrecord_creator import TinyImageNetTFDataset

# Initialize with augmentation
tf_creator = TinyImageNetTFDataset(
    data_dir="./data",
    batch_size=32,
    cache=True,
    augmentation_config={
        'augmentation_multiplier': 20,
        'horizontal_flip': True,
        'vertical_flip': True,
        'rotation_degrees': 20,
        'brightness_delta': 0.1,
        'contrast_range': (0.9, 1.1),
        'saturation_range': (0.9, 1.1),
    }
)

# Create datasets
train_ds, val_ds = tf_creator.create_datasets()
```

### Key Features
- **Caching:** Original images cached before augmentation for efficiency
- **Shuffle:** Large buffer size (50,000) for better randomization
- **Parallel Processing:** Uses `tf.data.AUTOTUNE` for optimal performance
- **Prefetching:** Overlaps data loading with model training

---

## Validation & Testing

### Preprocessing Validation
See `notebooks/03_preprocessing_strategy.ipynb` for:
- Visualization of augmentation effects
- Comparison of original vs augmented images
- Validation of preprocessing correctness
- Statistics of preprocessed data

### Sanity Checks
✅ Image shape: `(batch_size, 64, 64, 3)`
✅ Value range: Approximately `[-2.5, 2.5]` (standardized)
✅ Mean: Close to 0
✅ Std: Close to 1
✅ Labels: Range `[0, 199]`
✅ No data leakage: Validation uses original samples without augmentation

---

## Comparison with Common Practices

| Aspect | Our Approach | Common Practice | Rationale |
|--------|--------------|-----------------|-----------|
| **Augmentation Multiplier** | 20x | 1x (augment on-the-fly) | Explicit control over dataset size |
| **Random Crop** | ❌ No | ✅ Yes (for 224×224) | Images already small (64×64) |
| **Vertical Flip** | ✅ Yes | ❌ No (for ImageNet) | Increases diversity for small dataset |
| **Normalization** | ImageNet stats | ImageNet stats | Standard practice, our distribution similar |
| **Random Erasing** | ❌ No (1st training) | ⚠️ Optional | Keeping simple for baseline |

---

## Limitations & Future Improvements

### Current Limitations
1. **Fixed Augmentation:** Augmentations are pre-defined, not learned
2. **No Advanced Techniques:** MixUp, CutMix, AutoAugment not used yet
3. **Single Strategy:** Using same augmentation for all classes

### Potential Improvements
1. **AutoAugment:** Learn optimal augmentation policies
2. **MixUp/CutMix:** Mix images and labels for better regularization
3. **Class-Specific Augmentation:** Different augmentation per class type
4. **Test-Time Augmentation:** Ensemble predictions on augmented test images
5. **Adaptive Augmentation:** Adjust augmentation strength based on training progress

---

## References & Justification

### EDA Document
- Full analysis: `notebooks/02_eda.ipynb`
- Key findings documented and referenced throughout

### Preprocessing Code
- Implementation: `src/data/tfrecord_creator.py`
- Visualization: `notebooks/03_preprocessing_strategy.ipynb`
- Configuration saved: `data/processed/tf_dataset_info.txt`

### Design Decisions
All preprocessing decisions are:
1. ✅ Based on quantitative EDA findings
2. ✅ Documented with clear rationale
3. ✅ Implemented with configurable parameters
4. ✅ Validated through visualization and statistics

---

## Summary

Our preprocessing strategy transforms **500 samples/class into 10,000 diverse samples/class** through intelligent augmentation, directly addressing the primary challenge identified in EDA: **limited training data**.

**Key Strengths:**
- Data-driven decisions based on EDA
- Strong augmentation without losing spatial information
- Balanced approach: aggressive augmentation + standard normalization
- Fully documented and reproducible

**Ready for Training:**
- ✅ Preprocessing pipeline implemented
- ✅ Augmentation strategy validated
- ✅ Dataset statistics documented
- 🔄 Next: Model architecture design and training

---

*This preprocessing strategy is designed to maximize model performance given the constraints of the Tiny ImageNet dataset, with all decisions traceable to specific EDA insights.*
