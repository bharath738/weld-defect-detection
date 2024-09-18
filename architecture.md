# Model Architecture & Design Decisions

## CNN Architecture

Based on Say et al. (Sensors 2023, 23, 6422).

### Layer Summary

| Layer | Output Shape | Params |
|-------|-------------|--------|
| Conv2D(32, 5×5) | (124,124,32) | 2,432 |
| MaxPool(2×2) | (62,62,32) | 0 |
| Conv2D(64, 3×3) | (60,60,64) | 18,496 |
| MaxPool(2×2) | (30,30,64) | 0 |
| Conv2D(128, 3×3) | (28,28,128) | 73,856 |
| MaxPool(2×2) | (14,14,128) | 0 |
| Conv2D(128, 3×3) | (12,12,128) | 147,584 |
| MaxPool(2×2) | (6,6,128) | 0 |
| Conv2D(256, 3×3) | (4,4,256) | 295,168 |
| MaxPool(2×2) | (2,2,256) | 0 |
| Dropout(0.5) | (2,2,256) | 0 |
| Flatten | (1024,) | 0 |
| Dense(512) | (512,) | 524,800 |
| Dense(6, softmax) | (6,) | 3,078 |

**Total params: ~1.06M**

## Training Config
- Optimizer: Adam (lr=0.001)
- Loss: Categorical Cross-Entropy
- Epochs: 100, Batch: 32
- Best weights saved via ModelCheckpoint

## Data Augmentation
| Transform | Value |
|-----------|-------|
| Rotation | ±40° |
| Shear | 20% |
| Zoom | 20% |
| Brightness | [0.5, 1.5] |
| Flip | Horizontal only |

## Evaluation Metrics (Test set, n=867)

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| Cavity | 0.97 | 0.79 | 0.87 |
| Cracks | 0.99 | 0.93 | 0.96 |
| Inclusion | 0.85 | 0.87 | 0.86 |
| LOF | 0.89 | 0.93 | 0.91 |
| Normal | 0.99 | 0.99 | 0.99 |
| Shape | 0.87 | 0.97 | 0.91 |
| **Avg** | **0.93** | **0.91** | **0.92** |
