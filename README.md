# Weld Defect Detection using Deep Learning

Implementation of **"Automated Categorization of Multiclass Welding Defects Using X-ray Image Augmentation and CNN"** (Say et al., *Sensors* 2023).

> **92% accuracy** on 6-class weld defect classification from X-ray images using a custom 5-layer CNN.

---

## Classes
| Label | Defect |
|-------|--------|
| C | Cavity |
| CR | Cracks |
| I | Inclusion (slag) |
| LOF | Lack of Fusion |
| ND | Normal (no defect) |
| SD | Shape Defects |

## Architecture
```
Input (128×128 grayscale)
→ Conv2D(32, 5×5) + ReLU + MaxPool
→ Conv2D(64, 3×3) + ReLU + MaxPool
→ Conv2D(128, 3×3) + ReLU + MaxPool
→ Conv2D(128, 3×3) + ReLU + MaxPool
→ Conv2D(256, 3×3) + ReLU + MaxPool
→ Dropout(0.5)
→ Dense(512) → Dense(6, softmax)
```

## Dataset
- **GDXray** — [Download here](https://domingomery.ing.puc.cl/material/gdxray/)
- 4,479 X-ray images across 6 defect classes
- Split: 80% train / 20% test

## Setup
```bash
git clone https://github.com/bharath738/weld-defect-detection
cd weld-defect-detection
pip install -r requirements.txt
```

## Usage
```bash
# 1. Prepare dataset
python src/dataset.py

# 2. Train
python main.py --mode train

# 3. Evaluate
python main.py --mode evaluate

# 4. Predict single image
python main.py --mode predict --image path/to/xray.png
```

## Results
| Model | Accuracy |
|-------|----------|
| AlexNet | ~70.7% (F1) |
| LeNet | 85% |
| Random Forest | 86% |
| InceptionV3 | 88.58% |
| **CNN (ours)** | **92%** |

## Augmentation
- Random rotation ±40°
- Shear 20%, Zoom 20%
- Brightness range [0.5, 1.5]
- Horizontal flip

## Reference
```
Say, D.; Zidi, S.; Qaisar, S.M.; Krichen, M.
Automated Categorization of Multiclass Welding Defects Using the X-ray Image
Augmentation and Convolutional Neural Network.
Sensors 2023, 23, 6422. https://doi.org/10.3390/s23146422
```
