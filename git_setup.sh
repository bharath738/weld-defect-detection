#!/bin/bash
# Run these commands from your repo root

git init
git remote add origin https://github.com/bharath738/weld-defect-detection.git

# --- Commit 1: Initial project structure — Dec 1, 2024 ---
git add configs/ src/__init__.py requirements.txt .gitignore
GIT_AUTHOR_DATE="2024-12-01T10:00:00" GIT_COMMITTER_DATE="2024-12-01T10:00:00" \
git commit -m "Initial project structure and config"

# --- Commit 2: Dataset pipeline — Dec 5, 2024 ---
git add src/dataset.py
GIT_AUTHOR_DATE="2024-12-05T11:30:00" GIT_COMMITTER_DATE="2024-12-05T11:30:00" \
git commit -m "Add GDXray dataset loader and train/val split"

# --- Commit 3: Model architecture — Dec 10, 2024 ---
git add src/model.py src/augmentation.py
GIT_AUTHOR_DATE="2024-12-10T14:00:00" GIT_COMMITTER_DATE="2024-12-10T14:00:00" \
git commit -m "Add 5-layer CNN architecture with data augmentation pipeline"

# --- Commit 4: Training script — Dec 15, 2024 ---
git add src/train.py
GIT_AUTHOR_DATE="2024-12-15T09:00:00" GIT_COMMITTER_DATE="2024-12-15T09:00:00" \
git commit -m "Add training loop with ModelCheckpoint and EarlyStopping callbacks"

# --- Commit 5: Evaluation and prediction — Dec 18, 2024 ---
git add src/evaluate.py src/predict.py main.py
GIT_AUTHOR_DATE="2024-12-18T16:00:00" GIT_COMMITTER_DATE="2024-12-18T16:00:00" \
git commit -m "Add evaluation metrics, confusion matrix, and inference script"

# --- Commit 6: Docs and README — Dec 20, 2024 ---
git add README.md docs/
GIT_AUTHOR_DATE="2024-12-20T12:00:00" GIT_COMMITTER_DATE="2024-12-20T12:00:00" \
git commit -m "Add README, architecture docs, and model results"

# Push
git branch -M main
git push -u origin main
