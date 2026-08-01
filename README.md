# Deepfake Video Detection with CNN

## Overview
This project detects deepfake videos using CNNs and the FaceForensics++ dataset.

## Setup
1. Download dataset to `data/raw/`.
2. Run `python src/data_loader.py` to preprocess (or adapt for splits).
3. Train: `python src/train.py`.
4. Evaluate: `python src/evaluate.py`.

## Requirements
See `requirements.txt`.

## Notes
- Preprocess data first (e.g., generate CSVs in `data/splits/` with columns: video_path, label).
- For real-time inference, extend with Flask.