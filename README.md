# Combining Generative Models and Attention Networks for Anomaly Detection

An unsupervised visual anomaly detection framework that enhances a **GAN-based autoencoder (GANomaly)** with **skip-connection attention** (MIFE) to improve reconstruction fidelity for normal samples while amplifying the anomaly signal for defective ones.

## Overview

Visual anomaly detection addresses a core industrial challenge: identifying defective products using only defect-free training images. Standard autoencoders learn to reconstruct everything — normal and anomalous alike — blunting their detection power. This project introduces a **multi-scale information fusion with attention** (MIFE) architecture where skip connections carry high-resolution spatial context from the encoder to the decoder, making the model more selective about what it reconstructs faithfully.

Two models are trained and compared head-to-head:

| Model | Architecture | Skip Connections |
|---|---|---|
| **Baseline** | GANomaly Encoder → Decoder | ✗ |
| **MIFE** | GANomaly Encoder → Decoder (with spatial skips) | ✓ |

Anomaly score is the per-image mean squared reconstruction error. A score above the dataset threshold flags an image as anomalous.

## Architecture

```
Input Image
    │
    ▼
┌─────────────────────────────┐
│         Encoder             │
│  (conv layers → latent z)   │──── skip₁, skip₂, ... ──────┐
└─────────────────────────────┘                              │
    │ latent z                                               ▼
    ▼                                          ┌────────────────────────┐
┌─────────────────────────────┐               │  Decoder (MIFE only)   │
│  Decoder (Baseline)         │               │  fuses z + skip maps   │
│  z → reconstructed image    │               │  → reconstructed image │
└─────────────────────────────┘               └────────────────────────┘

Anomaly Score = MSE(input, reconstruction)
```

## Key Features

- **Unsupervised training** — only normal (defect-free) images are used during training
- **MIFE skip connections** — encoder feature maps at multiple scales are injected into the decoder, preserving spatial detail for normal textures
- **Dual model comparison** — `evaluate_baseline.py` and `evaluate_mife.py` produce side-by-side Precision / Recall / F1 and confusion matrices
- **`compare_models.py`** — unified script to benchmark both models in one run
- **MVTec-style dataset support** — class-based data loader (`target_class='candle'`, etc.)

## Project Structure

```
├── models/
│   ├── ganomaly.py              # MIFE model — Encoder with skip outputs, Decoder with skip fusion
│   └── ganomaly_baseline.py     # Baseline model — standard Encoder/Decoder, no skips
│
├── utils/
│   └── data_loader.py           # get_data_loader() — train/test split, class filtering
│
├── evaluate_baseline.py         # Evaluate baseline: loads weights, computes metrics, saves confusion matrix
├── evaluate_mife.py             # Evaluate MIFE: same pipeline with skip-aware encoder/decoder
├── compare_models.py            # Run both evaluations and print comparative results
│
├── Presentation.pdf             # Project slides with architecture diagrams and results
├── requirements.txt
└── LICENSE
```

## Installation

```bash
git clone https://github.com/selmantt/Combining-Generative-Models-and-Attention-Networks-for-Anomaly-Detection.git
cd Combining-Generative-Models-and-Attention-Networks-for-Anomaly-Detection
pip install -r requirements.txt
```

**Dependencies:**
```
torch
torchvision
scikit-learn
scikit-image
numpy
matplotlib
seaborn
tqdm
pillow
```

## Dataset

The project is designed for **MVTec AD**-style datasets organized as:

```
data/
└── <class_name>/
    ├── train/
    │   └── good/          # defect-free images (training only)
    └── test/
        ├── good/          # normal test images
        └── <defect_type>/ # anomalous test images
```

Download MVTec AD from [https://www.mvtec.com/company/research/datasets/mvtec-ad](https://www.mvtec.com/company/research/datasets/mvtec-ad) and place it under `data/`.

## Usage

### Train (see training scripts or notebooks)

Train both models on a chosen class (e.g., `candle`), saving encoder/decoder weights:

```
encoder_baseline.pth  /  decoder_baseline.pth
encoder_mife.pth      /  decoder_mife.pth
```

### Evaluate Baseline

```bash
python evaluate_baseline.py
```

Outputs Precision, Recall, F1 and saves `confusion_matrix_baseline.png`.

### Evaluate MIFE

```bash
python evaluate_mife.py
```

Outputs Precision, Recall, F1 and saves `confusion_matrix_mife.png`.

### Compare Both Models

```bash
python compare_models.py
```

Prints a side-by-side summary table of both models' metrics.

## Evaluation Pipeline

Both evaluation scripts follow the same logic:

1. Load the test set with `get_data_loader(..., is_train=False)`
2. Pass each image through the trained Encoder → Decoder
3. Compute pixel-level MSE as the anomaly score
4. Threshold at the mean score of the test set
5. Report Precision, Recall, F1 and plot the confusion matrix

```python
# Anomaly score (from evaluate_mife.py)
error = torch.mean(torch.pow(imgs - gen_imgs, 2), dim=[1, 2, 3])
threshold = np.mean(anomaly_scores)
y_pred = [1 if score > threshold else 0 for score in anomaly_scores]
```

## Results

See `Presentation.pdf` for full results and architecture diagrams. Both models are evaluated on the same test split; the MIFE model's skip connections are hypothesised to yield higher recall by preserving fine-grained normal texture detail during reconstruction.

## References

- Akcay et al., "GANomaly: Semi-Supervised Anomaly Detection via Adversarial Training", ACCV 2018
- Bergmann et al., "MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection", CVPR 2019

## License

MIT — Copyright (c) 2026 Selman Turan Toker
