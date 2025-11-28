# Amazon ML Challenge 2025 — Smart Product Pricing

 
**Project Root:** `~/amazon_ml_challenge`

---

## 📘 Overview

**Goal:** Predict product **price** from `catalog_content` (text) and `image_link` (image).

This repository provides a **step-by-step reference** to reproduce the pipeline and to run each part independently.  
The workflow is modular — you can re-run specific components without restarting the entire process.

---

## 🧠 Main Ideas Used

- **Target preprocessing:**
  - Winsorization → `log1p` → `QuantileTransformer`
  - Model trained on transformed target; inverse transformation applied at prediction time.

- **Text features:**
  - TF-IDF + SVD
  - Sentence-transformer embeddings (distilled model optimized for CPU)

- **Image features:**
  - EfficientNet pooled features (pre-extracted and saved as `.npy` files)

- **Price-stratified modeling:**
  - Classifier predicts price bin
  - Separate regressors trained per bin
  - Final price = probability-weighted blend across regressors

- **Stacking + Calibration:**
  - Meta-model stacking
  - Linear calibration in `log1p` space for final adjustment

- **Final Submission:**
  - CSV file with columns:  
    ```
    sample_id, price
    ```
  - Order must match that of `test.csv`

---

## 📂 Repo Structure (Important Files)

| File / Folder | Description |
|----------------|-------------|
| `data/` | Raw and preprocessed datasets |
| `notebooks/` | Jupyter notebooks for exploration and feature extraction |
| `src/` | Source code for model training, feature generation, and inference |
| `models/` | Trained model weights and serialized pipelines |
| `outputs/` | Predictions, logs, and submission files |
| `scripts/` | CLI scripts to run pipeline stages |
| `config.yaml` | Central configuration file for paths and parameters |
| `requirements.txt` | Python dependencies |
| `README.md` | This documentation file |

---

## ⚙️ Pipeline Components

Each part of the pipeline can be run independently:

1. **Data Preprocessing**  
   - Clean and normalize catalog text  
   - Handle missing images and metadata

2. **Feature Extraction**  
   - Extract TF-IDF + SVD text features  
   - Generate sentence-transformer embeddings  
   - Extract EfficientNet image features

3. **Model Training**  
   - Train classifier for price bins  
   - Train per-bin regressors  
   - Combine results using weighted blending

4. **Stacking & Calibration**  
   - Train meta-model on validation predictions  
   - Apply linear calibration for final predictions

5. **Inference & Submission**  
   - Run prediction pipeline on `test.csv`  
   - Save final output as `submission.csv`

---

## 🚀 Reproducibility

Each module saves intermediate outputs (`.pkl`, `.npy`, `.csv`) so you can skip already completed stages.  
Simply set flags in the config file to re-run specific parts as needed.

---

**End of README**

