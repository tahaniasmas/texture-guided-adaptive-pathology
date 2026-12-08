
# Texture-Guided Adaptive Feature Selection and Fusion for Pathology Image Analysis

Research project investigating adaptive feature selection and fusion using **Phikon-v2, Virchow2 and handcrafted tissue-texture descriptors**.

**Research tool only — not intended for medical diagnosis or clinical use.**

## Research Objectives

The main objective is to investigate whether texture-guided adaptive mechanisms can improve pathology image classification by selecting and combining complementary representations extracted from pretrained foundation models.

The project focuses on:
- Comparison of Phikon-v2 and Virchow2 as independent feature extractors.
- Feature fusion using concatenation and averaging.
- Adaptive feature selection guided by embeddings and tissue texture.
- Attention-based and texture-residual fusion strategies.
- Additional machine learning baselines for comparative evaluation.


## Datasets

The project is designed to integrate seven pathology image dataset sources covering breast, colorectal, oral and gastric cancer, as well as lymph-node tissue classification.

| Dataset | Domain | Configuration key |
|---|---|---|
| Oral Cancer | Oral pathology | `oral` |
| Gastric Cancer | Gastric pathology | `stomach` |
| Breast Histopathology (IDC) | Breast | `idc` |
| BreakHis | Breast | `breakhis` |
| CRC-VAL-HE-7K | Colorectal | `crc_val` |
| NCT-CRC-HE-100K-NONORM | Colorectal | `nct_crc` |
| PatchCamelyon (PCam) | Lymph node | `PCAM` |

### Dataset Integration

Dataset locations are configured locally in `config.py` through the `PATHS` dictionary.

The dataset construction pipeline integrates the configured sources into a unified manifest containing:

- Image paths
- Tissue domains and organs
- Dataset sources
- Classification tasks
- Class labels
- Patient and slide identifiers, when available
- Training, validation and test split information

The unified manifest provides a common structure for preprocessing, feature extraction and downstream classification experiments.

### Dataset and Evaluation Considerations

- Patient-level or group-level splitting is preferred whenever identifiers are available.
- Official dataset splits are preserved when supported by the dataset.
- Dataset-specific preprocessing and label mapping are handled during dataset construction.
- Dataset inclusion in the configuration does not necessarily mean that every source is included in every experimental run.
- Only datasets with successfully extracted and validated features should contribute to reported experimental results.
- Dataset limitations and split policies must be documented when interpreting performance.

**Important:** The actual datasets included in each experiment are determined by the generated manifest and the corresponding training configuration.


## Methodology

### Foundation Models
- Phikon-v2
- Virchow2

### Texture Descriptors
- Gray-Level Co-occurrence Matrix (GLCM)
- Local Binary Patterns (LBP)
- Gabor filters
- Haar wavelet descriptors

### Deep Learning Experiments

| Experiment | Description |
|---|---|
| E1 | Phikon-v2 |
| E2 | Virchow2 |
| E3 | Concatenation-based fusion |
| E3b | Average-based fusion |
| E4 | Embedding-based gating |
| E5 | Texture-guided gating |
| E6 | Texture and embedding-guided gating |
| E7 | Texture residual fusion |
| E9 | Attention-based gating |

### Additional Machine Learning Study

Conventional machine learning classifiers are evaluated as complementary baselines:

- Linear Support Vector Machine (Linear SVM)
- Random Forest
- XGBoost (when available)

The study investigates Phikon, Virchow and combined feature representations, including texture descriptors.

## Installation

1. Install Python 3.10 or newer and create a virtual environment:

   `python -m venv .venv`

   Activate it:

   - Windows: `.venv\Scripts\activate`
   - Linux/Mac: `source .venv/bin/activate`

2. Install **PyTorch** according to your hardware configuration (https://pytorch.org/get-started/locally/), then install the project dependencies:

   `pip install -r requirements.txt`

3. Create a Hugging Face account and request access to Virchow2:

   https://huggingface.co/paige-ai/Virchow2

   Create a read-access token and authenticate using:

   `hf auth login`

   The pretrained models are downloaded automatically when first required.

## Usage

1. **Configure `config.py`**: specify the dataset paths and experimental settings.

2. `python 1_build_dataset.py` — builds the unified dataset manifest containing image paths, labels, domains, sources and split information.

3. `python 2_extract_features.py` — extracts Phikon-v2, Virchow2 and texture features. Existing feature caches and progress checkpoints support extraction recovery.

4. `python 2b_reuse_features.py` — optionally reuses previously extracted features when compatible datasets are added.

5. `python 3_train.py` — trains and evaluates the deep learning experiments (E1–E9).

6. `python ml.py` — runs the additional machine learning experiments.

7. `python app.py` — launches the interactive demonstration interface when trained model artifacts are available.

## Hardware

- An **NVIDIA GPU** is strongly recommended for foundation-model feature extraction.
- Virchow2 requires substantial GPU memory and storage.
- Feature extraction can be performed using Google Colab when GPU resources are available.
- Training classification heads on pre-extracted features can also run on CPU, although execution may be slower.

## Reproducibility and Data Management

- The unified manifest defines the dataset composition and image ordering.
- Feature caches are associated with specific manifest versions and extraction configurations.
- Do not modify dataset paths, preprocessing parameters or manifest ordering between feature extraction and training.
- Preserve the corresponding manifest and feature cache for each experiment.
- Use patient-level or group-level splits whenever the required identifiers are available.
- Record random seeds, experimental configurations and evaluation metrics.
- Verify feature completeness and dataset integrity before interpreting results.

## Evaluation

The experiments use classification metrics including:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Per-class performance
- Confusion matrices

Multiple random seeds are used to assess the stability of experimental results.

## Notes

- The unified manifest references images; it does not necessarily copy them into a new physical dataset.
- Feature extraction and training are separate stages. Once features are extracted, classification experiments can reuse them without loading the foundation models again.
- Do not mix feature caches generated from incompatible manifests or preprocessing configurations.
- Results must be interpreted according to dataset quality, class imbalance and split methodology.
- PCam results are not reported as validated until its extraction and data paths are corrected.
- Datasets and pretrained models remain subject to their respective licenses and access conditions.

## Ethical Considerations

This project is intended for academic research and experimentation only.

It is not a medical device, does not provide clinical diagnoses and must not be used as a substitute for professional pathological assessment.

Respect the licenses and terms of use of all datasets and pretrained models.

## Author

**Tahani Asma Sellam**

Research Areas: Artificial Intelligence, Deep Learning, Computational Pathology and Adaptive Feature Fusion.
