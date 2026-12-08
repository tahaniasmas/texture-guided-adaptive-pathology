

import os
from pathlib import Path

# ============================================================
# 1. DATASET PATHS
# ============================================================

PATHS = {
    "oral": r"C:\Users\TAHANISE\Downloads\Data\Oral Cancer",
    "stomach": r"C:\Users\TAHANISE\Downloads\Data\Gastric Cancer",
    "idc": r"C:\Users\TAHANISE\Downloads\Data\Breast",
    "breakhis": r"C:\Users\TAHANISE\Downloads\Data\\BreaKHis",
    "crc_val": r"C:\Users\TAHANISE\Downloads\Data\CRC-VAL-HE-7K",
    "nct_crc": r"C:\Users\TAHANISE\Downloads\Data\NCT-CRC-HE-100K-NONORM",
    "PCAM": r"C:\Users\TAHANISE\Downloads\Data\PCAM",
}

ALLOW_EXPLORATORY = False
# ============================================================
# 3. LABEL CONFIGURATION
# ============================================================

CONFIRMED_LABEL_SOURCES = ["gastric", "oral"]

LABEL_LEVEL = {
    "oral": 1,
    "stomach": 1,
}

# ============================================================
# 4. OUTPUT DIRECTORIES
# ============================================================

OUT_DIR = Path("outputs")
WORK_DIR = Path("work")

OUT_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 5. DATASET PARAMETERS
# ============================================================

QUICK_RUN = False

MAX_TRAIN_PER_CLASS = 1500
MAX_VAL_PER_CLASS = 1500
MAX_TEST_PER_CLASS = None

MIN_PER_CLASS = 50

SPLIT_SEED = 42
SEEDS = [0, 1, 2, 3, 4]

NCT_VARIANT = "NONORM"

STAIN_NORM = None

BRACS_CROP_PX = 448
IMG_SIZE = 224

EXPORT_MERGED_DIR = None

# ============================================================
# 6. DEEP LEARNING BACKBONES
# ============================================================

BACKBONES = ["phikon", "virchow"]

# Hugging Face token
HF_TOKEN = os.environ.get("HF_TOKEN")

# Feature extraction
EXTRACT_BATCH = 4
NUM_WORKERS = 2
USE_AMP = True

# ============================================================
# 7. CLASSIFIER PARAMETERS
# ============================================================

D_MODEL = 512
DROPOUT = 0.30

EPOCHS = 50
PATIENCE = 10

LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-2
TRAIN_BATCH = 128

ORGAN_WEIGHT = 0.3
TASK_WEIGHT = 1.0

# ============================================================
# 8. EXPERIMENT CONFIGURATION
# ============================================================

RUN_E9 = True
RUN_E8 = False

FINAL_CONFIG = "E7"

COVERAGE_TARGET = 0.95

CACHE_VERSION = "v2"

# ============================================================
# 9. QUICK RUN OVERRIDE
# ============================================================

if QUICK_RUN:
    MAX_TRAIN_PER_CLASS = 120
    MAX_VAL_PER_CLASS = 60
    MAX_TEST_PER_CLASS = 60

    MIN_PER_CLASS = 20

    SEEDS = [0]
    EPOCHS = 8
    PATIENCE = 3
