import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

# Hugging Face configuration
REPO_ID = os.getenv(
    "HF_REPO_ID",
    "linhle1502/fashion-cbir-features"
)

HF_TOKEN = os.getenv("HF_TOKEN")

# Segmentation model
MODEL_ID = "mattmdjaga/segformer_b0_clothes"

# Feature extraction configuration
TARGET_SIZE = (128, 128)

HSV_BINS = (8, 8, 8)

ORIENTATIONS = 9
PIXELS_PER_CELL = (8, 8)
CELLS_PER_BLOCK = (2, 2)

DOG_SIGMA_PAIRS = [(1, 2), (2, 4), (4, 8)]
DOG_BINS = 32

FEATURE_DIMENSION = 8708

# Retrieval configuration
DEFAULT_TOP_K = 5
DEFAULT_METRIC = "cosine"

# API configuration
MAX_TOP_K = 20
MAX_UPLOAD_SIZE = 10 * 1024 * 1024