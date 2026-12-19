"""Central configuration for DigitVision AI."""

from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
ASSETS_DIR = BASE_DIR / "assets"
DOCS_DIR = BASE_DIR / "docs"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"
DATA_DIR = BASE_DIR / "data"

# Dataset files
TRAIN_CSV_PATH = DATASET_DIR / "mnist_train.csv"
TEST_CSV_PATH = DATASET_DIR / "mnist_test.csv"
DATASET_META_PATH = DATASET_DIR / "dataset_metadata.json"

# Model files
MODEL_PATH = MODELS_DIR / "digit_model.keras"

# Report & evaluation artifact files
TRAINING_HISTORY_PATH = REPORTS_DIR / "training_history.json"
EVALUATION_METRICS_PATH = REPORTS_DIR / "evaluation_metrics.json"
CLASSIFICATION_REPORT_PATH = REPORTS_DIR / "classification_report.json"
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.png"

# Database
DB_PATH = DATA_DIR / "predictions.db"

# Model & training hyperparameters
RANDOM_SEED = 42
IMAGE_SIZE = (28, 28)
INPUT_SHAPE = (28, 28, 1)
NUM_CLASSES = 10
BATCH_SIZE = 64
EPOCHS = 15
VALIDATION_SPLIT = 0.1
LOW_CONFIDENCE_THRESHOLD = 0.65

# UI Theme Palette
THEME = {
    "bg_main": "#09090B",
    "bg_sidebar": "#0F0F12",
    "bg_card": "#18181B",
    "bg_elevated": "#202024",
    "border": "#27272A",
    "accent_primary": "#8B5CF6",
    "accent_secondary": "#6366F1",
    "success": "#22C55E",
    "warning": "#F59E0B",
    "error": "#EF4444",
    "text_primary": "#FAFAFA",
    "text_secondary": "#A1A1AA",
}


def ensure_directories() -> None:
    """Create required project directories if they do not exist."""
    for directory in (
        DATASET_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        ASSETS_DIR,
        DOCS_DIR,
        SCREENSHOTS_DIR,
        DATA_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
