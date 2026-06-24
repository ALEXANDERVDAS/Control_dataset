from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGENET_DATA_ROOT = PROJECT_ROOT / "imagenet_data"
CLEAN_IMAGENET_ROOT = Path("C:/Users/alexa/Data/train")
IMAGENET_R_ROOT = None
CLASS_CACHE_PATH = PROJECT_ROOT / "metadata" / "imagenet_r_wnids.json"
GENERATED_DATA_ROOT = PROJECT_ROOT / "generated_ood_dataset"
SSL_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "ssl_best_new.pth"

# keep like this for now
IMAGE_SIZE = 224
RESIZE_SIZE = 256
SEED = 123

FEATURE_DIM = 2048
SSL_HIDDEN_DIM = 512
SSL_DIM = 128
SSL_TEMPERATURE = 0.2
NUM_SSL_VIEWS = 3

BATCH_SIZE = 16
NUM_WORKERS = 0
