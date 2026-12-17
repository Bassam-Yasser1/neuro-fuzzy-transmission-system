"""Project-wide filesystem locations (all derived from the project root)."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"
ASSETS_DIR = PROJECT_ROOT / "assets"
DATA_DIR = PROJECT_ROOT / "data"
GENERATED_DATA_DIR = DATA_DIR / "generated"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = DATA_DIR / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

VEHICLE_CONFIG_PATH = CONFIG_DIR / "vehicle.json"
FUZZY_CONFIG_PATH = CONFIG_DIR / "fuzzy_controller.json"
HYBRID_CONFIG_PATH = CONFIG_DIR / "hybrid.json"
APP_SETTINGS_PATH = CONFIG_DIR / "app_settings.json"
NN_CONFIG_PATH = CONFIG_DIR / "neural_network.json"
PROFILES_PATH = DATA_DIR / "profiles.json"          # driver profiles (user data, git-ignored)
PROFILE_MODELS_DIR = DATA_DIR / "profiles"        # per-profile NN models + replay buffers (git-ignored)
DATASET_PATH = GENERATED_DATA_DIR / "driving_dataset.npz"
NN_OUTPUT_DIR = OUTPUTS_DIR / "neural_network"
