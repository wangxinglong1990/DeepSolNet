import os
import torch

# Device configuration
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Model configuration
INPUT_DIM = 960  # ESMC model output dimension
HIDDEN_DIM = 256  # Hidden layer dimension
OUTPUT_DIM = 2   # Binary classification
N_LAYERS = 2     # Number of LSTM layers
DROPOUT = 0.3    # Dropout rate

# Training configuration
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
NUM_EPOCHS = 30
PATIENCE = 7     # Early stopping patience

# Data paths
DATA_DIR = "dataset"
TRAIN_DATASET_PATH = os.path.join(DATA_DIR, "Train_dataset.fasta")
VAL_DATASET_PATH = os.path.join(DATA_DIR, "validation_dataset.fasta")
TEST_DATASET_PATH = os.path.join(DATA_DIR, "test_dataset.fasta")

# Model save configuration
MODEL_SAVE_PATH = os.path.join("data", "models")
MODEL_SAVE_FILE = os.path.join(MODEL_SAVE_PATH, "solubility_model.pth")
RESULTS_DIR = "results"

# Random seed for reproducibility
RANDOM_SEED = 42

# ESM configuration
ESM_MODEL_NAME = "esmc_300m" 