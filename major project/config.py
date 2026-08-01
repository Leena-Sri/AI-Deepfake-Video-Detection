import os

# Paths
DATA_DIR = 'data/'
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
MODEL_DIR = 'models/'

# Hyperparameters
IMG_SIZE = (224, 224)
SEQUENCE_LENGTH = 10  # Frames per video clip
BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 1e-4

# Dataset splits (example paths; generate these with data_loader.py)
TRAIN_CSV = os.path.join(DATA_DIR, 'splits', 'train.csv')
VAL_CSV = os.path.join(DATA_DIR, 'splits', 'val.csv')
TEST_CSV = os.path.join(DATA_DIR, 'splits', 'test.csv')