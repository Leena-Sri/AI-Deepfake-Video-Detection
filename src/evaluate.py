import numpy as np
from sklearn.metrics import classification_report
from data_loader import VideoDataGenerator
from tensorflow.keras.models import load_model
from config import TEST_CSV, MODEL_DIR

def evaluate_model():
    test_gen = VideoDataGenerator(TEST_CSV, batch_size=1, shuffle=False)
    model = load_model(os.path.join(MODEL_DIR, 'final_model.h5'))

    y_true, y_pred = [], []
    for X, y in test_gen:
        pred = model.predict(X)
        y_pred.extend((pred > 0.5).astype(int).flatten())
        y_true.extend(y)

    print(classification_report(y_true, y_pred, target_names=['Real', 'Fake']))

if __name__ == '__main__':
    evaluate_model()