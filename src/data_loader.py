import pandas as pd
import os
import numpy as np
from tensorflow.keras.utils import Sequence
from utils import detect_and_crop_face, extract_frames
from mtcnn import MTCNN
from config import IMG_SIZE, SEQUENCE_LENGTH, BATCH_SIZE

class VideoDataGenerator(Sequence):
    def __init__(self, csv_file, batch_size=BATCH_SIZE, shuffle=True):
        self.data = pd.read_csv(csv_file)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.detector = MTCNN()
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.data) / self.batch_size))

    def __getitem__(self, index):
        batch_data = self.data.iloc[index * self.batch_size:(index + 1) * self.batch_size]
        X, y = [], []
        for _, row in batch_data.iterrows():
            frames = extract_frames(row['video_path'], SEQUENCE_LENGTH)
            faces = [detect_and_crop_face(f, self.detector) for f in frames if detect_and_crop_face(f, self.detector) is not None]
            if len(faces) == SEQUENCE_LENGTH:
                X.append(np.array(faces) / 255.0)  # Normalize
                y.append(row['label'])  # 0: real, 1: fake
        return np.array(X), np.array(y)

    def on_epoch_end(self):
        if self.shuffle:
            self.data = self.data.sample(frac=1).reset_index(drop=True)

# Usage: Create train_gen = VideoDataGenerator(TRAIN_CSV)