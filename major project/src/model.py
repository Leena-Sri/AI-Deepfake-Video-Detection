from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from config import IMG_SIZE, SEQUENCE_LENGTH

def build_model():
    base = ResNet50(weights='imagenet', include_top=False, input_shape=IMG_SIZE + (3,))
    base.trainable = False  # Freeze for transfer learning

    model = models.Sequential([
        layers.TimeDistributed(base, input_shape=(SEQUENCE_LENGTH,) + IMG_SIZE + (3,)),
        layers.Conv3D(64, (3, 3, 3), activation='relu', padding='same'),
        layers.MaxPooling3D((2, 2, 2)),
        layers.GlobalAveragePooling3D(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')
    ])
    return model

# Usage: model = build_model()