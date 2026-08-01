from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from data_loader import VideoDataGenerator
from model import build_model
from config import TRAIN_CSV, VAL_CSV, MODEL_DIR, EPOCHS, LEARNING_RATE, BATCH_SIZE

def train_model():
    train_gen = VideoDataGenerator(TRAIN_CSV, batch_size=BATCH_SIZE)
    val_gen = VideoDataGenerator(VAL_CSV, batch_size=BATCH_SIZE)

    model = build_model()
    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE), loss='binary_crossentropy', metrics=['accuracy'])

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5),
        ModelCheckpoint(os.path.join(MODEL_DIR, 'checkpoints', 'model-{epoch:02d}-{val_accuracy:.2f}.h5'), save_best_only=True)
    ]

    model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS, callbacks=callbacks)
    model.save(os.path.join(MODEL_DIR, 'final_model.h5'))

if __name__ == '__main__':
    train_model()