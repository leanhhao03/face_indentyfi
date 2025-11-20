import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

DATA_DIR = "dataset/" 
BATCH = 16
IMG_SIZE = (224,224)
EPOCHS = 10

def build_spoof_model(input_shape=(224,224,3)):
    base = MobileNetV2(include_top=False, weights='imagenet', input_shape=input_shape)
    x = GlobalAveragePooling2D()(base.output)
    x = Dropout(0.3)(x)
    out = Dense(1, activation='sigmoid')(x)
    model = Model(inputs=base.input, outputs=out)
    # freeze base
    for layer in base.layers:
        layer.trainable = False
    model.compile(optimizer=Adam(1e-4), loss='binary_crossentropy', metrics=['accuracy'])
    return model

def train():
    datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2,
                                 horizontal_flip=True)
    train_gen = datagen.flow_from_directory(DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH, class_mode='binary', subset='training')
    val_gen = datagen.flow_from_directory(DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH, class_mode='binary', subset='validation')
    model = build_spoof_model()
    model.summary()
    model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS)
    os.makedirs("models", exist_ok=True)
    model.save("models/spoof_model.h5")
    print("Saved models/spoof_model.h5")

if __name__ == "__main__":
    train()
