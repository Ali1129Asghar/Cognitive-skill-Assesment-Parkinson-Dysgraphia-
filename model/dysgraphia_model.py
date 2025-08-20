import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

def create_model(input_shape=(128, 128, 1)):
    """Creates CNN model for Dysgraphia detection"""
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D(2, 2),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam',
                 loss='binary_crossentropy',
                 metrics=['accuracy'])
    return model

def train_dysgraphia_model():
    """Trains and saves Dysgraphia model"""
    
    # === Set absolute paths ===
    data_dir = r"C:\Users\ali11\Downloads\intern_1\data\processed\dysgraphia"
    model_save_path = r"C:\Users\ali11\Downloads\intern_1\model\dysgraphia_model.h5"
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

    # Augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.15,
        zoom_range=0.15,
        validation_split=0.2
    )

    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=(128, 128),
        batch_size=32,
        class_mode='binary',
        color_mode='grayscale',
        subset='training'
    )

    val_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=(128, 128),
        batch_size=32,
        class_mode='binary',
        color_mode='grayscale',
        subset='validation'
    )

    # Create and train model
    model = create_model()
    model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=20,
        verbose=1
    )

    # Save model
    model.save(model_save_path)
    print(f"Dysgraphia model trained and saved at: {model_save_path}")

if __name__ == '__main__':
    train_dysgraphia_model()
