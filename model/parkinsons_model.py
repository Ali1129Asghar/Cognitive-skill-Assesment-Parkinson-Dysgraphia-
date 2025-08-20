import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

def create_model(input_shape=(128, 128, 1)):
    """Creates CNN model for Parkinson's detection"""
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D(2, 2),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model

def train_parkinsons_model():
    """Trains and saves Parkinson's model"""
    data_path = r'C:\Users\ali11\Downloads\intern_1\data\processed\parkinsons'
    model_path = r'C:\Users\ali11\Downloads\intern_1\model\parkinsons_model.h5'

    # Data generators with preprocessing
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        validation_split=0.2
    )

    train_generator = train_datagen.flow_from_directory(
        data_path,
        target_size=(128, 128),
        batch_size=32,
        class_mode='binary',
        color_mode='grayscale',
        subset='training'
    )

    val_generator = train_datagen.flow_from_directory(
        data_path,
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
        epochs=15,
        verbose=1
    )

    # Save model
    model.save(model_path)
    print("Parkinson's model trained and saved!")

if __name__ == '__main__':
    train_parkinsons_model()
