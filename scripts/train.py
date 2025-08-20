# train.py with Transfer Learning and dynamic dataset splitting
# This version handles different split strategies for different conditions based on dataset size.

import os
import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping # Import the EarlyStopping callback

# The input size for VGG16 is 224x224 pixels, and it expects 3 color channels (RGB)
IMG_HEIGHT = 224
IMG_WIDTH = 224
COLOR_MODE = 'rgb' 

def build_transfer_learning_model(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)):
    """
    Builds a model using transfer learning with a pretrained VGG16 base.
    """
    print("Loading pretrained VGG16 model...")
    # Load the VGG16 model with weights pre-trained on ImageNet.
    # include_top=False means we are not including the final classification layers.
    base_model = VGG16(weights='imagenet', include_top=False, input_shape=input_shape)
    
    # Freeze the layers of the base model so they don't get trained.
    for layer in base_model.layers:
        layer.trainable = False
        
    # Add new classification layers on top of the VGG16 base.
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    
    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    
    return model

def train_models():
    """Train separate models for each condition using transfer learning."""
    # Get the directory of the current script to build paths correctly
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # This dictionary defines the split strategy for each condition
    conditions_config = {
        'parkinsons': {
            'data_source': 'three_way_split', # Assumes train, validation, and test folders exist
            'base_dir': os.path.join(script_dir, '..', 'data', 'processed', 'parkinsons')
        },
        'dysgraphia': {
            'data_source': 'three_way_split', # Now using three-way split for dysgraphia
            'base_dir': os.path.join(script_dir, '..', 'data', 'processed', 'dysgraphia')
        }
    }
    
    for condition, config in conditions_config.items():
        print(f"--- Training {condition.capitalize()} model with Transfer Learning ---")
        
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest'
        )
        
        validation_test_datagen = ImageDataGenerator(rescale=1./255)
        
        # Define a ModelCheckpoint callback for each condition
        model_save_path = os.path.join(script_dir, '..', 'model', f'{condition}_best_model.h5')
        checkpoint_callback = ModelCheckpoint(
            filepath=model_save_path,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        )
        
        # Define the EarlyStopping callback
        early_stopping_callback = EarlyStopping(
            monitor='val_accuracy',
            patience=5, # Stop training if val_accuracy does not improve for 5 consecutive epochs
            mode='max',
            verbose=1
        )

        if config['data_source'] == 'three_way_split':
            # This is the original logic for a large dataset
            train_dir = os.path.join(config['base_dir'], 'train')
            validation_dir = os.path.join(config['base_dir'], 'validation')
            test_dir = os.path.join(config['base_dir'], 'test')
            
            # Explicitly define classes for each condition
            if condition == 'parkinsons':
                classes = ['parkinson', 'healthy']
            else: # dysgraphia
                classes = ['dysgraphia', 'healthy']

            train_generator = train_datagen.flow_from_directory(
                train_dir,
                target_size=(IMG_HEIGHT, IMG_WIDTH),
                color_mode=COLOR_MODE,
                classes=classes,
                class_mode='binary',
                batch_size=32
            )
            
            validation_generator = validation_test_datagen.flow_from_directory(
                validation_dir,
                target_size=(IMG_HEIGHT, IMG_WIDTH),
                color_mode=COLOR_MODE,
                classes=classes,
                class_mode='binary',
                batch_size=32
            )
            
            test_generator = validation_test_datagen.flow_from_directory(
                test_dir,
                target_size=(IMG_HEIGHT, IMG_WIDTH),
                color_mode=COLOR_MODE,
                classes=classes,
                class_mode='binary',
                batch_size=32,
                shuffle=False
            )
            
            # Build and train the model
            model = build_transfer_learning_model()
            
            history = model.fit(
                train_generator,
                validation_data=validation_generator,
                epochs=20,  # Increased epochs to 20
                callbacks=[checkpoint_callback, early_stopping_callback] # Pass both callbacks
            )
            
            # Evaluate the model on the test set
            print("\nEvaluating model on the test set...")
            # Note: We load the best model saved by the callback for final evaluation
            best_model = tf.keras.models.load_model(model_save_path)
            loss, accuracy = best_model.evaluate(test_generator)
            print(f"Test Loss (Best Model): {loss:.4f}")
            print(f"Test Accuracy (Best Model): {accuracy:.4f}\n")
            
        elif config['data_source'] == 'single_split':
            # This is the old logic for a smaller dataset
            print("Using 80/20 train/validation split for small dataset.")
            
            # Explicitly define classes for Dysgraphia
            classes_dysgraphia = ['dysgraphia', 'healthy']
            
            # DEBUGGING LINE: Print the absolute path to see where the script is looking for dysgraphia images
            print(f"Checking for Dysgraphia images in: {os.path.abspath(config['base_dir'])}")
            
            # Create a generator for training data (80% of the images)
            train_datagen_split = ImageDataGenerator(
                rescale=1./255,
                rotation_range=20,
                width_shift_range=0.2,
                height_shift_range=0.2,
                shear_range=0.2,
                zoom_range=0.2,
                horizontal_flip=True,
                fill_mode='nearest',
                validation_split=0.2
            )
            
            train_generator = train_datagen_split.flow_from_directory(
                config['base_dir'],
                target_size=(IMG_HEIGHT, IMG_WIDTH),
                color_mode=COLOR_MODE,
                classes=classes_dysgraphia,
                class_mode='binary',
                batch_size=32,
                subset='training' # 80% for training
            )
            
            # Create a generator for validation data (20% of the images)
            validation_generator = train_datagen_split.flow_from_directory(
                config['base_dir'],
                target_size=(IMG_HEIGHT, IMG_WIDTH),
                color_mode=COLOR_MODE,
                classes=classes_dysgraphia,
                class_mode='binary',
                batch_size=32,
                subset='validation' # 20% for validation
            )

            # Build and train the model
            model = build_transfer_learning_model()
            
            history = model.fit(
                train_generator,
                validation_data=validation_generator,
                epochs=20,  # Increased epochs to 20
                callbacks=[checkpoint_callback, early_stopping_callback] # Pass both callbacks
            )

            # Check if val_accuracy exists before trying to print it.
            print("\nHistory metrics:", history.history)
            if 'val_accuracy' in history.history:
                print(f"\nFinal Validation Accuracy for {condition}: {history.history['val_accuracy'][-1]:.4f}")
            else:
                print(f"\nCould not find validation accuracy. This likely means no images were found for the validation set.")
            print("Note: No separate test set was used for this model due to small dataset size.")
            print(f"Best model saved to: {model_save_path}")

        # The model is now saved by the callback, so the separate model.save() call is no longer needed.
        # This part of the code has been removed.

if __name__ == '__main__':
    train_models()
