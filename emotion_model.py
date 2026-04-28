import numpy as np
import os
from pathlib import Path
from config import EMOTION_CONFIG, TRAINING_CONFIG

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import (
        Conv2D, MaxPooling2D, Flatten, Dense, Dropout,
        BatchNormalization, GlobalAveragePooling2D
    )
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("TensorFlow not installed. Training functionality disabled.")


class EmotionModel:
    def __init__(self, config=None, training_config=None):
        self.config = config or EMOTION_CONFIG
        self.training_config = training_config or TRAINING_CONFIG
        self.emotions = self.config['emotions']
        self.emotion_cn = self.config['emotion_cn']
        self.input_shape = self.config['input_shape']
        self.model = None
        self.model_path = self.config['model_path']
        
        if TF_AVAILABLE:
            self._build_model()

    def _build_model(self):
        if not TF_AVAILABLE:
            return None
        
        self.model = Sequential([
            Conv2D(64, (3, 3), activation='relu', padding='same', 
                   input_shape=self.input_shape),
            BatchNormalization(),
            Conv2D(64, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            
            Conv2D(128, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            Conv2D(128, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            
            Conv2D(256, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            Conv2D(256, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            
            Conv2D(512, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            Conv2D(512, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            
            GlobalAveragePooling2D(),
            Dense(512, activation='relu'),
            BatchNormalization(),
            Dropout(0.5),
            Dense(len(self.emotions), activation='softmax')
        ])
        
        self.model.compile(
            optimizer=Adam(learning_rate=self.training_config['learning_rate']),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model

    def load_model(self, model_path=None):
        if not TF_AVAILABLE:
            raise RuntimeError("TensorFlow not installed.")
        
        path = model_path or self.model_path
        if os.path.exists(path):
            self.model = load_model(path)
            print(f"Model loaded from {path}")
            return True
        else:
            print(f"Model file not found at {path}. Using untrained model.")
            return False

    def save_model(self, model_path=None):
        if not TF_AVAILABLE:
            raise RuntimeError("TensorFlow not installed.")
        
        path = model_path or self.model_path
        if self.model:
            self.model.save(path)
            print(f"Model saved to {path}")
            return True
        return False

    def predict(self, face_image):
        if not TF_AVAILABLE or self.model is None:
            return None
        
        if len(face_image.shape) == 2:
            face_image = np.expand_dims(face_image, axis=-1)
        
        if face_image.shape[:2] != self.input_shape[:2]:
            import cv2
            face_image = cv2.resize(face_image, self.input_shape[:2])
        
        face_image = np.expand_dims(face_image, axis=0)
        face_image = face_image / 255.0
        
        predictions = self.model.predict(face_image, verbose=0)[0]
        
        emotion_idx = np.argmax(predictions)
        emotion = self.emotions[emotion_idx]
        confidence = float(predictions[emotion_idx])
        
        return {
            'emotion': emotion,
            'emotion_cn': self.emotion_cn.get(emotion, emotion),
            'confidence': confidence * 100,
            'predictions': {
                self.emotions[i]: float(pred) * 100
                for i, pred in enumerate(predictions)
            }
        }

    def predict_batch(self, face_images):
        results = []
        for face_image in face_images:
            result = self.predict(face_image)
            results.append(result)
        return results

    def train(self, train_data, val_data=None, epochs=None, batch_size=None):
        if not TF_AVAILABLE:
            raise RuntimeError("TensorFlow not installed.")
        
        epochs = epochs or self.training_config['epochs']
        batch_size = batch_size or self.training_config['batch_size']
        
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=self.training_config['early_stopping_patience'],
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=self.training_config['reduce_lr_patience'],
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        if self.training_config['data_augmentation']:
            datagen = ImageDataGenerator(
                **self.training_config['augmentation_params']
            )
            train_generator = datagen.flow(
                train_data['images'],
                train_data['labels'],
                batch_size=batch_size
            )
            
            history = self.model.fit(
                train_generator,
                epochs=epochs,
                validation_data=val_data,
                callbacks=callbacks,
                verbose=1
            )
        else:
            history = self.model.fit(
                train_data['images'],
                train_data['labels'],
                epochs=epochs,
                batch_size=batch_size,
                validation_data=val_data,
                callbacks=callbacks,
                verbose=1
            )
        
        return history

    def evaluate(self, test_data):
        if not TF_AVAILABLE or self.model is None:
            return None
        
        loss, accuracy = self.model.evaluate(
            test_data['images'],
            test_data['labels'],
            verbose=1
        )
        
        return {
            'loss': loss,
            'accuracy': accuracy
        }

    def get_model_summary(self):
        if not TF_AVAILABLE or self.model is None:
            return "Model not available."
        
        import io
        import sys
        
        old_stdout = sys.stdout
        sys.stdout = buffer = io.StringIO()
        self.model.summary()
        sys.stdout = old_stdout
        
        return buffer.getvalue()


def load_fer2013_data(data_path, target_shape=(48, 48)):
    import pandas as pd
    from tensorflow.keras.utils import to_categorical
    
    csv_path = Path(data_path) / 'fer2013.csv'
    if not csv_path.exists():
        raise FileNotFoundError(f"FER-2013 CSV not found at {csv_path}")
    
    df = pd.read_csv(csv_path)
    
    images = []
    labels = []
    
    for _, row in df.iterrows():
        pixels = np.array(row['pixels'].split(), dtype='float32')
        image = pixels.reshape(48, 48, 1)
        images.append(image)
        labels.append(int(row['emotion']))
    
    images = np.array(images)
    labels = np.array(labels)
    
    labels = to_categorical(labels, num_classes=7)
    
    train_mask = df['Usage'] == 'Training'
    val_mask = df['Usage'] == 'PublicTest'
    test_mask = df['Usage'] == 'PrivateTest'
    
    train_data = {'images': images[train_mask], 'labels': labels[train_mask]}
    val_data = {'images': images[val_mask], 'labels': labels[val_mask]}
    test_data = {'images': images[test_mask], 'labels': labels[test_mask]}
    
    return train_data, val_data, test_data
