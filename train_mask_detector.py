import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import os

def build_model():
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)),
        MaxPooling2D(2, 2),
        
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        
        Flatten(),
        Dropout(0.5),
        Dense(128, activation='relu'),
        Dense(3, activation='softmax') # [Mask, No Mask, Improper Mask]
    ])
    
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

if __name__ == "__main__":
    if not os.path.exists('model'):
        os.makedirs('model')
        
    print("Building and saving baseline mask detection model...")
    model = build_model()
    model.save('model/mask_detector.h5')
    print("Model saved to model/mask_detector.h5")
    print("Note: This is a baseline model. For industry use, train with a real dataset (e.g., Kaggle Face Mask Dataset).")
