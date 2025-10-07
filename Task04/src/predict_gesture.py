# src/predict_gesture.py

import numpy as np
import cv2
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load model
model = load_model('hand_gesture_model.h5')

# Define gesture class labels (replace with actual folder names in same order as training)
class_labels = ['down', 'fist', 'left', 'l', 'nothing', 'ok', 'palm', 'peace', 'right', 'up']

# Load a test image
img_path = 'test.jpg.png'   # Replace with your own test image
img = image.load_img(img_path, target_size=(64, 64))  # Default is 'rgb'

img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0) / 255.0  # Normalize

# Predict
prediction = model.predict(img_array)
predicted_class = class_labels[np.argmax(prediction)]

print(f"Predicted gesture: {predicted_class}")
