import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt

# -----------------------------
# Step 1: Load Dataset
# -----------------------------
# Change the load_data function
def load_data(folder, img_size=64, max_images=200):
    X, y = [], []
    for label, category in enumerate(["cats", "dogs"]):
        path = os.path.join(folder, category)
        if not os.path.exists(path):
            print(f"Path not found: {path}. Skipping.")
            continue
        
        count = 0
        for file in os.listdir(path):
            if count >= max_images:
                break # Exit the loop after processing a fixed number of images
            
            img_path = os.path.join(path, file)
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = cv2.resize(img, (img_size, img_size))
            X.append(img.flatten())
            y.append(label)
            count += 1
    return np.array(X), np.array(y)

# And then call it like this
X, y = load_data("train")
# Corrected line to point to the outer 'train' folder which contains the cats and dogs subfolders
X, y = load_data("train") 

# -----------------------------
# Step 2: Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -----------------------------
# Step 3: Train SVM
# -----------------------------
print("Training SVM...")
svm = SVC(kernel="linear", C=1.0)
svm.fit(X_train, y_train)

# -----------------------------
# Step 4: Evaluate
# -----------------------------
y_pred = svm.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=["Cat", "Dog"]))

# -----------------------------
# Step 5: Test with Sample
# -----------------------------
def test_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: Could not load image from {img_path}")
        return
        
    img = cv2.resize(img, (64, 64))
    flat = img.flatten().reshape(1, -1)
    pred = svm.predict(flat)[0]
    label = "Dog" if pred == 1 else "Cat"
    plt.imshow(cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB))
    plt.title(f"Prediction: {label}")
    plt.axis("off")
    plt.show()

# Example test
# Corrected line to point to the test image
test_image("test1/test1/13.jpg")