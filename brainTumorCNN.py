import numpy as np
import matplotlib.pyplot as plt
import os
import cv2
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Step 1: Load and preprocess the data (flat structure)
def load_data(data_dir, img_size):
    data = []
    labels = []
    classes = ['tumor', 'no_tumor']  # Define classes manually

    for img_name in os.listdir(data_dir):
        img_path = os.path.join(data_dir, img_name)
        if os.path.isfile(img_path):  # Ensure it's a valid file
            try:
                # Determine the label from the filename
                if 'y' in img_name.lower():
                    labels.append(0)  # Label for 'tumor'
                elif 'n' in img_name.lower():
                    labels.append(1)  # Label for 'no_tumor'
                else:
                    print(f"Skipping file with unknown label: {img_name}")
                    continue

                # Read and preprocess the image
                img = cv2.imread(img_path)
                img = cv2.resize(img, (img_size, img_size)) / 255.0  # Normalize pixel values
                data.append(img)

            except Exception as e:
                print(f"Error processing {img_path}: {e}")

    return np.array(data), np.array(labels), classes

# Define paths and parameters
data_dir = r'C:\Users\Shubham Dutta\Downloads\Brain_Tumor_Datasets_New\training'  # Update with your dataset path
img_size = 128

# Load dataset
X, y, classes = load_data(data_dir, img_size)

# Verify the loaded data
num_classes = len(classes)
print(f"Number of classes: {num_classes}")
print(f"Classes: {classes}")

# One-hot encode the labels
y = to_categorical(y, num_classes=num_classes)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 2: Augment the data
datagen = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    fill_mode="nearest"
)
datagen.fit(X_train)

# Step 3: Build the CNN model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(img_size, img_size, 3)),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(num_classes, activation='softmax')  # Output matches number of classes
])
# Compile the model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Step 4: Train the model
history = model.fit(
    datagen.flow(X_train, y_train, batch_size=32),
    epochs=5,
    validation_data=(X_test, y_test)
)

# Step 5: Evaluate the model
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=2)
print(f"Test Accuracy: {test_accuracy*100:.2f}%")

# Step 6: Visualize training results
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.legend()
plt.title("Model Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.show()

plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.legend()
plt.title("Model Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.show()

# Step 7: Make Predictions
def predict_image(image_path, model, img_size, classes):
    img = cv2.imread(image_path)
    # **Apply CLAHE and resize during prediction**
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    img = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    img = cv2.resize(img, (img_size, img_size)) / 255.0
    img = np.expand_dims(img, axis=0)  # Add batch dimension
    prediction = model.predict(img)
    return classes[np.argmax(prediction)]

# Test prediction
image_path = r'C:\Users\Shubham Dutta\Downloads\Brain_Tumor_Detection\pred\pred12.jpg'
result = predict_image(image_path, model, img_size, classes)
print(f"Prediction: {result}")
