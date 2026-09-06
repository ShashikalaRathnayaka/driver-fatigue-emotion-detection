import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# -----------------------------------------------
# REBUILD MODEL
# -----------------------------------------------
print("Loading model...")
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(7, activation='softmax')
])
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])
model.load_weights("emotion_model.keras")
print("Model loaded!")

EMOTION_LABELS = [
    "Angry", "Disgust", "Fear",
    "Happy", "Neutral", "Sad", "Surprise"
]

# -----------------------------------------------
# LOAD TEST DATA
# -----------------------------------------------
# You need the FER2013 test folder here
# Download from Kaggle and put in C:\driver_project\fer2013\test\
TEST_DIR = "fer2013/test"

if not os.path.exists(TEST_DIR):
    print("\nERROR: Test data folder not found!")
    print("Please download FER2013 dataset from Kaggle")
    print("and place the 'test' folder in C:\\driver_project\\fer2013\\test\\")
    exit()

print("Loading test data...")
test_gen = ImageDataGenerator(rescale=1./255)
test_data = test_gen.flow_from_directory(
    TEST_DIR,
    target_size=(48, 48),
    color_mode='grayscale',
    batch_size=64,
    class_mode='categorical',
    shuffle=False
)

# -----------------------------------------------
# GET PREDICTIONS
# -----------------------------------------------
print("Running predictions on test set...")
predictions = model.predict(test_data, verbose=1)
y_pred = np.argmax(predictions, axis=1)
y_true = test_data.classes

# -----------------------------------------------
# ACCURACY
# -----------------------------------------------
accuracy = accuracy_score(y_true, y_pred) * 100
print(f"\nTest Accuracy: {accuracy:.2f}%")

# -----------------------------------------------
# CLASSIFICATION REPORT
# -----------------------------------------------
print("\nClassification Report:")
print(classification_report(
    y_true, y_pred,
    target_names=EMOTION_LABELS
))

# -----------------------------------------------
# CONFUSION MATRIX
# -----------------------------------------------
print("Generating confusion matrix...")
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=EMOTION_LABELS,
    yticklabels=EMOTION_LABELS
)
plt.title('Confusion Matrix - Emotion Recognition CNN\nKIU Research 2026',
          fontsize=14, fontweight='bold')
plt.ylabel('Actual Emotion', fontsize=12)
plt.xlabel('Predicted Emotion', fontsize=12)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()
print("Confusion matrix saved as confusion_matrix.png")

# -----------------------------------------------
# PER CLASS ACCURACY BAR CHART
# -----------------------------------------------
per_class = cm.diagonal() / cm.sum(axis=1) * 100

plt.figure(figsize=(10, 6))
colors = ['#e74c3c' if acc < 50 else
          '#f39c12' if acc < 70 else
          '#2ecc71' for acc in per_class]
bars = plt.bar(EMOTION_LABELS, per_class, color=colors)
plt.title('Per-Class Accuracy - Emotion Recognition CNN\nKIU Research 2026',
          fontsize=14, fontweight='bold')
plt.ylabel('Accuracy (%)', fontsize=12)
plt.xlabel('Emotion Class', fontsize=12)
plt.ylim(0, 100)

for bar, acc in zip(bars, per_class):
    plt.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 1,
        f'{acc:.1f}%',
        ha='center', va='bottom',
        fontweight='bold', fontsize=10
    )

plt.axhline(y=accuracy, color='blue',
            linestyle='--', label=f'Overall: {accuracy:.1f}%')
plt.legend()
plt.tight_layout()
plt.savefig('per_class_accuracy.png', dpi=150)
plt.show()
print("Per-class accuracy chart saved!")

print("\nEvaluation complete!")
print(f"Overall Test Accuracy: {accuracy:.2f}%")
print("Files saved: confusion_matrix.png, per_class_accuracy.png")