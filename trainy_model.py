import os
import numpy as np
import sys
sys.path.append(r"D:\infant_backend")
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from utils import extract_features
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from sklearn.metrics import roc_curve, auc

DATASET_SPLIT = r"D:\InfantCryProject\Baby Cry Dataset Split"
MODEL_PATH = r"D:\infant_backend\models\cry_model.keras"
SAMPLES = 22050 * 3
MFCC_FEATURES = 40

print(os.listdir(r"D:\InfantCryProject\Baby Cry Dataset Split\train"))
exit()


def load_data(split_folder):
    X = []
    y = []
    labels = sorted(os.listdir(split_folder))
    for label in labels:
        label_path = os.path.join(split_folder, label)
        if not os.path.isdir(label_path):
            continue
        for file in os.listdir(label_path):
            if file.endswith(".wav"):
                file_path = os.path.join(label_path, file)
                features = extract_features(file_path, max_len=SAMPLES, normalize=False)
                X.append(features)
                y.append(label)
    return np.array(X), np.array(y)

# Load training and validation data
X_train, y_train = load_data(os.path.join(DATASET_SPLIT, "train"))
X_val, y_val = load_data(os.path.join(DATASET_SPLIT, "val"))

# Correctly compute mean and std per MFCC coefficient across samples and time frames
train_mfcc_mean = np.mean(X_train, axis=(0, 2))  # shape: (40,)
train_mfcc_std = np.std(X_train, axis=(0, 2))    # shape: (40,)
print("Train MFCC mean shape:", train_mfcc_mean.shape)
print("Train MFCC std shape:", train_mfcc_std.shape)

# Normalize data per coefficient
# (Broadcast mean/std on time axis)
X_train = (X_train - train_mfcc_mean[:, np.newaxis]) / (train_mfcc_std[:, np.newaxis] + 1e-6)
X_val = (X_val - train_mfcc_mean[:, np.newaxis]) / (train_mfcc_std[:, np.newaxis] + 1e-6)

# Encode labels
le = LabelEncoder()
y_train = to_categorical(le.fit_transform(y_train))
y_val = to_categorical(le.transform(y_val))

# Reshape for CNN input (add channel dimension)
X_train = X_train[..., np.newaxis]
X_val = X_val[..., np.newaxis]

print("Shapes:", X_train.shape, y_train.shape)

# Build model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=X_train.shape[1:]),
    BatchNormalization(),
    MaxPooling2D((2,2)),
    Dropout(0.3),

    Conv2D(64, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2,2)),
    Dropout(0.3),

    Conv2D(128, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2,2)),
    Dropout(0.3),

    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.3),
    Dense(y_train.shape[1], activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# Train model
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=32
)
# ======== 📊 PLOT TRAINING CURVES (ACCURACY & LOSS) ========

MODEL_DIR = os.path.dirname(MODEL_PATH)

# Accuracy Curve
plt.figure(figsize=(8,4))
plt.plot(history.history['accuracy'], label='train_acc')
plt.plot(history.history['val_accuracy'], label='val_acc')
plt.title('CNN Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "cnn_accuracy.png"))
plt.close()

# Loss Curve
plt.figure(figsize=(8,4))
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.title('CNN Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "cnn_loss.png"))
plt.close()

print("\n📈 Training graphs saved:")
print(os.path.join(MODEL_DIR, "cnn_accuracy.png"))
print(os.path.join(MODEL_DIR, "cnn_loss.png"))

# Save model and the correct MFCC normalization stats
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
model.save(MODEL_PATH)
np.save(os.path.join(os.path.dirname(MODEL_PATH), "mfcc_mean.npy"), train_mfcc_mean)
np.save(os.path.join(os.path.dirname(MODEL_PATH), "mfcc_std.npy"), train_mfcc_std)

print(f"Model saved at: {MODEL_PATH}")
print("MFCC mean & std saved in the same folder")

# Evaluate model
y_val_pred = model.predict(X_val)
y_val_pred_labels = np.argmax(y_val_pred, axis=1)
y_val_true_labels = np.argmax(y_val, axis=1)

label_names = le.classes_

cm = confusion_matrix(y_val_true_labels, y_val_pred_labels)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=label_names, yticklabels=label_names, cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')

cm_path = os.path.join(MODEL_DIR, "cnn_confusion_matrix.png")
plt.tight_layout()
plt.savefig(cm_path)
plt.close()
print("Saved:", cm_path)


print("\nClassification Report:")
print(classification_report(y_val_true_labels, y_val_pred_labels, target_names=label_names))

report_dict = classification_report(
    y_val_true_labels,
    y_val_pred_labels,
    target_names=label_names,
    output_dict=True
)
report_df = pd.DataFrame(report_dict).transpose()
csv_path = os.path.join(os.path.dirname(MODEL_PATH), "classification_report.csv")
report_df.to_csv(csv_path, index=True)
print(f"\n✅ Classification report saved at: {csv_path}")

# ============================
# 📊 EXTRA GRAPHS FOR REPORT
# ============================

# Load report dictionary again
report = report_dict

# CLASS NAMES
classes = label_names

# ---- 1️⃣ PER-CLASS ACCURACY ----
class_accuracy = [report[c]["recall"] for c in classes]  # recall = per-class accuracy

plt.figure(figsize=(8,5))
plt.bar(classes, class_accuracy)
plt.title("Per-Class Accuracy")
plt.xlabel("Class")
plt.ylabel("Accuracy")
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "per_class_accuracy.png"))
plt.close()


# ---- 2️⃣ F1-SCORE GRAPH ----
f1_scores = [report[c]["f1-score"] for c in classes]

plt.figure(figsize=(8,5))
plt.bar(classes, f1_scores)
plt.title("F1 Score per Class")
plt.xlabel("Class")
plt.ylabel("F1 Score")
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "f1_scores.png"))
plt.close()


# ---- 3️⃣ SUPPORT GRAPH (Number of samples per class) ----
support = [report[c]["support"] for c in classes]

plt.figure(figsize=(8,5))
plt.bar(classes, support)
plt.title("Support (Samples per Class)")
plt.xlabel("Class")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "class_support.png"))
plt.close()


# ---- 4️⃣ PRECISION vs RECALL GRAPH ----
precision = [report[c]["precision"] for c in classes]
recall = [report[c]["recall"] for c in classes]

x = np.arange(len(classes))
width = 0.35

plt.figure(figsize=(10,6))
plt.bar(x - width/2, precision, width, label='Precision')
plt.bar(x + width/2, recall, width, label='Recall')
plt.title("Precision vs Recall")
plt.xlabel("Class")
plt.ylabel("Score")
plt.xticks(x, classes)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "precision_recall.png"))
plt.close()


# ---- 5️⃣ ONE VS REST ROC CURVE (Multi-Class) ----
from sklearn.metrics import roc_curve, auc

plt.figure(figsize=(10,8))
for i, c in enumerate(classes):
    fpr, tpr, _ = roc_curve(y_val[:, i], y_val_pred[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{c} (AUC = {roc_auc:.2f})")

plt.plot([0,1], [0,1], 'k--')  # diagonal reference line
plt.title("ROC Curve (One-vs-Rest)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "roc_curve.png"))
plt.close()

print("\n📊 Extra graphs saved:")
print("per_class_accuracy.png")
print("f1_scores.png")
print("class_support.png")
print("precision_recall.png")
print("roc_curve.png")

# ============================
# 📄 PDF REPORT (All Graphs)
# ============================

REPORT_PATH = r"D:\infant_backend\report\cnn_report.pdf"
REPORT_DIR = os.path.dirname(REPORT_PATH)
os.makedirs(REPORT_DIR, exist_ok=True)

styles = getSampleStyleSheet()
story = []

doc = SimpleDocTemplate(REPORT_PATH, pagesize=A4)

# Title
story.append(Paragraph("<b>CNN Model Report - Infant Cry Classification</b>", styles["Title"]))
story.append(Spacer(1, 20))


# ------------------------------
#  ADD ALL GRAPH IMAGES
# ------------------------------

def add_graph(title, filename):
    graph_path = os.path.join(MODEL_DIR, filename)
    if os.path.exists(graph_path):
        story.append(Paragraph(title, styles["Heading2"]))
        story.append(Image(graph_path, width=5*inch, height=3*inch))
        story.append(Spacer(1, 15))

# Basic graphs
add_graph("Training vs Validation Accuracy", "cnn_accuracy.png")
add_graph("Training vs Validation Loss", "cnn_loss.png")
add_graph("Confusion Matrix", "cnn_confusion_matrix.png")

# Extra graphs
add_graph("Per Class Accuracy", "per_class_accuracy.png")
add_graph("F1-score per Class", "f1_scores.png")
add_graph("Support per Class (Sample Count)", "class_support.png")
add_graph("Precision vs Recall per Class", "precision_recall.png")
add_graph("ROC Curve for Each Class", "roc_curve.png")


# ------------------------------
#  Classification Report Text
# ------------------------------

report_text = classification_report(
    y_val_true_labels,
    y_val_pred_labels,
    target_names=label_names
)

story.append(Paragraph("Classification Report", styles["Heading2"]))
story.append(Paragraph(f"<pre>{report_text}</pre>", styles["Normal"]))


# Build PDF
doc.build(story)

print("\n📄 PDF Report generated with ALL graphs!")
print("Saved at:", REPORT_PATH)

