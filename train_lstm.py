import os
import numpy as np
import librosa
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.utils import class_weight
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    precision_score, recall_score, f1_score, roc_curve, auc
)
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# ---------------- CONFIG ----------------
DATASET_SPLIT = r"D:\InfantCryProject\Baby Cry Dataset Split"
MODEL_DIR = r"D:\infant_backend\models"
LSTM_MODEL_PATH = os.path.join(MODEL_DIR, "lstm_model.keras")
SAMPLES = 22050 * 3  # 3 seconds
MFCC_FEATURES = 40
EPOCHS = 50
BATCH_SIZE = 32
MAX_LEN = 130  # number of time steps (adjust based on your MFCCs)
os.makedirs(MODEL_DIR, exist_ok=True)
# ---------------------------------------

# ---------- DATA LOADING ----------
def load_data(split_folder):
    X, y = [], []
    labels = sorted(os.listdir(split_folder))
    for label in labels:
        label_path = os.path.join(split_folder, label)
        if not os.path.isdir(label_path):
            continue
        for file in os.listdir(label_path):
            if file.lower().endswith(".wav"):
                file_path = os.path.join(label_path, file)
                audio, sr = librosa.load(file_path, sr=22050, duration=3)
                if len(audio) < SAMPLES:
                    audio = np.pad(audio, (0, SAMPLES - len(audio)))
                else:
                    audio = audio[:SAMPLES]

                mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=MFCC_FEATURES).T
                # Pad or truncate to MAX_LEN
                if mfcc.shape[0] < MAX_LEN:
                    pad_width = MAX_LEN - mfcc.shape[0]
                    mfcc = np.pad(mfcc, ((0, pad_width), (0,0)), mode='constant')
                else:
                    mfcc = mfcc[:MAX_LEN, :]
                X.append(mfcc)
                y.append(label)
    return np.array(X), np.array(y)

X_train, y_train = load_data(os.path.join(DATASET_SPLIT, "train"))
X_val, y_val = load_data(os.path.join(DATASET_SPLIT, "val"))

# ---------- NORMALIZATION ----------
train_mfcc_mean = np.mean(X_train, axis=(0,1))
train_mfcc_std = np.std(X_train, axis=(0,1))
X_train = (X_train - train_mfcc_mean) / (train_mfcc_std + 1e-6)
X_val = (X_val - train_mfcc_mean) / (train_mfcc_std + 1e-6)

# ---------- LABEL ENCODING ----------
le = LabelEncoder()
y_train_enc = to_categorical(le.fit_transform(y_train))
y_val_enc = to_categorical(le.transform(y_val))
labels = le.classes_

# ---------- CLASS WEIGHTS ----------
y_integers = np.argmax(y_train_enc, axis=1)
cw = class_weight.compute_class_weight('balanced', classes=np.unique(y_integers), y=y_integers)
class_weights = dict(enumerate(cw))
print("Class weights:", class_weights)

# ---------- BUILD LSTM MODEL ----------
model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(MAX_LEN, MFCC_FEATURES)),
    Dropout(0.3),
    LSTM(128),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(len(labels), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# ---------- TRAIN ----------
history = model.fit(
    X_train, y_train_enc,
    validation_data=(X_val, y_val_enc),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weights
)

# ---------- SAVE MODEL & STATS ----------
model.save(LSTM_MODEL_PATH)
np.save(os.path.join(MODEL_DIR, "lstm_mfcc_mean.npy"), train_mfcc_mean)
np.save(os.path.join(MODEL_DIR, "lstm_mfcc_std.npy"), train_mfcc_std)
print(f"LSTM model saved at: {LSTM_MODEL_PATH}")

# ---------- PREDICTIONS ----------
y_val_pred_prob = model.predict(X_val)
y_val_pred = np.argmax(y_val_pred_prob, axis=1)
y_val_true = np.argmax(y_val_enc, axis=1)

# ---------- METRICS ----------
# Overall accuracy
overall_acc = accuracy_score(y_val_true, y_val_pred)
print(f"Overall Accuracy: {overall_acc:.4f}")

# Per-class precision, recall, f1-score, support
precision = precision_score(y_val_true, y_val_pred, average=None)
recall = recall_score(y_val_true, y_val_pred, average=None)
f1 = f1_score(y_val_true, y_val_pred, average=None)
support = np.bincount(y_val_true)

metrics_df = pd.DataFrame({
    "Class": labels,
    "Precision": precision,
    "Recall": recall,
    "F1-Score": f1,
    "Support": support
})
metrics_df.to_csv(os.path.join(MODEL_DIR, "lstm_metrics_per_class.csv"), index=False)
print(metrics_df)

# ---------- CLASSIFICATION REPORT ----------
report = classification_report(y_val_true, y_val_pred, target_names=labels, output_dict=True)
report_df = pd.DataFrame(report).transpose()
report_df.to_csv(os.path.join(MODEL_DIR, "lstm_classification_report.csv"), index=True)
print("\n✅ Classification report saved.")

# ---------- CONFUSION MATRIX ----------
cm = confusion_matrix(y_val_true, y_val_pred)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels, cmap='Blues')
plt.xlabel('Predicted'); plt.ylabel('Actual'); plt.title('LSTM Confusion Matrix')
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "lstm_confusion_matrix.png"))
plt.close()

# ---------- TRAINING CURVES ----------
plt.figure(figsize=(8,4))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('LSTM Accuracy')
plt.xlabel('Epoch'); plt.ylabel('Accuracy')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "lstm_accuracy.png"))
plt.close()

plt.figure(figsize=(8,4))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('LSTM Loss')
plt.xlabel('Epoch'); plt.ylabel('Loss')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "lstm_loss.png"))
plt.close()

# ---------- ROC CURVES ----------
plt.figure(figsize=(10,8))
for i, class_name in enumerate(labels):
    fpr, tpr, _ = roc_curve(y_val_enc[:, i], y_val_pred_prob[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{class_name} (AUC={roc_auc:.2f})")

plt.plot([0,1],[0,1],'k--')
plt.title("LSTM ROC Curves")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "lstm_roc_curves.png"))
plt.close()

print("\n✅ LSTM training and evaluation completed. All metrics, plots, and model saved.")
