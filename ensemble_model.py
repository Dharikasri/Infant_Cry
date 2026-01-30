import os
import numpy as np
import librosa
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    precision_score, recall_score, f1_score, roc_curve, auc
)
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch

# ---------------- CONFIG ----------------
DATASET_SPLIT = r"D:\InfantCryProject\Baby Cry Dataset Split"
MODEL_DIR = r"D:\infant_backend\models"
REPORT_DIR = r"D:\infant_backend\report"
os.makedirs(REPORT_DIR, exist_ok=True)

CNN_MODEL_PATH = os.path.join(MODEL_DIR, "cry_model.keras")
LSTM_MODEL_PATH = os.path.join(MODEL_DIR, "lstm_model.keras")
ANN_MODEL_PATH = os.path.join(MODEL_DIR, "ann_model.keras")

SAMPLES = 22050 * 3
MFCC_FEATURES = 40
MAX_LEN = 130  # LSTM time steps
# ---------------------------------------

# ---------- Load Models ----------
cnn_model = load_model(CNN_MODEL_PATH)
lstm_model = load_model(LSTM_MODEL_PATH)
ann_model = load_model(ANN_MODEL_PATH)

# ---------- Load MFCC Normalization ----------
cnn_mean = np.load(os.path.join(MODEL_DIR, "mfcc_mean.npy"))
cnn_std = np.load(os.path.join(MODEL_DIR, "mfcc_std.npy"))
lstm_mean = np.load(os.path.join(MODEL_DIR, "lstm_mfcc_mean.npy"))
lstm_std = np.load(os.path.join(MODEL_DIR, "lstm_mfcc_std.npy"))
ann_mean = np.load(os.path.join(MODEL_DIR, "mfcc_mean.npy"))
ann_std = np.load(os.path.join(MODEL_DIR, "mfcc_std.npy"))

# ---------- Load Data ----------
def load_data(split_folder):
    X_raw = []
    y = []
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
                if mfcc.shape[0] < MAX_LEN:
                    pad_width = MAX_LEN - mfcc.shape[0]
                    mfcc = np.pad(mfcc, ((0,pad_width),(0,0)), mode='constant')
                else:
                    mfcc = mfcc[:MAX_LEN, :]
                X_raw.append(mfcc)
                y.append(label)
    return np.array(X_raw), np.array(y)

X_val_raw, y_val = load_data(os.path.join(DATASET_SPLIT, "val"))

# ---------- Label Encoding ----------
le = LabelEncoder()
y_val_enc = to_categorical(le.fit_transform(y_val))
labels = le.classes_

# ---------- Preprocess for Each Model ----------
# --- CNN preprocessing fix ---
# Transpose to (samples, features, time_steps) to match mean/std
X_val_cnn = np.transpose(X_val_raw, (0,2,1))  # (samples, 40, 130)
X_val_cnn = (X_val_cnn - cnn_mean[:, np.newaxis]) / (cnn_std[:, np.newaxis] + 1e-6)
# Back to (samples, time_steps, features)
X_val_cnn = np.transpose(X_val_cnn, (0,2,1))
X_val_cnn = X_val_cnn[..., np.newaxis]  # add channel

# LSTM
X_val_lstm = (X_val_raw - lstm_mean) / (lstm_std + 1e-6)

# --- ANN preprocessing ---
X_val_ann = (X_val_raw - ann_mean[np.newaxis, np.newaxis, :]) / (ann_std[np.newaxis, np.newaxis, :] + 1e-6)
n_time_steps = X_val_ann.shape[1]
X_val_ann = X_val_ann.reshape((X_val_ann.shape[0], MFCC_FEATURES * n_time_steps))

# ---------- Predict Probabilities ----------
cnn_preds = cnn_model.predict(X_val_cnn)
lstm_preds = lstm_model.predict(X_val_lstm)
ann_preds = ann_model.predict(X_val_ann)

# ---------- Ensemble Prediction (Average) ----------
ensemble_probs = (cnn_preds + lstm_preds + ann_preds) / 3
ensemble_pred = np.argmax(ensemble_probs, axis=1)
y_true = np.argmax(y_val_enc, axis=1)

# ---------- Metrics ----------
overall_acc = accuracy_score(y_true, ensemble_pred)
precision = precision_score(y_true, ensemble_pred, average=None)
recall = recall_score(y_true, ensemble_pred, average=None)
f1 = f1_score(y_true, ensemble_pred, average=None)
support = np.bincount(y_true)

metrics_df = pd.DataFrame({
    "Class": labels,
    "Precision": precision,
    "Recall": recall,
    "F1-Score": f1,
    "Support": support
})
metrics_csv = os.path.join(REPORT_DIR, "ensemble_metrics_per_class.csv")
metrics_df.to_csv(metrics_csv, index=False)
print(metrics_df)
print(f"\nOverall Accuracy: {overall_acc:.4f}")

# Classification report
report_dict = classification_report(y_true, ensemble_pred, target_names=labels, output_dict=True)
report_csv = os.path.join(REPORT_DIR, "ensemble_classification_report.csv")
pd.DataFrame(report_dict).transpose().to_csv(report_csv, index=True)

# ---------- Confusion Matrix ----------
cm = confusion_matrix(y_true, ensemble_pred)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels, cmap='Blues')
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Ensemble Confusion Matrix")
cm_path = os.path.join(REPORT_DIR, "ensemble_confusion_matrix.png")
plt.savefig(cm_path)
plt.close()

# ---------- Per-class Accuracy Plot ----------
per_class_acc = cm.diagonal() / cm.sum(axis=1)
plt.figure(figsize=(8,5))
plt.bar(labels, per_class_acc)
plt.title("Per-class Accuracy")
plt.ylabel("Accuracy")
plt.tight_layout()
per_class_path = os.path.join(REPORT_DIR, "ensemble_per_class_accuracy.png")
plt.savefig(per_class_path)
plt.close()

# ---------- ROC Curves ----------
plt.figure(figsize=(10,8))
for i, cname in enumerate(labels):
    fpr, tpr, _ = roc_curve(y_val_enc[:, i], ensemble_probs[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{cname} (AUC={roc_auc:.2f})")
plt.plot([0,1],[0,1],'k--')
plt.title("Ensemble ROC Curves")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
roc_path = os.path.join(REPORT_DIR, "ensemble_roc_curves.png")
plt.savefig(roc_path)
plt.close()

# ---------- PDF Report ----------
PDF_PATH = os.path.join(REPORT_DIR, "ensemble_report.pdf")
styles = getSampleStyleSheet()
doc = SimpleDocTemplate(PDF_PATH, pagesize=A4)
story = []

story.append(Paragraph("<b>Ensemble Model Report - Infant Cry Classification</b>", styles["Title"]))
story.append(Spacer(1,12))

def add_graph(title, path):
    if os.path.exists(path):
        story.append(Paragraph(title, styles["Heading2"]))
        story.append(Image(path, width=5*inch, height=3*inch))
        story.append(Spacer(1,12))

add_graph("Confusion Matrix", cm_path)
add_graph("Per-class Accuracy", per_class_path)
add_graph("ROC Curves", roc_path)

# Classification report text
story.append(Paragraph("Classification Report", styles["Heading2"]))
report_text = classification_report(y_true, ensemble_pred, target_names=labels)
story.append(Paragraph(f"<pre>{report_text}</pre>", styles["Normal"]))

doc.build(story)
print(f"\n✅ Ensemble report PDF saved at: {PDF_PATH}")
print("All ensemble plots and CSV files saved in:", REPORT_DIR)
