import os
import numpy as np
import sys
sys.path.append(r"D:\infant_backend")   # keep same path as your project
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from utils import extract_features
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.utils import class_weight

# ---------- CONFIG ----------
DATASET_SPLIT = r"D:\InfantCryProject\Baby Cry Dataset Split"
MODEL_DIR = r"D:\infant_backend\models"
ANN_MODEL_PATH = os.path.join(MODEL_DIR, "ann_model.keras")
SAMPLES = 22050 * 3
MFCC_FEATURES = 40
EPOCHS = 50
BATCH_SIZE = 32
# ----------------------------

os.makedirs(MODEL_DIR, exist_ok=True)

def load_data(split_folder):
    X = []
    y = []
    labels = sorted(os.listdir(split_folder))
    for label in labels:
        label_path = os.path.join(split_folder, label)
        if not os.path.isdir(label_path):
            continue
        for file in os.listdir(label_path):
            if file.lower().endswith(".wav"):
                file_path = os.path.join(label_path, file)
                features = extract_features(file_path, max_len=SAMPLES, normalize=False)
                X.append(features)
                y.append(label)
    return np.array(X), np.array(y)

# Load train/val
X_train, y_train = load_data(os.path.join(DATASET_SPLIT, "train"))
X_val, y_val = load_data(os.path.join(DATASET_SPLIT, "val"))

# compute mean/std per MFCC coefficient exactly like before
train_mfcc_mean = np.mean(X_train, axis=(0, 2))  # shape (40,)
train_mfcc_std = np.std(X_train, axis=(0, 2))    # shape (40,)

# normalize
X_train = (X_train - train_mfcc_mean[:, np.newaxis]) / (train_mfcc_std[:, np.newaxis] + 1e-8)
X_val = (X_val - train_mfcc_mean[:, np.newaxis]) / (train_mfcc_std[:, np.newaxis] + 1e-8)

# Flatten MFCCs for ANN input: (n_samples, 40 * time_steps)
n_time_steps = X_train.shape[2]
X_train_flat = X_train.reshape((X_train.shape[0], MFCC_FEATURES * n_time_steps))
X_val_flat = X_val.reshape((X_val.shape[0], MFCC_FEATURES * n_time_steps))

# Encode labels
le = LabelEncoder()
y_train_enc = to_categorical(le.fit_transform(y_train))
y_val_enc = to_categorical(le.transform(y_val))
label_names = le.classes_

# Optional: compute class weights (helps if imbalance)
y_integers = np.argmax(y_train_enc, axis=1)
cw = class_weight.compute_class_weight("balanced", classes=np.unique(y_integers), y=y_integers)
class_weights = dict(enumerate(cw))

print("Shapes:", X_train_flat.shape, y_train_enc.shape)
print("Number of classes:", y_train_enc.shape[1])
print("Class weights:", class_weights)

# Build ANN model
model = Sequential([
    Dense(512, activation='relu', input_shape=(X_train_flat.shape[1],)),
    BatchNormalization(),
    Dropout(0.4),

    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.35),

    Dense(128, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),

    Dense(y_train_enc.shape[1], activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# Callbacks
callbacks = [
    EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6),
    ModelCheckpoint(os.path.join(MODEL_DIR, "ann_best.keras"), save_best_only=True, monitor='val_loss')
]

history = model.fit(
    X_train_flat, y_train_enc,
    validation_data=(X_val_flat, y_val_enc),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    class_weight=class_weights
)

# Save final model and normalization stats
model.save(ANN_MODEL_PATH)
np.save(os.path.join(MODEL_DIR, "mfcc_mean.npy"), train_mfcc_mean)
np.save(os.path.join(MODEL_DIR, "mfcc_std.npy"), train_mfcc_std)
print(f"ANN model saved at: {ANN_MODEL_PATH}")

# Plot training curves
plt.figure(figsize=(8,4))
plt.plot(history.history['accuracy'], label='train_acc')
plt.plot(history.history['val_accuracy'], label='val_acc')
plt.title('ANN Accuracy')
plt.xlabel('epoch')
plt.ylabel('accuracy')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "ann_accuracy.png"))
plt.close()

plt.figure(figsize=(8,4))
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.title('ANN Loss')
plt.xlabel('epoch')
plt.ylabel('loss')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "ann_loss.png"))
plt.close()

# Evaluate & save classification report
y_val_pred = model.predict(X_val_flat)
y_val_pred_labels = np.argmax(y_val_pred, axis=1)
y_val_true_labels = np.argmax(y_val_enc, axis=1)

cm = confusion_matrix(y_val_true_labels, y_val_pred_labels)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=label_names, yticklabels=label_names, cmap='Blues')
plt.xlabel('Predicted'); plt.ylabel('Actual'); plt.title('ANN Confusion Matrix'); plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "ann_confusion_matrix.png"))
plt.close()

report_dict = classification_report(y_val_true_labels, y_val_pred_labels, target_names=label_names, output_dict=True)
report_df = pd.DataFrame(report_dict).transpose()
csv_path = os.path.join(MODEL_DIR, "ann_classification_report.csv")
report_df.to_csv(csv_path, index=True)
print(f"ANN classification report saved at: {csv_path}")
# -----------------------------
#  SAVE EXTRA ANN GRAPHS + PDF
# -----------------------------
import io
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from sklearn.metrics import precision_recall_fscore_support, roc_curve, auc

REPORT_DIR = r"D:\infant_backend\report"
os.makedirs(REPORT_DIR, exist_ok=True)
MODEL_DIR = MODEL_DIR  # uses existing MODEL_DIR from script
PDF_PATH = os.path.join(REPORT_DIR, "ann_report.pdf")

# ---- 1) Save Accuracy & Loss (already saved as ann_accuracy.png / ann_loss.png in earlier script)
acc_path = os.path.join(MODEL_DIR, "ann_accuracy.png")
loss_path = os.path.join(MODEL_DIR, "ann_loss.png")

# If not saved yet, create them now (safe to re-create)
if not os.path.exists(acc_path):
    plt.figure(figsize=(8,4))
    plt.plot(history.history.get('accuracy', []), label='Train Acc')
    plt.plot(history.history.get('val_accuracy', []), label='Val Acc')
    plt.legend(); plt.title("ANN Accuracy"); plt.xlabel("Epoch")
    plt.tight_layout(); plt.savefig(acc_path); plt.close()

if not os.path.exists(loss_path):
    plt.figure(figsize=(8,4))
    plt.plot(history.history.get('loss', []), label='Train Loss')
    plt.plot(history.history.get('val_loss', []), label='Val Loss')
    plt.legend(); plt.title("ANN Loss"); plt.xlabel("Epoch")
    plt.tight_layout(); plt.savefig(loss_path); plt.close()

# ---- 2) Confusion matrix (saved as ann_confusion_matrix.png)
cm_path = os.path.join(MODEL_DIR, "ann_confusion_matrix.png")
cm = confusion_matrix(y_val_true_labels, y_val_pred_labels)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=label_names, yticklabels=label_names, cmap='Blues')
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("ANN Confusion Matrix")
plt.tight_layout(); plt.savefig(cm_path); plt.close()

# ---- 3) Per-class accuracy, F1, support, precision/recall
precision, recall, f1, support = precision_recall_fscore_support(
    y_val_true_labels, y_val_pred_labels, labels=range(len(label_names)), zero_division=0
)

# Per-class accuracy (diagonal / row sum)
per_class_acc = cm.diagonal() / cm.sum(axis=1)
per_class_acc_path = os.path.join(MODEL_DIR, "ann_per_class_accuracy.png")
plt.figure(figsize=(8,5))
plt.bar(label_names, per_class_acc)
plt.xticks(rotation=45, ha='right')
plt.title("Per-Class Accuracy"); plt.tight_layout(); plt.savefig(per_class_acc_path); plt.close()

f1_path = os.path.join(MODEL_DIR, "ann_f1_scores.png")
plt.figure(figsize=(8,5))
plt.bar(label_names, f1)
plt.xticks(rotation=45, ha='right')
plt.title("F1 Score per Class"); plt.tight_layout(); plt.savefig(f1_path); plt.close()

support_path = os.path.join(MODEL_DIR, "ann_class_support.png")
plt.figure(figsize=(8,5))
plt.bar(label_names, support)
plt.xticks(rotation=45, ha='right')
plt.title("Support (Samples per Class)"); plt.tight_layout(); plt.savefig(support_path); plt.close()

prec_recall_path = os.path.join(MODEL_DIR, "ann_precision_recall.png")
x = np.arange(len(label_names))
width = 0.35
plt.figure(figsize=(10,6))
plt.bar(x - width/2, precision, width, label='Precision')
plt.bar(x + width/2, recall, width, label='Recall')
plt.xticks(x, label_names, rotation=45, ha='right')
plt.title("Precision vs Recall"); plt.legend(); plt.tight_layout(); plt.savefig(prec_recall_path); plt.close()

# ---- 4) ROC Curve (one-vs-rest). Requires y_val_enc (one-hot) and y_val_pred (probabilities)
roc_path = os.path.join(MODEL_DIR, "ann_roc_curve.png")
plt.figure(figsize=(10,8))
# If you have y_val_enc available (one-hot), use it. Otherwise rebuild from y_val_true_labels
if 'y_val_enc' in globals():
    y_true_onehot = y_val_enc
else:
    from tensorflow.keras.utils import to_categorical
    y_true_onehot = to_categorical(y_val_true_labels, num_classes=len(label_names))

for i, cname in enumerate(label_names):
    try:
        fpr, tpr, _ = roc_curve(y_true_onehot[:, i], y_val_pred[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{cname} (AUC={roc_auc:.2f})")
    except Exception:
        # in case some class has no positive samples
        pass

plt.plot([0,1], [0,1], 'k--')
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.title("ROC Curve (One-vs-Rest)")
plt.legend(loc='lower right'); plt.tight_layout(); plt.savefig(roc_path); plt.close()

# ---- 5) Save classification report (CSV/text)
report_dict = classification_report(y_val_true_labels, y_val_pred_labels, target_names=label_names, output_dict=True)
report_df = pd.DataFrame(report_dict).transpose()
report_csv = os.path.join(MODEL_DIR, "ann_classification_report.csv")
report_df.to_csv(report_csv, index=True)

# ---- 6) Capture model summary as text
stream = io.StringIO()
model.summary(print_fn=lambda x: stream.write(x + "\n"))
model_summary_str = stream.getvalue()
stream.close()

# ---- 7) Build PDF (include model summary + all graphs)
styles = getSampleStyleSheet()
doc = SimpleDocTemplate(PDF_PATH, pagesize=A4)
story = []

story.append(Paragraph("<b>ANN Model Report - Infant Cry Classification</b>", styles["Title"]))
story.append(Spacer(1, 12))

story.append(Paragraph("<b>Model Summary</b>", styles["Heading2"]))
# add model summary as preformatted text
story.append(Paragraph("<pre>%s</pre>" % (model_summary_str.replace("<","&lt;").replace(">","&gt;")), styles["Code"] if "Code" in getSampleStyleSheet() else styles["Normal"]))
story.append(Spacer(1, 10))

# Add graphs helper
def add_graph_to_story(title, fname, w=5*inch, h=3*inch):
    path = os.path.join(MODEL_DIR, fname)
    if os.path.exists(path):
        story.append(Paragraph(title, styles["Heading2"]))
        story.append(Image(path, width=w, height=h))
        story.append(Spacer(1, 12))

# Add graphs (same order as CNN)
add_graph_to_story("Training vs Validation Accuracy", os.path.basename(acc_path), 5*inch, 3*inch)
add_graph_to_story("Training vs Validation Loss", os.path.basename(loss_path), 5*inch, 3*inch)
add_graph_to_story("Confusion Matrix", os.path.basename(cm_path), 5*inch, 3*inch)
add_graph_to_story("Per-Class Accuracy", os.path.basename(per_class_acc_path), 5*inch, 3*inch)
add_graph_to_story("F1 Score per Class", os.path.basename(f1_path), 5*inch, 3*inch)
add_graph_to_story("Support (Samples per Class)", os.path.basename(support_path), 5*inch, 3*inch)
add_graph_to_story("Precision vs Recall", os.path.basename(prec_recall_path), 6*inch, 3*inch)
add_graph_to_story("ROC Curve (One-vs-Rest)", os.path.basename(roc_path), 6*inch, 4*inch)

# Classification report text
report_text = classification_report(y_val_true_labels, y_val_pred_labels, target_names=label_names)
story.append(Paragraph("Classification Report", styles["Heading2"]))
# keep formatting with <pre>
story.append(Paragraph("<pre>%s</pre>" % report_text, styles["Normal"]))
story.append(Spacer(1, 12))
story.append(Paragraph(f"CSV saved at: {report_csv}", styles["Normal"]))

# Build and save PDF
doc.build(story)
print("\n✅ ANN PDF report created at:", PDF_PATH)
print("Files created in model dir:", MODEL_DIR)


