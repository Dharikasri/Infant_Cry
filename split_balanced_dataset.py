import os
import random
import shutil

# -----------------------
# Configuration
# -----------------------
DATASET_FOLDER = r"D:\InfantCryProject\Baby Cry Dataset Balanced"
OUTPUT_FOLDER = r"D:\InfantCryProject\Baby Cry Dataset Split"
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SEED = 42  # For reproducibility

# -----------------------
# Create output folders
# -----------------------
splits = ['train', 'val', 'test']
for split in splits:
    split_path = os.path.join(OUTPUT_FOLDER, split)
    os.makedirs(split_path, exist_ok=True)

# -----------------------
# Split dataset while keeping classes balanced
# -----------------------
random.seed(SEED)

for label in os.listdir(DATASET_FOLDER):
    label_path = os.path.join(DATASET_FOLDER, label)
    if not os.path.isdir(label_path):
        continue

    files = [f for f in os.listdir(label_path) if f.endswith(".wav")]
    random.shuffle(files)

    # Calculate exact number of files per split
    n_total = len(files)
    n_train = int(n_total * TRAIN_RATIO)
    n_val = int(n_total * VAL_RATIO)
    n_test = n_total - n_train - n_val  # Remaining goes to test

    splits_files = {
        'train': files[:n_train],
        'val': files[n_train:n_train+n_val],
        'test': files[n_train+n_val:]
    }

    for split, split_files in splits_files.items():
        split_label_path = os.path.join(OUTPUT_FOLDER, split, label)
        os.makedirs(split_label_path, exist_ok=True)

        for f in split_files:
            src_path = os.path.join(label_path, f)
            dst_path = os.path.join(split_label_path, f)
            shutil.move(src_path, dst_path)  # MOVE files instead of copying
        print(f"{label} → {split}: {len(split_files)} files")

print("Balanced dataset split completed! Original folder is now empty.")
