import os
import random
import shutil
import librosa
import numpy as np
import soundfile as sf

# ----------------------------
# Configuration
# ----------------------------
DATASET_DIR = r"D:\InfantCryProject\Baby Cry Dataset"  # Original dataset folder
BALANCED_DIR = r"D:\InfantCryProject\balanced_dataset"  # Where balanced dataset will be saved
TARGET_COUNT = 382           # Target number of files per class


# Ensure output directory exists
os.makedirs(BALANCED_DIR, exist_ok=True)

# ----------------------------
# Helper functions
# ----------------------------
def add_noise(y, noise_factor=0.005):
    noise = np.random.randn(len(y))
    y_noisy = y + noise_factor * noise
    return y_noisy

def pitch_shift(y, sr, n_steps):
    # librosa.effects.pitch_shift requires y, sr, n_steps
    return librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)



def change_speed(y, speed_factor):
    # librosa.effects.time_stretch requires rate parameter
    return librosa.effects.time_stretch(y, rate=speed_factor)


def save_file(y, sr, out_path):
    sf.write(out_path, y_aug, sr)

# ----------------------------
# Balance dataset
# ----------------------------
for cls in os.listdir(DATASET_DIR):
    cls_path = os.path.join(DATASET_DIR, cls)
    if not os.path.isdir(cls_path):
        continue

    files = os.listdir(cls_path)
    files_count = len(files)
    os.makedirs(os.path.join(BALANCED_DIR, cls), exist_ok=True)

    # Copy original files
    for f in files:
        src = os.path.join(cls_path, f)
        dst = os.path.join(BALANCED_DIR, cls, f)
        shutil.copyfile(src, dst)

    # Augment if needed
    while len(os.listdir(os.path.join(BALANCED_DIR, cls))) < TARGET_COUNT:
        f = random.choice(files)
        src = os.path.join(cls_path, f)
        y, sr = librosa.load(src, sr=None)

        # Random augmentation
        choice = random.choice(["noise", "pitch", "speed"])
        if choice == "noise":
            y_aug = add_noise(y)
        elif choice == "pitch":
            n_steps = random.uniform(-2, 2)
            y_aug = pitch_shift(y, sr, n_steps)
        else:  # speed
            speed_factor = random.uniform(0.9, 1.1)
            y_aug = change_speed(y, speed_factor)

        # Save augmented file
        out_name = f"aug_{random.randint(1000,9999)}_{f}"
        out_path = os.path.join(BALANCED_DIR, cls, out_name)
        sf.write(out_path, y_aug, sr)

print("Dataset balanced successfully!")
