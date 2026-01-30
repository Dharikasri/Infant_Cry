import os
import subprocess
import librosa
import soundfile as sf
import numpy as np
import random
import shutil

# -----------------------
# Configuration
# -----------------------
DATASET_FOLDER = r"D:\InfantCryProject\Baby Cry Dataset"
AUGMENTED_FOLDER = r"D:\InfantCryProject\Baby Cry Dataset Balanced"
TARGET_COUNT = 382  # equal to your largest class ('hungry')

# Full path to ffmpeg.exe
FFMPEG_PATH = r"C:\Program Files\Ffmpeg\ffmpeg-8.0-essentials_build\bin\ffmpeg.exe"

# -----------------------
# Step 1: Convert .3gp to .wav
# -----------------------
def convert_3gp_to_wav():
    for root, dirs, files in os.walk(DATASET_FOLDER):
        for file in files:
            if file.endswith(".3gp"):
                src_path = os.path.join(root, file)
                dst_path = os.path.splitext(src_path)[0] + ".wav"
                if not os.path.exists(dst_path):
                    try:
                        subprocess.run([FFMPEG_PATH, "-y", "-i", src_path, dst_path],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        print(f"Converted {file} → {os.path.basename(dst_path)}")
                    except FileNotFoundError:
                        print("ERROR: ffmpeg not found. Check FFMPEG_PATH.")

# -----------------------
# Step 2: Augmentation functions
# -----------------------
def pitch_shift(y, sr, n_steps=None):
    if n_steps is None:
        n_steps = random.uniform(-2, 2)
    # correct way in librosa >=0.10
    return librosa.effects.pitch_shift(y=y, sr=sr, n_steps=n_steps)

def change_speed(y, speed_factor=None):
    if speed_factor is None:
        speed_factor = random.uniform(0.9, 1.1)
    return librosa.effects.time_stretch(y, rate=speed_factor)

# -----------------------
# Step 3: Balance dataset
# -----------------------
def balance_dataset():
    os.makedirs(AUGMENTED_FOLDER, exist_ok=True)

    for label in os.listdir(DATASET_FOLDER):
        label_path = os.path.join(DATASET_FOLDER, label)
        if not os.path.isdir(label_path):
            continue

        files = [f for f in os.listdir(label_path) if f.endswith(".wav")]
        augmented_label_path = os.path.join(AUGMENTED_FOLDER, label)
        os.makedirs(augmented_label_path, exist_ok=True)

        # Copy original files
        for f in files:
            shutil.copy2(os.path.join(label_path, f), os.path.join(augmented_label_path, f))

        # Augment until we reach TARGET_COUNT
        while len(os.listdir(augmented_label_path)) < TARGET_COUNT:
            file_to_augment = random.choice(files)
            src_path = os.path.join(label_path, file_to_augment)
            
            try:
                y, sr = librosa.load(src_path, sr=None)
            except Exception as e:
                print(f"Skipping {file_to_augment} due to load error: {e}")
                continue

            # Apply random augmentation
            if random.random() < 0.5:
                y_aug = pitch_shift(y, sr)
            else:
                y_aug = change_speed(y)

            # Save augmented file
            base = os.path.splitext(file_to_augment)[0]
            new_filename = f"{base}_aug_{random.randint(1000,9999)}.wav"
            out_path = os.path.join(augmented_label_path, new_filename)
            try:
                sf.write(out_path, y_aug, sr)
                print(f"Augmented {file_to_augment} → {new_filename}")
            except Exception as e:
                print(f"Failed to save {new_filename}: {e}")

# -----------------------
# Run everything
# -----------------------
if __name__ == "__main__":
    print("Converting .3gp → .wav ...")
    convert_3gp_to_wav()
    print("Balancing dataset with augmentations ...")
    balance_dataset()
    print("All done! Dataset ready at:", AUGMENTED_FOLDER)
