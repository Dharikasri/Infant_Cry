import os
import librosa
import soundfile as sf
import numpy as np
from math import ceil

dataset_folder = r"D:\InfantCryProject\Baby Cry Dataset"

target_count = 200  # Target files per class

augmentation_methods = [
    ("noise", lambda y, sr: y + 0.005 * np.random.randn(len(y))),
    ("pitch_up", lambda y, sr: librosa.effects.pitch_shift(y, sr=sr, n_steps=2)),
    ("pitch_down", lambda y, sr: librosa.effects.pitch_shift(y, sr=sr, n_steps=-2)),
    ("stretch_fast", lambda y, sr: librosa.effects.time_stretch(y, rate=1.1)),
    ("stretch_slow", lambda y, sr: librosa.effects.time_stretch(y, rate=0.9)),
]

print("🔍 Checking class counts...")

for cls in os.listdir(dataset_folder):
    class_folder = os.path.join(dataset_folder, cls)
    if not os.path.isdir(class_folder):
        continue

    files = [f for f in os.listdir(class_folder) if f.endswith(".wav")]
    current_count = len(files)

    print(f"{cls}: {current_count} files")

    if current_count >= target_count:
        print(f"✅ {cls} already has enough files, skipping.\n")
        continue

    needed = target_count - current_count
    print(f"➡️ Need to add {needed} new files to: {cls}")

    index = 0
    while needed > 0:
        file_name = files[index % len(files)]
        file_path = os.path.join(class_folder, file_name)

        y, sr = librosa.load(file_path, sr=None)

        for aug_name, aug_fn in augmentation_methods:
            if needed <= 0:
                break

            try:
                y_aug = aug_fn(y, sr)
                out_file = os.path.join(class_folder, f"{file_name[:-4]}_{aug_name}_{needed}.wav")
                sf.write(out_file, y_aug, sr)
                needed -= 1
            except:
                pass

        index += 1

    print(f"✅ Finished augmenting: {cls}\n")

print("\n🎉 Smart augmentation complete!")
