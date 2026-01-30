import os
import librosa
import soundfile as sf
import numpy as np

dataset_folder = r"D:\InfantCryProject\Baby Cry Dataset"

underrepresented_classes = ["lonely", "scared"]

noise_factor = 0.005
pitch_steps = [-2, 2]
time_stretch_rates = [0.9, 1.1]

def add_noise(y, noise_factor=noise_factor):
    noise = np.random.randn(len(y))
    return y + noise_factor * noise

def apply_pitch_shift(y, sr, steps):
    return librosa.effects.pitch_shift(y=y, sr=sr, n_steps=steps)

def apply_time_stretch(y, rate):
    return librosa.effects.time_stretch(y=y, rate=rate)

for cls in underrepresented_classes:
    class_folder = os.path.join(dataset_folder, cls)
    if not os.path.exists(class_folder):
        print(f"Folder '{cls}' not found! Skipping...")
        continue

    files = [f for f in os.listdir(class_folder) if f.endswith(".wav")]
    print(f"Augmenting {len(files)} files in class '{cls}'...")

    for file_name in files:
        file_path = os.path.join(class_folder, file_name)
        y, sr = librosa.load(file_path, sr=None)

        y_noise = add_noise(y)
        sf.write(os.path.join(class_folder, f"{file_name[:-4]}_noise.wav"), y_noise, sr)

        for step in pitch_steps:
            y_pitch = apply_pitch_shift(y, sr, step)
            sf.write(os.path.join(class_folder, f"{file_name[:-4]}_pitch{step}.wav"), y_pitch, sr)

        for rate in time_stretch_rates:
            y_stretch = apply_time_stretch(y, rate)
            sf.write(os.path.join(class_folder, f"{file_name[:-4]}_stretch{rate}.wav"), y_stretch, sr)

print("✅ Data augmentation completed!")
