
import os

DATASET_DIR = r"D:/InfantCryProject/Baby Cry Dataset"

for folder in os.listdir(DATASET_DIR):
    folder_path = os.path.join(DATASET_DIR, folder)
    if os.path.isdir(folder_path):
        count = len([f for f in os.listdir(folder_path) if f.lower().endswith('.wav')])
        print(f"{folder}: {count} files")
