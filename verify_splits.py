import os

# Paths
BASE_FOLDER = r"D:\InfantCryProject\Baby Cry Dataset Split"

SPLITS = ["train", "val", "test"]

# Expected counts per split (adjust if your percentages are different)
EXPECTED_COUNTS = {
    "train": 267,
    "val": 57,
    "test": 58
}

all_ok = True

for split in SPLITS:
    split_path = os.path.join(BASE_FOLDER, split)
    print(f"\nChecking {split} folder:")
    
    for label in os.listdir(split_path):
        label_path = os.path.join(split_path, label)
        if not os.path.isdir(label_path):
            continue
        count = len([f for f in os.listdir(label_path) if f.endswith(".wav")])
        expected = EXPECTED_COUNTS[split]
        if count == expected:
            print(f"Class '{label}': {count} files ✅")
        else:
            print(f"Class '{label}': {count} files ⚠️ (Expected {expected})")
            all_ok = False

if all_ok:
    print("\nAll splits are correct! 🎉")
else:
    print("\nSome splits do not match the expected number of files. ⚠️")
