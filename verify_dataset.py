import os

AUGMENTED_FOLDER = r"D:\InfantCryProject\Baby Cry Dataset Balanced"
TARGET_COUNT = 382

print(f"Verifying dataset in: {AUGMENTED_FOLDER}\n")

all_ok = True
for label in os.listdir(AUGMENTED_FOLDER):
    label_path = os.path.join(AUGMENTED_FOLDER, label)
    if not os.path.isdir(label_path):
        continue

    wav_files = [f for f in os.listdir(label_path) if f.endswith(".wav")]
    count = len(wav_files)
    print(f"Class '{label}': {count} files", end=" ")

    if count == TARGET_COUNT:
        print("✅")
    else:
        print(f"⚠️  (Expected {TARGET_COUNT})")
        all_ok = False

if all_ok:
    print("\nAll classes have the correct number of samples!")
else:
    print("\nSome classes do not have the expected number of samples. You may need more augmentation.")
