import random
import shutil
from pathlib import Path

random.seed(42)

raw_dir = Path("data/raw")
out_dir = Path("data")

splits = {
    "train": 0.8,
    "val": 0.1,
    "test": 0.1
}

# klasörleri oluştur
for split in splits:
    (out_dir / split).mkdir(parents=True, exist_ok=True)

for cls_dir in raw_dir.iterdir():
    if not cls_dir.is_dir():
        continue

    images = list(cls_dir.glob("*.*"))
    random.shuffle(images)

    n = len(images)
    n_train = int(n * splits["train"])
    n_val = int(n * splits["val"])

    split_files = {
        "train": images[:n_train],
        "val": images[n_train:n_train + n_val],
        "test": images[n_train + n_val:]
    }

    for split, files in split_files.items():
        target = out_dir / split / cls_dir.name
        target.mkdir(parents=True, exist_ok=True)

        for img in files:
            shutil.copy2(img, target / img.name)

print("Train / Val / Test split tamamlandı.")
