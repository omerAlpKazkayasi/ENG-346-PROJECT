from pathlib import Path
from PIL import Image

base = Path("data/raw")
min_w, min_h = 200, 200
deleted = 0

for cls in base.iterdir():
    if not cls.is_dir():
        continue

    for img_path in cls.glob("*.*"):
        try:
            with Image.open(img_path) as img:
                img.verify()

            with Image.open(img_path) as img2:
                w, h = img2.size

            if w < min_w or h < min_h:
                img_path.unlink()
                deleted += 1

        except Exception:
            try:
                img_path.unlink()
                deleted += 1
            except Exception:
                pass

print("Silinen görsel sayısı:", deleted)
