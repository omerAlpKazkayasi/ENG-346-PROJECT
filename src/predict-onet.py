import sys
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
from torchvision import transforms, models

# ---- CONFIG ----
MODEL_PATH = "best_model.pt"
CLASS_NAMES = ["aslan_yelesi", "istridye", "shiitake"]  # class_to_idx sırasına göre

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ImageNet normalize (train ile aynı)
eval_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406],
                         std=[0.229,0.224,0.225])
])

def load_model():
    model = models.resnet18(weights=None)  # ağırlıkları yükleyeceğiz
    model.fc = nn.Linear(model.fc.in_features, 3)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

def predict(image_path: str):
    img = Image.open(image_path).convert("RGB")
    x = eval_tf(img).unsqueeze(0).to(DEVICE)  # (1,3,224,224)

    model = load_model()

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    top_idx = int(probs.argmax())
    return top_idx, probs

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Kullanım: python src/predict_one.py <resim_yolu>")
        sys.exit(1)

    path = sys.argv[1]
    idx, probs = predict(path)

    print("Tahmin:", CLASS_NAMES[idx])
    print("Olasılıklar:")
    for name, p in zip(CLASS_NAMES, probs):
        print(f"  {name:12s}: {p:.4f}")
