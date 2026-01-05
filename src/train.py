import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import numpy as np
from pathlib import Path

# ------------------
# CONFIG
# ------------------
DATA_DIR = Path("data")
BATCH_SIZE = 16
EPOCHS = 20
LR = 3e-4
NUM_CLASSES = 3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = ["aslan_yelesi", "istridye", "shiitake"]

print("Device:", DEVICE)

# ------------------
# TRANSFORMS
# ------------------
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(0.3, 0.3, 0.3, 0.1),
    transforms.RandomGrayscale(p=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406],
                         std=[0.229,0.224,0.225])
])

eval_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406],
                         std=[0.229,0.224,0.225])
])

# ------------------
# DATASETS
# ------------------
train_ds = datasets.ImageFolder(DATA_DIR/"train", transform=train_tf)
val_ds   = datasets.ImageFolder(DATA_DIR/"val", transform=eval_tf)
test_ds  = datasets.ImageFolder(DATA_DIR/"test", transform=eval_tf)

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_dl   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
test_dl  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

print("Class mapping:", train_ds.class_to_idx)

# ------------------
# MODEL (Transfer Learning)
# ------------------
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
for name, p in model.named_parameters():
    if "layer4" in name or "fc" in name:
        p.requires_grad = True
    else:
        p.requires_grad = False # freeze backbone

model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-4
)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",     # çünkü Val F1 maximize ediliyor
    factor=0.3,     # LR = LR * 0.3
    patience=3,     # 3 epoch iyileşme olmazsa düşür
    verbose=True
)

# ------------------
# TRAIN LOOP
# ------------------
best_f1 = 0.0

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0

    for x, y in train_dl:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    # VALIDATION
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in val_dl:
            x = x.to(DEVICE)
            out = model(x)
            preds = out.argmax(dim=1).cpu().numpy()
            y_pred.extend(preds)
            y_true.extend(y.numpy())

    val_acc = accuracy_score(y_true, y_pred)
    val_f1  = f1_score(y_true, y_pred, average="macro")

    print(f"Epoch {epoch+1}/{EPOCHS} | "
          f"Train Loss: {train_loss/len(train_dl):.4f} | "
          f"Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")

    if val_f1 > best_f1:
        best_f1 = val_f1
        torch.save(model.state_dict(), "best_model.pt")

print("Best Val Macro F1:", best_f1)

# ------------------
# TEST
# ------------------
model.load_state_dict(torch.load("best_model.pt"))
model.eval()

y_true, y_pred = [], []
with torch.no_grad():
    for x, y in test_dl:
        x = x.to(DEVICE)
        out = model(x)
        preds = out.argmax(dim=1).cpu().numpy()
        y_pred.extend(preds)
        y_true.extend(y.numpy())

test_acc = accuracy_score(y_true, y_pred)
test_f1  = f1_score(y_true, y_pred, average="macro")
cm = confusion_matrix(y_true, y_pred)

print("\nTEST RESULTS")
print("Accuracy:", test_acc)
print("Macro F1:", test_f1)
print("Confusion Matrix:\n", cm)
