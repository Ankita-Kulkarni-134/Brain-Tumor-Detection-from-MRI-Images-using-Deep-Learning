
"""
Brain Tumor Detection - Version 1.0
Author: Ankita Kulkarni

Improved standalone Python script derived from the original notebook workflow.
Changes:
- Modular structure
- Data augmentation
- Clear train/validation split
- Better CNN architecture with BatchNorm and Dropout
- Evaluation metrics
- Ready for GitHub project structure

Dataset:
brain_tumor_dataset/
    yes/
    no/
"""

import os
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

from torchvision import transforms
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATA_DIR = "brain_tumor_dataset"
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 20
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# Dataset
# --------------------------------------------------

class BrainTumorDataset(Dataset):

    def __init__(self, root_dir, transform=None):
        self.transform = transform
        self.samples = []

        for label_name, label in [("no", 0), ("yes", 1)]:
            folder = os.path.join(root_dir, label_name)

            if not os.path.exists(folder):
                continue

            for file in os.listdir(folder):
                if file.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.samples.append(
                        (os.path.join(folder, file), label)
                    )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, label = self.samples[idx]

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.float32)


# --------------------------------------------------
# Transformations
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
])


# --------------------------------------------------
# Improved CNN
# --------------------------------------------------

class TumorDetector(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# --------------------------------------------------
# Training
# --------------------------------------------------

def train_model(model, train_loader, optimizer, criterion):

    model.train()

    total_loss = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.unsqueeze(1).to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate(model, loader):

    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in loader:

            images = images.to(DEVICE)

            outputs = torch.sigmoid(model(images))

            preds = (outputs > 0.5).cpu().numpy().flatten()

            y_pred.extend(preds)
            y_true.extend(labels.numpy())

    print("Accuracy :", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred))
    print("Recall   :", recall_score(y_true, y_pred))
    print("F1 Score :", f1_score(y_true, y_pred))


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    dataset = BrainTumorDataset(DATA_DIR, transform)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_ds, val_ds = random_split(
        dataset,
        [train_size, val_size]
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = TumorDetector().to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR
    )

    for epoch in range(EPOCHS):

        loss = train_model(
            model,
            train_loader,
            optimizer,
            criterion
        )

        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {loss:.4f}")

    evaluate(model, val_loader)

    torch.save(model.state_dict(), "tumor_detector_v1.pth")

    print("Model saved successfully.")
