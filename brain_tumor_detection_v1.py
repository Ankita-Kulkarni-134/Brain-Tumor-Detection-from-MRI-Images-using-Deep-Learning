import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# ==========================================================
# CONFIGURATION
# ==========================================================

CSV_FILE = r"C:\Users\ankit\PycharmProjects\MRI_TUMOR_DETECTOR\set1\data\brain_tumor_dataset\DATA.csv"

IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using Device:", DEVICE)

# ==========================================================
# IMAGE TRANSFORMATIONS
# ==========================================================

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
])

# ==========================================================
# DATASET
# ==========================================================

class BrainTumorDataset(Dataset):

    def __init__(self, csv_file, transform=None):

        # CSV has no header
        self.data = pd.read_csv(csv_file, header=None)

        self.data.columns = ["image_path", "label"]

        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        image_path = self.data.iloc[idx]["image_path"]
        label = int(self.data.iloc[idx]["label"])

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.float32)

# ==========================================================
# CNN MODEL
# ==========================================================

class TumorDetector(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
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

# ==========================================================
# TRAINING FUNCTION
# ==========================================================

def train_model(model, loader, optimizer, criterion):

    model.train()

    running_loss = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.unsqueeze(1).to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    return running_loss / len(loader)

# ==========================================================
# EVALUATION FUNCTION
# ==========================================================

def evaluate(model, loader):

    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)

            outputs = torch.sigmoid(model(images))

            predictions = (outputs > 0.5).float().cpu().numpy().flatten()

            y_pred.extend(predictions)

            y_true.extend(labels.numpy())

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    print("\n==============================")
    print("Validation Results")
    print("==============================")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print("==============================")

# ==========================================================
# MAIN PROGRAM
# ==========================================================

if __name__ == "__main__":

    print("Loading Dataset...")

    dataset = BrainTumorDataset(
        CSV_FILE,
        transform=transform
    )

    print("Total Images :", len(dataset))

    train_size = int(0.8 * len(dataset))

    val_size = len(dataset) - train_size

    train_dataset, validation_dataset = random_split(
        dataset,
        [train_size, val_size]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = TumorDetector().to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print("\nTraining Started...\n")

    for epoch in range(EPOCHS):

        loss = train_model(
            model,
            train_loader,
            optimizer,
            criterion
        )

        print(
            f"Epoch {epoch+1}/{EPOCHS}  Loss = {loss:.4f}"
        )

    print("\nEvaluating Model...\n")

    evaluate(
        model,
        validation_loader
    )

    torch.save(
        model.state_dict(),
        "tumor_detector_v1.pth"
    )

    print("\nModel Saved Successfully.")
