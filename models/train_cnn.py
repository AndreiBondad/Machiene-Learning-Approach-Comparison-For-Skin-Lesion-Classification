import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from medmnist import DermaMNIST
from cnn import CNN
from sklearn.metrics import f1_score, balanced_accuracy_score

# Use GPU acceleration if available
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Using device:", device)

# Preprocess images
transform = transforms.Compose([
    transforms.ToTensor()
])

# Load dataset
train_data = DermaMNIST(
    split="train",
    transform=transform,
    download=True
)

val_data = DermaMNIST(
    split="val",
    transform=transform,
    download=True
)

# Create data loaders
train_loader = DataLoader(
    train_data,
    batch_size=64,
    shuffle=True
)

val_loader = DataLoader(
    val_data,
    batch_size=64,
    shuffle=False
)

# Initialize model
model = CNN().to(device)

# Loss function and optimizer
# Calculate class weights from training labels
labels = train_data.labels.ravel()
counts = np.bincount(labels, minlength=7)

weights = len(labels) / (7 * counts)
weights = torch.tensor(weights, dtype=torch.float32).to(device)

criterion = nn.CrossEntropyLoss(weight=weights)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Train for 5 epochs
for epoch in range(5):
    model.train()
    total_loss = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.view(-1).long().to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    # Validate the model

    # Validate the model
    model.eval()
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.view(-1).long().to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = sum(
        p == y for p, y in zip(all_predictions, all_labels)
    ) / len(all_labels)

    f1 = f1_score(
        all_labels, all_predictions,
        average="macro", zero_division=0
    )

    balanced_acc = balanced_accuracy_score(
        all_labels, all_predictions
    )

    print(
        f"Epoch {epoch + 1}/5 | "
        f"Loss: {total_loss / len(train_loader):.4f} | "
        f"Accuracy: {accuracy:.4f} | "
        f"Macro F1: {f1:.4f} | "
        f"Balanced Accuracy: {balanced_acc:.4f}"
    )
