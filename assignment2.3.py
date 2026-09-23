"""
COMP3710 Lab 2 - Part 3.1: CNN Classifier for LFW
===================================================

Two 3x3 conv layers (32 filters each) + dense layers, trained with Adam and
(sparse) categorical cross entropy, on the same LFW faces used in Part 2's
Eigenfaces/Random Forest pipeline -- so you can directly compare CNN vs
PCA+RF accuracy.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split


class SimpleCNN(nn.Module):
    """Two 3x3 conv layers (32 filters each) -> dense layers -> n_classes."""

    def __init__(self, in_h: int, in_w: int, n_classes: int):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()

        # After two 2x2 max-pools, spatial dims are roughly //4
        pooled_h, pooled_w = in_h // 4, in_w // 4
        self.flatten_dim = 32 * pooled_h * pooled_w

        self.fc1 = nn.Linear(self.flatten_dim, 128)
        self.fc2 = nn.Linear(128, n_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.flatten(1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)  # raw logits; use CrossEntropyLoss


def load_lfw_tensors(min_faces_per_person: int = 70, resize: float = 0.4):
    lfw_people = fetch_lfw_people(min_faces_per_person=min_faces_per_person, resize=resize)

    X = lfw_people.images  # (n_samples, h, w), already float in [0, 1]
    y = lfw_people.target
    target_names = lfw_people.target_names

    print("X_min:", X.min(), "X_max:", X.max())  # already normalised, no rescale needed

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    # Add channel dim: (N, 1, H, W)
    X_train = X_train[:, np.newaxis, :, :].astype(np.float32)
    X_test = X_test[:, np.newaxis, :, :].astype(np.float32)

    print("X_train shape:", X_train.shape)

    return (
        torch.from_numpy(X_train),
        torch.from_numpy(X_test),
        torch.from_numpy(y_train).long(),
        torch.from_numpy(y_test).long(),
        target_names,
    )


def train(model, train_loader, test_loader, device, epochs=20, lr=1e-3):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        test_acc = evaluate(model, test_loader, device)
        print(f"Epoch {epoch+1:2d}/{epochs} | train loss: {train_loss:.4f} | test acc: {test_acc:.4f}")

    return model


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        preds = model(xb).argmax(dim=1)
        correct += (preds == yb).sum().item()
        total += yb.size(0)
    return correct / total


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    X_train, X_test, y_train, y_test, target_names = load_lfw_tensors()
    n_classes = len(target_names)
    _, _, h, w = X_train.shape

    train_ds = TensorDataset(X_train, y_train)
    test_ds = TensorDataset(X_test, y_test)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    model = SimpleCNN(h, w, n_classes).to(device)
    print(model)

    train(model, train_loader, test_loader, device, epochs=20, lr=1e-3)

    final_acc = evaluate(model, test_loader, device)
    print(f"\nFinal test accuracy: {final_acc:.4f}")
    print("Compare this to the PCA + Random Forest accuracy from Part 2.")


if __name__ == "__main__":
    main()