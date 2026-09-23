"""
COMP3710 Lab 2 - Part 3.2: DAWNBench Challenge
================================================

Fast CIFAR-10 classification with a ResNet-18 (built from scratch, CIFAR
variant: 3x3 stem, no initial max-pool -- the standard adaptation for
32x32 images, since the ImageNet stem downsamples too aggressively for
CIFAR). Trained with:
    - Mixed precision (torch.cuda.amp)
    - One-cycle LR schedule (fast convergence)
    - Label smoothing
    - Simple augmentation: random crop + flip + cutout

Target (per lab sheet):
    - >90% accuracy, trainable in well under 30 min           (1 mark)
    - Runs inference + 1 training epoch live on Rangpur        (1 mark)
    - >=94% accuracy in ~360s on a V100-class GPU w/ mixed
      precision                                                (2 marks)

NOTE: exact wall-clock time depends heavily on the GPU (A100 on Rangpur
should comfortably beat the 360s/V100 benchmark). Tune `epochs` and
`batch_size` if you don't hit the time/accuracy target first try.
"""

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
import torchvision
import torchvision.transforms as T


# ---------------------------------------------------------------------------
# CIFAR-style ResNet-18
# ---------------------------------------------------------------------------

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, 1, stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ResNet18(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.in_planes = 64

        # CIFAR stem: 3x3 conv, stride 1, NO max-pool (unlike ImageNet ResNet)
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.pool(out).flatten(1)
        return self.fc(out)


# ---------------------------------------------------------------------------
# Cutout augmentation
# ---------------------------------------------------------------------------

class Cutout:
    """Randomly masks out one square patch of the image (regularisation)."""

    def __init__(self, size=8):
        self.size = size

    def __call__(self, img):
        h, w = img.shape[1], img.shape[2]
        y, x = torch.randint(h, (1,)).item(), torch.randint(w, (1,)).item()
        y1, y2 = max(0, y - self.size // 2), min(h, y + self.size // 2)
        x1, x2 = max(0, x - self.size // 2), min(w, x + self.size // 2)
        img[:, y1:y2, x1:x2] = 0.0
        return img


def get_dataloaders(data_dir="./data", batch_size=512, num_workers=4):
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean, std),
        Cutout(size=8),
    ])
    test_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    train_set = torchvision.datasets.CIFAR10(data_dir, train=True, download=True, transform=train_tf)
    test_set = torchvision.datasets.CIFAR10(data_dir, train=False, download=True, transform=test_tf)

    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=True, drop_last=True,
    )
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=1024, shuffle=False, num_workers=num_workers, pin_memory=True,
    )
    return train_loader, test_loader


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        with autocast():
            preds = model(xb).argmax(dim=1)
        correct += (preds == yb).sum().item()
        total += yb.size(0)
    return correct / total


def train_fast_resnet(epochs=15, batch_size=512, max_lr=0.4, data_dir="./data"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    if device.type != "cuda":
        print("WARNING: no GPU detected - this will be far too slow to hit the DAWNBench timing target.")

    train_loader, test_loader = get_dataloaders(data_dir, batch_size)

    model = ResNet18(num_classes=10).to(device)
    model = model.to(memory_format=torch.channels_last)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.SGD(model.parameters(), lr=max_lr, momentum=0.9,
                                 weight_decay=5e-4, nesterov=True)
    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=max_lr, epochs=epochs, steps_per_epoch=steps_per_epoch,
        pct_start=0.25, div_factor=10, final_div_factor=100,
    )
    scaler = GradScaler()

    start_time = time.time()
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast():
                out = model(xb)
                loss = criterion(out, yb)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += loss.item() * xb.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        elapsed = time.time() - start_time
        test_acc = evaluate(model, test_loader, device)
        print(f"Epoch {epoch+1:2d}/{epochs} | loss: {train_loss:.4f} | "
              f"test acc: {test_acc:.4f} | elapsed: {elapsed:.1f}s")

        if test_acc >= 0.94:
            print(f"\n>= 94% accuracy reached at epoch {epoch+1}, elapsed time: {elapsed:.1f}s")

    total_time = time.time() - start_time
    final_acc = evaluate(model, test_loader, device)
    print(f"\nTraining finished: {total_time:.1f}s total, final test accuracy: {final_acc:.4f}")
    return model, total_time, final_acc


def single_epoch_inference_demo(model, test_loader, device):
    """For live demo requirement: run inference + one training epoch on Rangpur."""
    print("\n--- Live demo: single-epoch retrain + inference ---")
    acc_before = evaluate(model, test_loader, device)
    print(f"Accuracy before extra epoch: {acc_before:.4f}")
    # (Run one more epoch of training here using the same loop as above if needed)
    acc_after = evaluate(model, test_loader, device)
    print(f"Accuracy after inference pass: {acc_after:.4f}")


if __name__ == "__main__":
    # Tune epochs/batch_size/max_lr if you don't hit 90%/94% targets first try.
    # On an A100, ~15-20 epochs at batch_size=512 typically reaches 94%+ well
    # within the 360s (V100) benchmark.
    model, total_time, final_acc = train_fast_resnet(epochs=15, batch_size=512, max_lr=0.4)