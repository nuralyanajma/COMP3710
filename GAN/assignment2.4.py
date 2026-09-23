import os
import glob
import logging
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image

import matplotlib
matplotlib.use("Agg")  # headless: never opens a window, never blocks
import matplotlib.pyplot as plt
import torchvision.utils as vutils


# ---------------------------------------------------------------------------
# Output helpers (inlined so this file has no local imports / dependencies)
# ---------------------------------------------------------------------------

OUTPUT_DIR = os.environ.get("COMP3710_OUTPUT_DIR", "outputs")


def ensure_output_dir(subdir: str = "") -> str:
    path = os.path.join(OUTPUT_DIR, subdir) if subdir else OUTPUT_DIR
    os.makedirs(path, exist_ok=True)
    return path


def get_logger(name: str, out_dir: str) -> logging.Logger:
    """Logger that writes to <out_dir>/<name>.log only -- no console output."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    handler = logging.FileHandler(os.path.join(out_dir, f"{name}.log"), mode="w")
    handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S"))
    logger.addHandler(handler)
    return logger


def save_figure(fig, out_dir: str, filename: str, dpi: int = 120) -> str:
    path = os.path.join(out_dir, filename)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def save_metrics(out_dir: str, filename: str, metrics: dict) -> str:
    path = os.path.join(out_dir, filename)
    with open(path, "w") as f:
        for key, value in metrics.items():
            f.write(f"{key}: {value}\n")
    return path


DATA_DIR = "/home/groups/comp3710/OASIS/keras_png_slices_train"
IMG_SIZE = 64
LATENT_DIM = 100
EPOCHS = 100
BATCH_SIZE = 128
LR = 2e-4
SAMPLE_EVERY = 10   # save a sample grid every N epochs


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class OASISGanDataset(Dataset):
    """MRI slices scaled to [-1, 1] to match the generator's tanh output."""

    def __init__(self, root_dir: str, img_size: int = IMG_SIZE):
        self.paths = sorted(
            glob.glob(os.path.join(root_dir, "**", "*.png"), recursive=True)
            + glob.glob(os.path.join(root_dir, "**", "*.PNG"), recursive=True)
        )
        if len(self.paths) == 0:
            raise FileNotFoundError(f"No PNG files found in {root_dir}")
        self.img_size = img_size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("L").resize((self.img_size, self.img_size))
        arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
        return torch.from_numpy(arr).unsqueeze(0)


# ---------------------------------------------------------------------------
# Generator / Discriminator (DCGAN, 64x64, single channel)
# ---------------------------------------------------------------------------

class Generator(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM, feat=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, feat * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(feat * 8), nn.ReLU(True),                        # 4x4
            nn.ConvTranspose2d(feat * 8, feat * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feat * 4), nn.ReLU(True),                        # 8x8
            nn.ConvTranspose2d(feat * 4, feat * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feat * 2), nn.ReLU(True),                        # 16x16
            nn.ConvTranspose2d(feat * 2, feat, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feat), nn.ReLU(True),                            # 32x32
            nn.ConvTranspose2d(feat, 1, 4, 2, 1, bias=False),
            nn.Tanh(),                                                      # 64x64
        )

    def forward(self, z):
        return self.net(z.view(z.size(0), -1, 1, 1))


class Discriminator(nn.Module):
    def __init__(self, feat=64):
        super().__init__()
        self.net = nn.Sequential(
            # no BatchNorm on the input layer -- standard DCGAN guidance
            nn.Conv2d(1, feat, 4, 2, 1, bias=False), nn.LeakyReLU(0.2, True),        # 32x32
            nn.Conv2d(feat, feat * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feat * 2), nn.LeakyReLU(0.2, True),                        # 16x16
            nn.Conv2d(feat * 2, feat * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feat * 4), nn.LeakyReLU(0.2, True),                        # 8x8
            nn.Conv2d(feat * 4, feat * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feat * 8), nn.LeakyReLU(0.2, True),                        # 4x4
            nn.Conv2d(feat * 8, 1, 4, 1, 0, bias=False),                              # 1x1 logit
        )

    def forward(self, x):
        return self.net(x).view(-1)


def weights_init(m):
    """DCGAN paper init: N(0, 0.02) for conv and BatchNorm weights."""
    name = m.__class__.__name__
    if "Conv" in name:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif "BatchNorm" in name:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


# ---------------------------------------------------------------------------
# Mode-collapse diagnostic
# ---------------------------------------------------------------------------

@torch.no_grad()
def sample_diversity(netG, fixed_noise, device):
    """Mean pairwise L2 distance between generated samples.

    Near-zero means every latent code decodes to the same image, i.e. mode
    collapse -- the failure the lab sheet asks you to fully resolve.
    """
    netG.eval()
    fake = netG(fixed_noise.to(device)).flatten(1)
    dists = torch.cdist(fake, fake)
    n = fake.size(0)
    # Mean over off-diagonal entries only
    diversity = dists.sum() / (n * (n - 1))
    netG.train()
    return diversity.item()


# ---------------------------------------------------------------------------
# Visualisation (saved, never shown)
# ---------------------------------------------------------------------------

@torch.no_grad()
def save_sample_grid(netG, fixed_noise, device, out_dir, filename):
    netG.eval()
    fake = netG(fixed_noise.to(device)).cpu()
    fake = (fake + 1) / 2  # [-1,1] -> [0,1] for display
    grid = vutils.make_grid(fake, nrow=8, padding=2)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(grid.permute(1, 2, 0).squeeze().numpy(), cmap="gray")
    ax.axis("off")
    ax.set_title("Generated brain slices")
    netG.train()
    return save_figure(fig, out_dir, filename)


@torch.no_grad()
def save_interpolation(netG, device, out_dir, steps=10):
    """Latent walk between two random codes. Smooth anatomical morphing is
    evidence the generator learned a continuous manifold rather than
    memorising a few training images."""
    netG.eval()
    z1 = torch.randn(1, LATENT_DIM, device=device)
    z2 = torch.randn(1, LATENT_DIM, device=device)
    alphas = torch.linspace(0, 1, steps, device=device).view(-1, 1)
    z = (1 - alphas) * z1 + alphas * z2

    fake = netG(z).cpu()
    fake = (fake + 1) / 2

    fig, axes = plt.subplots(1, steps, figsize=(1.5 * steps, 2))
    for i, ax in enumerate(axes):
        ax.imshow(fake[i, 0].numpy(), cmap="gray")
        ax.axis("off")
    fig.suptitle("Latent-space interpolation")
    netG.train()
    return save_figure(fig, out_dir, "gan_interpolation.png")


def save_loss_curves(g_losses, d_losses, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(g_losses, label="Generator")
    ax.plot(d_losses, label="Discriminator")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("GAN training losses")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return save_figure(fig, out_dir, "gan_losses.png")


def save_diversity_curve(diversity, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(diversity, color="tab:purple")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean pairwise distance between samples")
    ax.set_title("Sample diversity (collapse -> towards zero)")
    ax.grid(True, alpha=0.3)
    return save_figure(fig, out_dir, "gan_diversity.png")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_gan(out_dir, logger, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR,
              data_dir=DATA_DIR):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"device: {device}")

    dataset = OASISGanDataset(data_dir)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        num_workers=4, pin_memory=True, drop_last=True)
    logger.info(f"loaded {len(dataset)} slices")

    netG = Generator().to(device)
    netD = Discriminator().to(device)
    netG.apply(weights_init)
    netD.apply(weights_init)

    criterion = nn.BCEWithLogitsLoss()
    optG = torch.optim.Adam(netG.parameters(), lr=lr, betas=(0.5, 0.999))
    optD = torch.optim.Adam(netD.parameters(), lr=lr, betas=(0.5, 0.999))

    fixed_noise = torch.randn(64, LATENT_DIM, device=device)
    g_losses, d_losses, diversity = [], [], []

    for epoch in range(epochs):
        epoch_g, epoch_d, n_batches = 0.0, 0.0, 0

        for real in loader:
            real = real.to(device, non_blocking=True)
            b = real.size(0)

            # --- Discriminator: maximise log D(real) + log(1 - D(G(z))) ---
            netD.zero_grad(set_to_none=True)
            label_real = torch.full((b,), 0.9, device=device)  # one-sided smoothing
            loss_d_real = criterion(netD(real), label_real)

            noise = torch.randn(b, LATENT_DIM, device=device)
            fake = netG(noise)
            loss_d_fake = criterion(netD(fake.detach()), torch.zeros(b, device=device))

            loss_d = loss_d_real + loss_d_fake
            loss_d.backward()
            optD.step()

            # --- Generator: maximise log D(G(z)) (non-saturating form) ---
            netG.zero_grad(set_to_none=True)
            loss_g = criterion(netD(fake), torch.ones(b, device=device))
            loss_g.backward()
            optG.step()

            epoch_g += loss_g.item()
            epoch_d += loss_d.item()
            n_batches += 1

        g_losses.append(epoch_g / n_batches)
        d_losses.append(epoch_d / n_batches)
        diversity.append(sample_diversity(netG, fixed_noise, device))

        logger.info(f"epoch {epoch+1:3d}/{epochs} | D {d_losses[-1]:.4f} | "
                    f"G {g_losses[-1]:.4f} | diversity {diversity[-1]:.4f}")

        if (epoch + 1) % SAMPLE_EVERY == 0:
            save_sample_grid(netG, fixed_noise, device, out_dir,
                             f"gan_samples_epoch{epoch+1:03d}.png")

    # Final artefacts
    save_sample_grid(netG, fixed_noise, device, out_dir, "gan_samples_final.png")
    save_interpolation(netG, device, out_dir)
    save_loss_curves(g_losses, d_losses, out_dir)
    save_diversity_curve(diversity, out_dir)

    torch.save(netG.state_dict(), os.path.join(out_dir, "gan_generator.pt"))
    torch.save(netD.state_dict(), os.path.join(out_dir, "gan_discriminator.pt"))

    save_metrics(out_dir, "gan_metrics.txt", {
        "epochs": epochs,
        "final_d_loss": f"{d_losses[-1]:.4f}",
        "final_g_loss": f"{g_losses[-1]:.4f}",
        "final_diversity": f"{diversity[-1]:.4f}",
        "initial_diversity": f"{diversity[0]:.4f}",
    })
    logger.info("done")


def main():
    out_dir = ensure_output_dir("gan")
    logger = get_logger("gan", out_dir)
    train_gan(out_dir, logger)


if __name__ == "__main__":
    main()