import argparse
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.utils import make_grid


class Generator(nn.Module):
    def __init__(self, z_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(z_dim, 256, 4, 1, 0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 1, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 1, 4, 1, 0, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x).view(-1, 1)


@dataclass
class Config:
    batch_size: int
    z_dim: int
    lr: float
    max_minutes: float
    dataset_size: int
    outdir: str
    output_json: str | None
    dataset_path: str | None


def save_samples(gen: Generator, z_dim: int, device: torch.device, path: str) -> None:
    gen.eval()
    with torch.no_grad():
        z = torch.randn(64, z_dim, 1, 1, device=device)
        imgs = gen(z)
    grid = make_grid((imgs + 1) / 2, nrow=8)
    arr = grid.permute(1, 2, 0).cpu().numpy()
    plt.figure(figsize=(6, 6))
    plt.axis("off")
    plt.imshow(arr.squeeze(), cmap="gray")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    gen.train()


def benchmark_inference(gen: Generator, z_dim: int, device: torch.device, n: int = 256) -> float:
    gen.eval()
    z = torch.randn(n, z_dim, 1, 1, device=device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        _ = gen(z)
    if device.type == "cuda":
        torch.cuda.synchronize()
    total_s = time.time() - t0
    return (total_s / n) * 1000.0


def load_dataset(cfg: Config):
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize(32),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    if cfg.dataset_path:
        root = Path(cfg.dataset_path)
        if not root.exists():
            raise FileNotFoundError(f"dataset_path not found: {cfg.dataset_path}")
        ds = datasets.ImageFolder(root=str(root), transform=transform)
        dataset_name = f"ImageFolder({cfg.dataset_path})"
    else:
        ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
        dataset_name = "MNIST"

    if cfg.dataset_size < len(ds):
        ds = torch.utils.data.Subset(ds, range(cfg.dataset_size))

    return ds, dataset_name


def train(cfg: Config) -> None:
    os.makedirs(cfg.outdir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, dataset_name = load_dataset(cfg)
    loader = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, num_workers=2, drop_last=True)

    gen = Generator(cfg.z_dim).to(device)
    disc = Discriminator().to(device)

    criterion = nn.BCELoss()
    g_opt = optim.Adam(gen.parameters(), lr=cfg.lr, betas=(0.5, 0.999))
    d_opt = optim.Adam(disc.parameters(), lr=cfg.lr, betas=(0.5, 0.999))

    start = time.time()
    deadline = start + cfg.max_minutes * 60
    step = 0

    for _ in range(9999):
        for real, _ in loader:
            if time.time() >= deadline:
                break

            real = real.to(device)
            b = real.size(0)
            real_y = torch.ones(b, 1, device=device)
            fake_y = torch.zeros(b, 1, device=device)

            d_opt.zero_grad(set_to_none=True)
            d_real_loss = criterion(disc(real), real_y)

            z = torch.randn(b, cfg.z_dim, 1, 1, device=device)
            fake = gen(z)
            d_fake_loss = criterion(disc(fake.detach()), fake_y)

            d_loss = d_real_loss + d_fake_loss
            d_loss.backward()
            d_opt.step()

            g_opt.zero_grad(set_to_none=True)
            g_loss = criterion(disc(fake), real_y)
            g_loss.backward()
            g_opt.step()

            step += 1
            if step % 100 == 0:
                elapsed = time.time() - start
                print(f"step={step} elapsed={elapsed:.1f}s d_loss={d_loss.item():.4f} g_loss={g_loss.item():.4f}", flush=True)
                save_samples(gen, cfg.z_dim, device, os.path.join(cfg.outdir, f"samples_step{step}.png"))

        if time.time() >= deadline:
            break

    total = time.time() - start
    ms_per_img = benchmark_inference(gen, cfg.z_dim, device)
    print(f"Training finished in {total:.1f}s on device={device} dataset={dataset_name}.")
    print(f"Approx generator inference latency: {ms_per_img:.4f} ms/image (batch benchmark).")
    save_samples(gen, cfg.z_dim, device, os.path.join(cfg.outdir, "samples_final.png"))

    if cfg.output_json:
        summary = {
            "device": str(device),
            "dataset": dataset_name,
            "total_seconds": round(total, 3),
            "ms_per_image": round(ms_per_img, 4),
            "steps": step,
            "dataset_size": cfg.dataset_size,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
        }
        os.makedirs(os.path.dirname(cfg.output_json) or ".", exist_ok=True)
        with open(cfg.output_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"Wrote demo summary JSON to {cfg.output_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quick GAN demo for sub-hour experimentation.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--z-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-minutes", type=float, default=10.0)
    parser.add_argument("--dataset-size", type=int, default=5000)
    parser.add_argument("--outdir", type=str, default="artifacts")
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--dataset-path", type=str, default=None, help="Optional ImageFolder dataset path.")
    args = parser.parse_args()

    cfg = Config(
        batch_size=args.batch_size,
        z_dim=args.z_dim,
        lr=args.lr,
        max_minutes=args.max_minutes,
        dataset_size=args.dataset_size,
        outdir=args.outdir,
        output_json=args.output_json,
        dataset_path=args.dataset_path,
    )
    train(cfg)
