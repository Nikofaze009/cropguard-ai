"""
data_pipeline.py  (PyTorch version)
====================================
Handles:
  - Auto-detecting offline PlantVillage dataset
  - Building PyTorch DataLoaders (train / val / test)
  - Applying torchvision augmentation transforms
  - Class distribution and sample diagnostics

OFFLINE USAGE:
  Download from: https://www.kaggle.com/datasets/emmarex/plantdisease
  Then either:
    a) Drop the zip into  f:\\Crop Us\\data\\  (auto-unzipped)
    b) Extract so class folders are in  f:\\Crop Us\\data\\plantvillage\\
"""

import os, sys, shutil, zipfile, json, random
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import torch
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parent.parent
DATA_DIR  = BASE_DIR / "data" / "plantvillage"

IMG_SIZE   = 224
BATCH_SIZE = 32
NUM_WORKERS = 0        # 0 on Windows to avoid multiprocessing issues

TRAIN_RATIO = 0.80
VAL_RATIO   = 0.10
# test = remaining 0.10

MEAN = [0.485, 0.456, 0.406]   # ImageNet stats (used by MobileNetV2)
STD  = [0.229, 0.224, 0.225]


# ── Dataset Auto-Detection ────────────────────────────────────────────────────

def _is_valid_dataset_dir(path):
    p = Path(path)
    if not p.exists():
        return False
    return len([d for d in p.iterdir() if d.is_dir()]) >= 5


def _find_dataset_root(data_root):
    data_root = Path(data_root)
    if _is_valid_dataset_dir(DATA_DIR):
        return DATA_DIR
    for name in ["PlantVillage", "plantvillage", "plant_village",
                 "New Plant Diseases Dataset(Augmented)",
                 "New Plant Diseases Dataset",
                 "plant_disease_recognition_dataset"]:
        c = data_root / name
        if _is_valid_dataset_dir(c):
            return c
        for sub in ("train", "PlantVillage", "plantvillage"):
            if _is_valid_dataset_dir(c / sub):
                return c / sub
    for level in range(1, 4):
        for subdir in sorted(data_root.glob("/".join(["*"] * level))):
            if subdir.is_dir() and _is_valid_dataset_dir(subdir):
                return subdir
    return None


def _auto_unzip(data_root):
    data_root = Path(data_root)
    zips = list(data_root.glob("*.zip"))
    if not zips:
        return False
    for z in zips:
        print(f"[INFO] Unzipping: {z.name} ...")
        with zipfile.ZipFile(z, "r") as zf:
            zf.extractall(data_root)
        print(f"[INFO] Extracted to: {data_root}")
    return True


def _move_to_canonical(found):
    found = Path(found)
    if found == DATA_DIR:
        return
    print(f"[INFO] Normalising dataset -> {DATA_DIR}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for item in found.iterdir():
        dest = DATA_DIR / item.name
        if not dest.exists():
            shutil.move(str(item), str(dest))


def download_dataset():
    """Locate (or download) PlantVillage dataset. Returns path to root."""
    data_root = BASE_DIR / "data"
    data_root.mkdir(parents=True, exist_ok=True)

    found = _find_dataset_root(data_root)
    if found:
        print(f"[INFO] Dataset found at: {found}")
        _move_to_canonical(found)
        return DATA_DIR

    if _auto_unzip(data_root):
        found = _find_dataset_root(data_root)
        if found:
            _move_to_canonical(found)
            return DATA_DIR

    print("\n" + "=" * 64)
    print("  Dataset not found locally.")
    print("=" * 64)
    print("  OPTION A - Manual offline download (no API key needed)")
    print("  1. https://www.kaggle.com/datasets/emmarex/plantdisease")
    print("  2. Click Download (free Kaggle account required)")
    print(f"  3. Drop the .zip into: {data_root}\\")
    print("     OR extract so class folders are inside:")
    print(f"     {DATA_DIR}\\")
    print()
    print("  OPTION B - Kaggle API (auto-download)")
    print("  1. https://www.kaggle.com/settings -> API -> Create New Token")
    print(f"  2. Save kaggle.json -> {Path.home() / '.kaggle' / 'kaggle.json'}")
    print("=" * 64 + "\n")

    kaggle_cfg = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_cfg.exists():
        sys.exit(1)

    import subprocess
    result = subprocess.run(
        ["kaggle", "datasets", "download", "-d", "emmarex/plantdisease",
         "-p", str(data_root), "--unzip"],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        print("[ERROR]", result.stderr)
        sys.exit(1)

    found = _find_dataset_root(data_root)
    if found:
        _move_to_canonical(found)
    return DATA_DIR


# ── Transforms ────────────────────────────────────────────────────────────────

def get_train_transform():
    return transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(30),
        transforms.ColorJitter(brightness=0.3, contrast=0.2, saturation=0.2),
        transforms.RandomPerspective(distortion_scale=0.1, p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


def get_val_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


# ── DataLoaders ───────────────────────────────────────────────────────────────

def build_datasets(data_path=None):
    """
    Build train / val / test DataLoaders using an 80/10/10 split.
    Returns (train_loader, val_loader, test_loader, class_names)
    """
    data_path = Path(data_path) if data_path else DATA_DIR
    print(f"\n[INFO] Building datasets from: {data_path}")

    # Load full dataset with validation transform first to get labels/class info
    full_dataset = datasets.ImageFolder(str(data_path), transform=get_val_transform())
    class_names  = full_dataset.classes
    n_classes    = len(class_names)
    total        = len(full_dataset)

    n_train = int(total * TRAIN_RATIO)
    n_val   = int(total * VAL_RATIO)
    n_test  = total - n_train - n_val

    print(f"[INFO] Total samples : {total:,}")
    print(f"[INFO] Train         : {n_train:,}  ({TRAIN_RATIO*100:.0f}%)")
    print(f"[INFO] Validation    : {n_val:,}  ({VAL_RATIO*100:.0f}%)")
    print(f"[INFO] Test          : {n_test:,}  ({(1-TRAIN_RATIO-VAL_RATIO)*100:.0f}%)")
    print(f"[INFO] Classes       : {n_classes}")

    # Split indices
    generator = torch.Generator().manual_seed(42)
    indices   = torch.randperm(total, generator=generator).tolist()
    train_idx = indices[:n_train]
    val_idx   = indices[n_train:n_train + n_val]
    test_idx  = indices[n_train + n_val:]

    # Apply augmentation only to training set
    train_dataset_aug = datasets.ImageFolder(str(data_path), transform=get_train_transform())

    train_set = Subset(train_dataset_aug, train_idx)
    val_set   = Subset(full_dataset, val_idx)
    test_set  = Subset(full_dataset, test_idx)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=True)

    # Save class names
    class_names_path = BASE_DIR / "models" / "class_names.json"
    class_names_path.parent.mkdir(parents=True, exist_ok=True)
    with open(class_names_path, "w") as f:
        json.dump(class_names, f, indent=2)
    print(f"[INFO] Class names saved -> {class_names_path}")

    return train_loader, val_loader, test_loader, class_names


# ── Diagnostics ───────────────────────────────────────────────────────────────

def print_class_distribution(data_path=None):
    data_path = Path(data_path) if data_path else DATA_DIR
    classes = sorted([d.name for d in data_path.iterdir() if d.is_dir()])
    print(f"\n{'Class':<50} {'Images':>8}")
    print("-" * 60)
    total, counts = 0, {}
    for cls in classes:
        n = sum(len(list((data_path / cls).glob(f"*.{ext}")))
                for ext in ("jpg", "JPG", "jpeg", "png"))
        counts[cls] = n
        total += n
        print(f"  {cls:<48} {n:>8,}")
    print("-" * 60)
    print(f"  {'TOTAL':<48} {total:>8,}")
    print(f"\n[INFO] {len(classes)} classes found.\n")
    return counts


def plot_class_distribution(data_path=None, save_path=None):
    data_path = Path(data_path) if data_path else DATA_DIR
    counts  = print_class_distribution(data_path)
    classes = list(counts.keys())
    values  = list(counts.values())
    fig, ax = plt.subplots(figsize=(18, 6))
    ax.bar(range(len(classes)), values, color="steelblue", edgecolor="white")
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels([c.replace("_", "\n") for c in classes], rotation=90, fontsize=7)
    ax.set_title("PlantVillage - Images per Class", fontsize=14, weight="bold")
    ax.set_ylabel("Image Count")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[INFO] Saved -> {save_path}")
    else:
        plt.show()
    plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  PlantVillage Data Pipeline (PyTorch)")
    print("=" * 60)
    data_path = download_dataset()
    print_class_distribution(data_path)
    plots_dir = BASE_DIR / "plots"
    plots_dir.mkdir(exist_ok=True)
    plot_class_distribution(data_path, save_path=plots_dir / "class_distribution.png")
    train_loader, val_loader, test_loader, class_names = build_datasets(data_path)
    images, labels = next(iter(train_loader))
    print(f"\n[INFO] Sample batch -> images: {images.shape}, labels: {labels.shape}")
    print(f"[INFO] Pixel range  -> min={images.min():.3f}, max={images.max():.3f}")
    print("\n[DONE] Data pipeline verified.")
