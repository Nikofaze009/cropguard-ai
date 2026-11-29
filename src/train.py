"""
train.py  (PyTorch version)
============================
Two-phase MobileNetV2 training on GPU (RTX 3050):
  Phase 1 - Feature Extraction  (10 epochs, frozen base, lr=1e-3)
  Phase 2 - Fine-Tuning         (15 epochs, last 30 layers, lr=1e-5)

Usage:
  python src/train.py
"""

import sys, json, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision import models
import matplotlib.pyplot as plt

SRC_DIR  = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from data_pipeline import download_dataset, build_datasets

# ── Paths ─────────────────────────────────────────────────────────────────────
MODELS_DIR = BASE_DIR / "models"
PLOTS_DIR  = BASE_DIR / "plots"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = MODELS_DIR / "best_model.pth"

# ── Hyper-parameters ──────────────────────────────────────────────────────────
PHASE1_EPOCHS          = 10
PHASE2_EPOCHS          = 15
PHASE2_UNFREEZE_LAYERS = 30   # unfreeze last N feature layers
EARLY_STOP_PATIENCE    = 5


# ── Device Setup ──────────────────────────────────────────────────────────────

def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu    = torch.cuda.get_device_name(0)
        vram   = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[INFO] GPU: {gpu}  |  VRAM: {vram:.1f} GB")
    else:
        device = torch.device("cpu")
        print("[WARN] No CUDA GPU detected. Training on CPU (slower).")
    return device


# ── Model Builder ─────────────────────────────────────────────────────────────

def build_model(n_classes: int, device: torch.device) -> nn.Module:
    """MobileNetV2 with custom classification head."""
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

    # Freeze all base layers initially
    for param in model.parameters():
        param.requires_grad = False

    # Replace classifier head
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(256, n_classes),
    )

    model = model.to(device)
    return model


def unfreeze_last_n_layers(model: nn.Module, n: int):
    """Unfreeze the last n feature layers of MobileNetV2 for fine-tuning."""
    feature_layers = list(model.features.children())
    total = len(feature_layers)
    freeze_until = total - n

    for i, layer in enumerate(feature_layers):
        for param in layer.parameters():
            param.requires_grad = (i >= freeze_until)

    # Always unfreeze classifier
    for param in model.classifier.parameters():
        param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] Unfroze last {n} feature layers  |  Trainable params: {trainable:,}")


# ── Training & Evaluation ─────────────────────────────────────────────────────

def train_epoch(model, loader, criterion, optimizer, device, scaler=None):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if scaler:  # Mixed precision
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss    = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct      += predicted.eq(labels).sum().item()
        total        += labels.size(0)

        # Live progress bar
        pct  = (batch_idx + 1) / len(loader)
        done = int(pct * 30)
        bar  = "#" * done + "-" * (30 - done)
        print(f"\r  [{bar}] {batch_idx+1}/{len(loader)}  "
              f"loss: {total_loss/total:.4f}  acc: {correct/total:.4f}", end="", flush=True)

    print()
    return total_loss / total, correct / total


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with torch.cuda.amp.autocast() if torch.cuda.is_available() else torch.no_grad():
            outputs = model(images)
        loss    = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct      += predicted.eq(labels).sum().item()
        total        += labels.size(0)

    return total_loss / total, correct / total


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_history(train_accs, val_accs, train_losses, val_losses, title, save_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=14, weight="bold")

    epochs = range(1, len(train_accs) + 1)
    ax1.plot(epochs, train_accs, label="Train Acc", linewidth=2)
    ax1.plot(epochs, val_accs,   label="Val Acc",   linewidth=2, linestyle="--")
    ax1.set_title("Accuracy"); ax1.set_xlabel("Epoch"); ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, train_losses, label="Train Loss", linewidth=2)
    ax2.plot(epochs, val_losses,   label="Val Loss",   linewidth=2, linestyle="--")
    ax2.set_title("Loss"); ax2.set_xlabel("Epoch"); ax2.legend(); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"[INFO] Plot saved -> {save_path}")
    plt.close()


# ── Phase 1: Feature Extraction ───────────────────────────────────────────────

def phase1_train(model, train_loader, val_loader, device):
    print("\n" + "=" * 60)
    print(f"  PHASE 1 - Feature Extraction")
    print(f"  Epochs: {PHASE1_EPOCHS}  |  LR: 1e-3  |  Base: FROZEN")
    print("=" * 60)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2, verbose=True)
    scaler    = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None

    best_val_acc = 0.0
    no_improve   = 0
    history      = {"train_acc": [], "val_acc": [], "train_loss": [], "val_loss": []}

    for epoch in range(1, PHASE1_EPOCHS + 1):
        t0 = time.time()
        print(f"\n  Epoch {epoch}/{PHASE1_EPOCHS}")

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, scaler)
        val_loss,   val_acc   = eval_epoch(model, val_loader, criterion, device)

        elapsed = time.time() - t0
        print(f"  -> train_loss: {train_loss:.4f}  train_acc: {train_acc:.4f}  "
              f"val_loss: {val_loss:.4f}  val_acc: {val_acc:.4f}  ({elapsed:.0f}s)")

        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        scheduler.step(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(f"  [SAVED] New best val_acc: {best_val_acc:.4f}")
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= EARLY_STOP_PATIENCE:
                print(f"  [EARLY STOP] No improvement for {EARLY_STOP_PATIENCE} epochs.")
                break

    print(f"\n[INFO] Phase 1 best val accuracy: {best_val_acc:.4f}")
    plot_history(history["train_acc"], history["val_acc"],
                 history["train_loss"], history["val_loss"],
                 "Phase 1 - Feature Extraction",
                 PLOTS_DIR / "phase1_history.png")
    return history


# ── Phase 2: Fine-Tuning ──────────────────────────────────────────────────────

def phase2_finetune(model, train_loader, val_loader, device):
    print("\n" + "=" * 60)
    print(f"  PHASE 2 - Fine-Tuning")
    print(f"  Epochs: {PHASE2_EPOCHS}  |  LR: 1e-5  |  Unfreezing last {PHASE2_UNFREEZE_LAYERS} layers")
    print("=" * 60)

    # Load best weights from Phase 1
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
    unfreeze_last_n_layers(model, PHASE2_UNFREEZE_LAYERS)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3, verbose=True)
    scaler    = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None

    best_val_acc = 0.0
    no_improve   = 0
    history      = {"train_acc": [], "val_acc": [], "train_loss": [], "val_loss": []}

    for epoch in range(1, PHASE2_EPOCHS + 1):
        t0 = time.time()
        print(f"\n  Epoch {epoch}/{PHASE2_EPOCHS}")

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, scaler)
        val_loss,   val_acc   = eval_epoch(model, val_loader, criterion, device)

        elapsed = time.time() - t0
        print(f"  -> train_loss: {train_loss:.4f}  train_acc: {train_acc:.4f}  "
              f"val_loss: {val_loss:.4f}  val_acc: {val_acc:.4f}  ({elapsed:.0f}s)")

        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        scheduler.step(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(f"  [SAVED] New best val_acc: {best_val_acc:.4f}")
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= EARLY_STOP_PATIENCE:
                print(f"  [EARLY STOP] No improvement for {EARLY_STOP_PATIENCE} epochs.")
                break

    print(f"\n[INFO] Phase 2 best val accuracy: {best_val_acc:.4f}")
    plot_history(history["train_acc"], history["val_acc"],
                 history["train_loss"], history["val_loss"],
                 "Phase 2 - Fine-Tuning",
                 PLOTS_DIR / "phase2_history.png")
    return history


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("  Crop Disease Detection - Training Pipeline (PyTorch)")
    print("=" * 60)

    device = get_device()

    # 1. Dataset
    data_path = download_dataset()
    train_loader, val_loader, test_loader, class_names = build_datasets(data_path)
    n_classes = len(class_names)
    print(f"[INFO] Training on {n_classes} classes.")

    # 2. Model
    model = build_model(n_classes, device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"[INFO] Model built  |  Total: {total:,}  |  Trainable: {trainable:,}")

    # 3. Phase 1
    history1 = phase1_train(model, train_loader, val_loader, device)

    # 4. Phase 2
    history2 = phase2_finetune(model, train_loader, val_loader, device)

    # 5. Final eval on validation set
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
    criterion = nn.CrossEntropyLoss()
    val_loss, val_acc = eval_epoch(model, val_loader, criterion, device)
    print(f"\n[RESULT] Best model -> Val Loss: {val_loss:.4f}  |  Val Acc: {val_acc:.4f} ({val_acc*100:.1f}%)")

    # 6. Save training log
    log = {
        "n_classes": n_classes,
        "class_names": class_names,
        "phase1_best_val_acc": float(max(history1["val_acc"])),
        "phase2_best_val_acc": float(max(history2["val_acc"])),
        "device": str(device),
    }
    with open(MODELS_DIR / "training_log.json", "w") as f:
        json.dump(log, f, indent=2)

    print("\n" + "=" * 60)
    print("  Training complete!")
    print(f"  Best model -> {BEST_MODEL_PATH}")
    print(f"  Plots      -> {PLOTS_DIR}")
    print(f"\n  Next: python src/evaluate.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
