"""
evaluate.py  (PyTorch version)
================================
Loads best model and computes:
  - Overall accuracy, macro F1, top-3 accuracy
  - Per-class precision / recall / F1
  - Seaborn confusion matrix heatmap

Usage:
  python src/evaluate.py
"""

import sys, json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torchvision import models
from sklearn.metrics import classification_report, confusion_matrix, f1_score, top_k_accuracy_score

SRC_DIR  = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

MODELS_DIR       = BASE_DIR / "models"
PLOTS_DIR        = BASE_DIR / "plots"
BEST_MODEL_PATH  = MODELS_DIR / "best_model.pth"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
PLOTS_DIR.mkdir(exist_ok=True)


def load_model(n_classes, device):
    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(256, n_classes),
    )
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
    model = model.to(device)
    model.eval()
    return model


@torch.no_grad()
def get_predictions(model, loader, device):
    all_labels, all_probs = [], []
    total = len(loader)
    print(f"[INFO] Running inference on {total} batches ...")
    for i, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        outputs = model(images)
        probs   = torch.softmax(outputs, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.numpy())
        if (i + 1) % 10 == 0:
            print(f"  ... batch {i+1}/{total}", end="\r")
    print()
    return np.concatenate(all_labels), np.concatenate(all_probs)


def compute_metrics(y_true, y_pred_probs, class_names):
    y_pred    = np.argmax(y_pred_probs, axis=1)
    n_classes = len(class_names)

    accuracy  = np.mean(y_pred == y_true)
    macro_f1  = f1_score(y_true, y_pred, average="macro", zero_division=0)
    top3_acc  = top_k_accuracy_score(y_true, y_pred_probs, k=min(3, n_classes),
                                     labels=list(range(n_classes)))

    print("\n" + "=" * 60)
    print("  Evaluation Results")
    print("=" * 60)
    print(f"  Overall Accuracy : {accuracy:.4f}  ({accuracy*100:.2f}%)")
    print(f"  Macro F1 Score   : {macro_f1:.4f}")
    print(f"  Top-3 Accuracy   : {top3_acc:.4f}  ({top3_acc*100:.2f}%)")
    print("=" * 60)
    print(f"\n  Targets:")
    print(f"    Accuracy > 90% -> {'PASS' if accuracy >= 0.90 else 'FAIL'}")
    print(f"    Macro F1 > 0.88 -> {'PASS' if macro_f1 >= 0.88 else 'FAIL'}")
    print(f"    Top-3   > 97% -> {'PASS' if top3_acc >= 0.97 else 'FAIL'}")

    print("\n" + "-" * 60)
    print(classification_report(y_true, y_pred, target_names=class_names,
                                 digits=3, zero_division=0))

    metrics = {"overall_accuracy": float(accuracy),
               "macro_f1": float(macro_f1),
               "top3_accuracy": float(top3_acc)}
    with open(MODELS_DIR / "evaluation_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[INFO] Metrics saved -> {MODELS_DIR / 'evaluation_metrics.json'}")
    return y_pred, metrics


def plot_confusion_matrix(y_true, y_pred, class_names):
    cm    = confusion_matrix(y_true, y_pred)
    short = [c.replace("___", "\n").replace("_", " ")[:25] for c in class_names]
    sz    = max(12, len(class_names) * 0.55)
    fig, ax = plt.subplots(figsize=(sz, sz))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=short, yticklabels=short,
                linewidths=0.4, ax=ax, annot_kws={"size": 7})
    ax.set_title("Confusion Matrix - PlantVillage Test Set", fontsize=14, weight="bold")
    ax.set_xlabel("Predicted Label"); ax.set_ylabel("True Label")
    ax.tick_params(axis="x", rotation=90, labelsize=7)
    ax.tick_params(axis="y", rotation=0,  labelsize=7)
    plt.tight_layout()
    path = PLOTS_DIR / "confusion_matrix.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[INFO] Confusion matrix saved -> {path}")
    plt.close()


def main():
    print("\n" + "=" * 60)
    print("  Crop Disease Detection - Evaluation (PyTorch)")
    print("=" * 60)

    if not BEST_MODEL_PATH.exists():
        print(f"[ERROR] Model not found: {BEST_MODEL_PATH}")
        print("        Run  python src/train.py  first.")
        sys.exit(1)

    with open(CLASS_NAMES_PATH) as f:
        class_names = json.load(f)
    n_classes = len(class_names)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    model = load_model(n_classes, device)

    from data_pipeline import download_dataset, build_datasets
    data_path = download_dataset()
    _, _, test_loader, _ = build_datasets(data_path)

    y_true, y_pred_probs = get_predictions(model, test_loader, device)
    y_pred, metrics      = compute_metrics(y_true, y_pred_probs, class_names)
    plot_confusion_matrix(y_true, y_pred, class_names)

    print("\n[DONE] Evaluation complete. Check plots/ folder.")


if __name__ == "__main__":
    main()
