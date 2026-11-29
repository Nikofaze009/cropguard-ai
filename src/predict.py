"""
predict.py  (PyTorch version)
===============================
Single-image prediction utility.

Usage:
  python src/predict.py path/to/leaf.jpg
  python src/predict.py path/to/leaf.jpg --top 5
"""

import sys, json, argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

SRC_DIR  = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
MODELS_DIR       = BASE_DIR / "models"
BEST_MODEL_PATH  = MODELS_DIR / "best_model.pth"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

TREATMENT_NOTES = {
    "healthy":                    "No disease detected. Continue regular care.",
    "Late_blight":                "Apply fungicide (chlorothalonil). Remove infected leaves.",
    "Early_blight":               "Apply copper-based fungicide. Remove lower infected leaves.",
    "Leaf_Mold":                  "Reduce humidity. Apply fungicide. Ensure ventilation.",
    "Septoria_leaf_spot":         "Remove affected leaves. Apply fungicide at first sign.",
    "Spider_mites":               "Apply miticide or neem oil. Increase humidity.",
    "Target_Spot":                "Apply fungicide. Remove infected plant debris.",
    "Tomato_Yellow_Leaf_Curl_Virus": "No cure. Remove infected plants. Control whitefly.",
    "Tomato_mosaic_virus":        "No cure. Remove infected plants. Sanitize tools.",
    "Bacterial_spot":             "Apply copper bactericide. Avoid overhead irrigation.",
    "Black_rot":                  "Prune infected parts. Apply copper fungicide.",
    "Cedar_apple_rust":           "Apply fungicide at bud break. Remove nearby juniper.",
    "Apple_scab":                 "Apply fungicide. Rake and destroy fallen leaves.",
    "Powdery_mildew":             "Apply sulfur or potassium bicarbonate fungicide.",
    "Gray_leaf_spot":             "Rotate crops. Apply fungicide. Use resistant varieties.",
    "Common_rust":                "Apply fungicide. Plant resistant hybrids.",
    "Northern_Leaf_Blight":      "Apply fungicide. Use resistant varieties.",
    "Esca":                       "Prune infected wood. Apply wound sealant.",
    "Leaf_blight":                "Remove infected leaves. Apply appropriate fungicide.",
    "Haunglongbing":              "No cure. Remove infected trees. Control psyllid.",
    "Leaf_scorch":                "Improve irrigation and soil drainage.",
    "Cercospora_leaf_spot":       "Apply fungicide. Rotate crops.",
}

def get_treatment(class_name):
    for key, note in TREATMENT_NOTES.items():
        if key.lower() in class_name.lower():
            return note
    if "healthy" in class_name.lower():
        return "No disease detected. Continue regular care."
    return "Consult your local agricultural extension officer."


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
    model = model.to(device).eval()
    return model


def preprocess(image_path):
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    img = Image.open(image_path).convert("RGB")
    return transform(img).unsqueeze(0)


def predict(image_path, top_k=3):
    if not BEST_MODEL_PATH.exists():
        print(f"[ERROR] Model not found: {BEST_MODEL_PATH}")
        print("        Run  python src/train.py  first.")
        sys.exit(1)

    with open(CLASS_NAMES_PATH) as f:
        class_names = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = load_model(len(class_names), device)

    img_tensor = preprocess(image_path).to(device)
    with torch.no_grad():
        outputs = model(img_tensor)
        probs   = torch.softmax(outputs, dim=1)[0].cpu().numpy()

    top_indices = np.argsort(probs)[::-1][:top_k]
    return [{"rank": i+1, "class_name": class_names[idx],
              "confidence": float(probs[idx]),
              "treatment": get_treatment(class_names[idx])}
            for i, idx in enumerate(top_indices)]


def main():
    parser = argparse.ArgumentParser(description="Crop Disease Prediction")
    parser.add_argument("image", help="Path to leaf image (JPEG/PNG)")
    parser.add_argument("--top", type=int, default=3)
    args = parser.parse_args()

    if not Path(args.image).exists():
        print(f"[ERROR] Image not found: {args.image}")
        sys.exit(1)

    print(f"\n[INFO] Analysing: {args.image}")
    results = predict(args.image, top_k=args.top)

    print("\n" + "=" * 60)
    print(f"  Top-{args.top} Predictions")
    print("=" * 60)
    for r in results:
        bar = "#" * int(r["confidence"] * 30) + "-" * (30 - int(r["confidence"] * 30))
        print(f"\n  #{r['rank']}  {r['class_name']}")
        print(f"       Confidence: {r['confidence']*100:5.1f}%  [{bar}]")
        print(f"       {r['treatment']}")
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
