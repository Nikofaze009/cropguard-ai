"""
app.py  (PyTorch version)
==========================
FastAPI backend for Crop Disease Detection.

Endpoints:
  GET  /           -> serve frontend
  GET  /health     -> model status
  GET  /classes    -> list disease classes
  POST /predict    -> upload image, get top-3 predictions

Usage:
  uvicorn backend.app:app --reload --host 0.0.0.0 --port 8000
"""

import sys, json, io, time
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).resolve().parent
MODELS_DIR   = BASE_DIR / "models"

# Fallback for local folder structure (backend/app.py -> ../models)
if not MODELS_DIR.exists():
    MODELS_DIR = BASE_DIR.parent / "models"

FRONTEND_DIR = BASE_DIR.parent / "frontend"

MODEL_PATH       = MODELS_DIR / "best_model.pth"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

PREPROCESS = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])

# ── Treatment Notes ────────────────────────────────────────────────────────────
TREATMENT_NOTES = {
    "healthy":                    "No disease detected. Continue regular care.",
    "Late_blight":                "Apply fungicide (chlorothalonil). Remove infected leaves. Avoid overhead watering.",
    "Early_blight":               "Apply copper-based fungicide. Remove lower infected leaves.",
    "Leaf_Mold":                  "Reduce humidity. Apply fungicide. Ensure good ventilation.",
    "Septoria_leaf_spot":         "Remove affected leaves. Apply fungicide at first sign.",
    "Spider_mites":               "Apply miticide or neem oil. Increase humidity.",
    "Target_Spot":                "Apply fungicide. Remove infected plant debris.",
    "Tomato_Yellow_Leaf_Curl_Virus": "No cure. Remove infected plants. Control whitefly vector.",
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

def get_treatment(class_name: str) -> str:
    for key, note in TREATMENT_NOTES.items():
        if key.lower() in class_name.lower():
            return note
    if "healthy" in class_name.lower():
        return "No disease detected. Continue regular care."
    return "Consult your local agricultural extension officer for treatment advice."


# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Crop Disease Detection API",
    description="Detect crop diseases from leaf images using MobileNetV2 (PyTorch + CUDA)",
    version="2.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

# Mount frontend static files at root so relative paths work (style.css, app.js, leaf_hero.png)
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

# ── Globals ────────────────────────────────────────────────────────────────────
model_state = {"model": None, "class_names": [], "device": None}


def build_model(n_classes: int):
    m = models.mobilenet_v2(weights=None)
    in_features = m.classifier[1].in_features
    m.classifier = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(256, n_classes),
    )
    return m


@app.on_event("startup")
async def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_state["device"] = device
    print(f"[INFO] Device: {device}")

    if not MODEL_PATH.exists():
        print(f"[WARN] Model not found at {MODEL_PATH}. Run python src/train.py first.")
        return

    if not CLASS_NAMES_PATH.exists():
        print(f"[WARN] class_names.json not found.")
        return

    with open(CLASS_NAMES_PATH) as f:
        class_names = json.load(f)
    model_state["class_names"] = class_names

    model = build_model(len(class_names))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model = model.to(device).eval()
    model_state["model"] = model

    print(f"[INFO] Model loaded ({len(class_names)} classes) on {device}")


# ── Schemas ────────────────────────────────────────────────────────────────────
class Prediction(BaseModel):
    rank:       int
    class_name: str
    confidence: float
    treatment:  str

class PredictResponse(BaseModel):
    filename:     str
    device:       str
    inference_ms: float
    predictions:  List[Prediction]

@app.get("/style.css", include_in_schema=False)
async def serve_css():
    return FileResponse(str(FRONTEND_DIR / "style.css"), media_type="text/css")

@app.get("/app.js", include_in_schema=False)
async def serve_js():
    return FileResponse(str(FRONTEND_DIR / "app.js"), media_type="application/javascript")

@app.get("/leaf_hero.png", include_in_schema=False)
async def serve_hero_img():
    return FileResponse(str(FRONTEND_DIR / "leaf_hero.png"), media_type="image/png")


@app.get("/", response_class=FileResponse, include_in_schema=False)
async def serve_frontend():
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return JSONResponse({"status": "ok", "message": "CropGuard AI API is running."})

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": model_state["model"] is not None,
        "n_classes": len(model_state["class_names"]),
        "device": str(model_state["device"]),
    }

@app.get("/classes")
async def get_classes():
    return {"classes": model_state["class_names"],
            "count":   len(model_state["class_names"])}

@app.post("/predict", response_model=PredictResponse)
async def predict_disease(file: UploadFile = File(...), top_k: int = 3):
    m = model_state["model"]
    if m is None:
        raise HTTPException(status_code=503,
            detail="Model not loaded. Run 'python src/train.py' first.")

    if file.content_type not in ("image/jpeg", "image/png", "image/jpg", "image/webp"):
        raise HTTPException(status_code=400,
            detail="Only JPEG/PNG/WebP images are supported.")

    contents = await file.read()
    try:
        img    = Image.open(io.BytesIO(contents)).convert("RGB")
        tensor = PREPROCESS(img).unsqueeze(0).to(model_state["device"])
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image processing failed: {e}")

    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = m(tensor)
        probs   = torch.softmax(outputs, dim=1)[0].cpu().numpy()
    inference_ms = (time.perf_counter() - t0) * 1000

    class_names = model_state["class_names"]
    top_k       = min(top_k, len(class_names))
    top_indices = np.argsort(probs)[::-1][:top_k]

    predictions = [
        Prediction(
            rank=i+1,
            class_name=class_names[idx],
            confidence=float(probs[idx]),
            treatment=get_treatment(class_names[idx]),
        )
        for i, idx in enumerate(top_indices)
    ]

    return PredictResponse(
        filename=file.filename or "uploaded_image",
        device=str(model_state["device"]),
        inference_ms=round(inference_ms, 2),
        predictions=predictions,
    )
