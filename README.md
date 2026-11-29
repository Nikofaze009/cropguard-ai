+# CropGuard AI

A PyTorch transfer-learning project for classifying 15 healthy and diseased
leaf categories from PlantVillage images. MobileNetV2 is the classifier, and
FastAPI provides an image-upload prediction endpoint.

## Saved evaluation

The stored test-split evaluation records 98.1% accuracy and 0.976 macro F1.
Independent field photos would be needed to measure field performance.

## Run locally

1. Install dependencies with `python -m pip install -r requirements.txt`.
2. Obtain the [PlantVillage dataset used by the scripts](https://www.kaggle.com/datasets/emmarex/plantdisease)
   and place its class directories under `data/plantvillage/`.
3. Run `python src/train.py`, then `python src/evaluate.py`.
4. Start the service with `python -m uvicorn backend.app:app`.
   Open `http://127.0.0.1:8000/docs` to try `POST /predict`.

The API needs the model checkpoint produced by training. This repository
contains the training code, API, class labels, and evaluation summary.
