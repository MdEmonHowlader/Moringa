from __future__ import annotations

import io
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image, UnidentifiedImageError
from dotenv import load_dotenv
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / "backend" / ".env")
DEFAULT_MODEL_PATH = PROJECT_ROOT / "moringa_yolov8_best.pt"
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.25"))
MATCH_THRESHOLD = float(os.getenv("MATCH_THRESHOLD", "0.7"))
CLASS_NAMES_OVERRIDE = [
    item.strip()
    for item in os.getenv("CLASS_NAMES", "").split(",")
    if item.strip()
]

app = FastAPI(
    title="Moringa Disease Detection API",
    version="1.0.0",
    description="Upload a moringa leaf image and get disease prediction from a YOLO model.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ExplainRequest(BaseModel):
    predicted_class: str
    confidence: float | None = None
    user_description: str = ""


DISEASE_GUIDANCE = [
    {
        "aliases": ["bacterial leaf spot", "bacterial_leaf_spot", "leaf spot"],
        "disease_name": "Bacterial Leaf Spot",
        "problem": "Small dark or water-soaked spots increase and reduce healthy leaf area.",
        "cause": "Bacterial infection spreads faster when leaf surface stays wet and airflow is poor.",
        "spread_control": [
            "Remove infected leaves and keep them away from the field.",
            "Avoid overhead irrigation and water at root level.",
            "Sanitize pruning tools before moving to another plant.",
        ],
    },
    {
        "aliases": ["cercospora leaf spot", "cercospora_leaf_spot", "cercospora"],
        "disease_name": "Cercospora Leaf Spot",
        "problem": "Fungal lesions may merge and reduce photosynthesis, weakening leaf quality.",
        "cause": "Fungal spores survive in debris and spread in humid, crowded canopy conditions.",
        "spread_control": [
            "Prune dense canopy to improve airflow and light.",
            "Remove fallen infected leaves from field regularly.",
            "Apply approved fungicide rotation if infection pressure is high.",
        ],
    },
    {
        "aliases": ["yellow leaf", "yellow_leaf", "chlorosis"],
        "disease_name": "Yellow Leaf",
        "problem": "Leaf yellowing indicates stress and can reduce growth and productivity.",
        "cause": "Often linked to nutrient imbalance, drainage issues, or weak root activity.",
        "spread_control": [
            "Correct nutrients using soil-test based fertilizer plan.",
            "Improve drainage and avoid overwatering.",
            "Monitor nearby plants and isolate severely affected plants.",
        ],
    },
    {
        "aliases": ["healthy leaf", "healthy", "no disease detected"],
        "disease_name": "Healthy Leaf",
        "problem": "No clear disease symptom detected in this leaf image.",
        "cause": "Leaf appears within normal visual condition.",
        "spread_control": [
            "Continue routine monitoring and sanitation.",
            "Maintain balanced irrigation and nutrition.",
            "Inspect leaves weekly for early symptom changes.",
        ],
    },
]


@lru_cache(maxsize=1)
def get_model() -> YOLO:
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model file not found at: {MODEL_PATH}")
    return YOLO(str(MODEL_PATH))


def _resolve_class_name(class_id: int, names: Any) -> str:
    if CLASS_NAMES_OVERRIDE and 0 <= class_id < len(CLASS_NAMES_OVERRIDE):
        return CLASS_NAMES_OVERRIDE[class_id]

    if isinstance(names, dict):
        return str(names.get(class_id, class_id))

    if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])

    return str(class_id)


def _as_list(value: Any) -> list[Any]:
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def _normalize_label(value: str) -> str:
    lowered = value.strip().lower()
    lowered = lowered.replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", lowered)


def _is_noise_label(class_name: str) -> bool:
    normalized = _normalize_label(class_name)
    noise_tokens = {"image", "images", "label", "labels", "background", "other"}
    return normalized in noise_tokens


def _list_classes() -> list[str]:
    if CLASS_NAMES_OVERRIDE:
        return CLASS_NAMES_OVERRIDE

    model = get_model()
    names = model.names

    if isinstance(names, dict):
        classes = [str(names[idx]) for idx in sorted(names)]
    else:
        classes = [str(item) for item in names]

    return [item for item in classes if not _is_noise_label(item)]


def _allowed_classes_normalized() -> set[str]:
    classes = CLASS_NAMES_OVERRIDE or _list_classes()
    return {_normalize_label(item) for item in classes if item}


def _is_allowed_prediction(class_name: str) -> bool:
    return _normalize_label(class_name) in _allowed_classes_normalized()


def _find_guidance(class_name: str) -> dict[str, Any]:
    normalized = _normalize_label(class_name)

    for item in DISEASE_GUIDANCE:
        for alias in item["aliases"]:
            alias_normalized = _normalize_label(alias)
            if normalized == alias_normalized or alias_normalized in normalized:
                return item

    return {
        "disease_name": class_name,
        "problem": "Disease class detected, but detailed explanation is not configured.",
        "cause": "Custom class name is not yet mapped in the guidance table.",
        "spread_control": [
            "Keep infected leaves separated from healthy plants.",
            "Keep foliage dry and improve airflow around plants.",
            "Consult local agriculture expert for field-specific treatment.",
        ],
    }


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Moringa disease detection API is running."}


@app.get("/health")
def health() -> dict[str, Any]:
    model_exists = MODEL_PATH.exists()
    return {
        "status": "ok" if model_exists else "model_missing",
        "model_path": str(MODEL_PATH),
        "model_exists": model_exists,
    }


@app.get("/classes")
def get_classes() -> dict[str, Any]:
    try:
        classes = CLASS_NAMES_OVERRIDE or _list_classes()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load classes: {exc}")

    return {"total": len(classes), "classes": classes}


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid image file.")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Unable to read image format.")

    try:
        model = get_model()
        results = model(image, verbose=False)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    if not results:
        return {
            "status": "no_result",
            "predicted_class": None,
            "confidence": 0.0,
            "message": "Model returned no result.",
        }

    result = results[0]

    # Classification models return result.probs
    probs = getattr(result, "probs", None)
    if probs is not None:
        top5_ids = [int(idx) for idx in _as_list(probs.top5)]
        probs_data = _as_list(probs.data)

        predictions = [
            {
                "class_id": class_id,
                "class_name": _resolve_class_name(class_id, result.names),
                "confidence": round(float(probs_data[class_id]), 4),
            }
            for class_id in top5_ids
        ]

        predictions = [
            item
            for item in predictions
            if _is_allowed_prediction(item["class_name"])
            and float(item["confidence"]) >= MATCH_THRESHOLD
        ]

        if not predictions:
            raise HTTPException(
                status_code=404,
                detail=(
                    "No match found. Uploaded image does not match your configured moringa classes."
                ),
            )

        best_prediction = max(predictions, key=lambda item: item["confidence"])

        return {
            "status": "ok",
            "model_type": "classification",
            "predicted_class": best_prediction["class_name"],
            "class_id": best_prediction["class_id"],
            "confidence": round(float(best_prediction["confidence"]), 4),
            "predictions": predictions,
        }

    # Detection models return result.boxes
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return {
            "status": "ok",
            "model_type": "detection",
            "predicted_class": "No disease detected",
            "confidence": 0.0,
            "detections": [],
        }

    conf_list = _as_list(boxes.conf)
    cls_list = _as_list(boxes.cls)
    xyxy_list = _as_list(boxes.xyxy)

    detections = []
    for conf, cls_id, xyxy in zip(conf_list, cls_list, xyxy_list):
        conf_value = float(conf)
        if conf_value < max(CONFIDENCE_THRESHOLD, MATCH_THRESHOLD):
            continue

        class_id = int(cls_id)
        class_name = _resolve_class_name(class_id, result.names)
        if not _is_allowed_prediction(class_name):
            continue

        detections.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "confidence": round(conf_value, 4),
                "bbox": [round(float(coord), 2) for coord in xyxy],
            }
        )

    if not detections:
        raise HTTPException(
            status_code=404,
            detail="No match found. Uploaded image does not match your configured moringa classes.",
        )

    best_detection = max(detections, key=lambda item: item["confidence"])

    return {
        "status": "ok",
        "model_type": "detection",
        "predicted_class": best_detection["class_name"],
        "confidence": best_detection["confidence"],
        "detections": detections,
    }


@app.post("/explain")
def explain_disease(payload: ExplainRequest) -> dict[str, Any]:
    class_name = (payload.predicted_class or "").strip()
    if not class_name:
        raise HTTPException(status_code=400, detail="predicted_class is required.")

    guidance = _find_guidance(class_name)
    user_description = payload.user_description.strip()

    return {
        "status": "ok",
        "predicted_class": class_name,
        "confidence": payload.confidence,
        "disease_name": guidance["disease_name"],
        "problem": guidance["problem"],
        "cause": guidance["cause"],
        "spread_control": guidance["spread_control"],
        "user_description": user_description,
    }
