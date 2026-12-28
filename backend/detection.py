"""Parking space detection with the trained YOLO model (best.onnx)."""
import io
import os
from datetime import datetime, timezone

from fastapi import APIRouter, File, HTTPException, UploadFile
import numpy as np
from PIL import Image, ImageOps

import monitoring
import vision
from db import clean, db

MAX_BYTES = 10 * 1024 * 1024

router = APIRouter()


@router.post("/detect")
def detect(image: UploadFile = File(...)):
    data = image.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 10 MB.")
    try:
        # Apply phone rotation data so boxes line up with what the browser shows.
        picture = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="That file is not a readable image.")

    try:
        found = vision.detect_spaces(np.asarray(picture)[:, :, ::-1])  # models expect BGR
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Detection model file best.onnx is missing.")

    # Number the spaces roughly top to bottom, then left to right.
    found.sort(key=lambda f: (round(f["box"][1], 1), f["box"][0]))
    slots = []
    for number, space in enumerate(found, start=1):
        x1, y1, x2, y2 = space["box"]
        occupied = space["occupied"]
        monitoring.CONFIDENCE.observe(space["confidence"])
        monitoring.SPACES.labels("occupied" if occupied else "vacant").inc()
        slots.append({
            "id": f"S{number:03d}",
            "status": "Occupied" if occupied else "Vacant",
            "confidence": round(space["confidence"] * 100, 1),
            "box": {
                "left": f"{x1 * 100:.3f}%",
                "top": f"{y1 * 100:.3f}%",
                "width": f"{(x2 - x1) * 100:.3f}%",
                "height": f"{(y2 - y1) * 100:.3f}%",
            },
        })

    if not slots:
        monitoring.EMPTY_IMAGES.inc()
    taken = sum(slot["status"] == "Occupied" for slot in slots)
    note = (
        f"YOLO found {len(slots)} parking spaces in this image. Some spaces may be missed."
        if slots
        else "No parking spaces found. The model works best on overhead photos of parking lots."
    )
    avg_conf = round(sum(s["confidence"] for s in slots) / len(slots), 1) if slots else None
    summary = {
        "source": "model",
        "fileName": image.filename,
        "vehiclesDetected": taken,
        "vacantSlots": len(slots) - taken,
        "totalSlots": len(slots),
        "averageConfidence": avg_conf,
        "slots": slots,
        "note": note,
    }
    db.detections.insert_one({
        "ts": datetime.now(timezone.utc),
        "source": "model",
        "fileName": image.filename,
        "vehiclesDetected": taken,
        "vacantSlots": len(slots) - taken,
        "totalSlots": len(slots),
        "averageConfidence": avg_conf,
        "note": note,
        "slotSummary": [
            {"id": s["id"], "status": s["status"], "confidence": s["confidence"]}
            for s in slots[:50]
        ],
    })
    return summary


@router.get("/api/detections")
def list_detections(limit: int = 10):
    limit = max(1, min(limit, 50))
    return [clean(d) for d in db.detections.find().sort("ts", -1).limit(limit)]
