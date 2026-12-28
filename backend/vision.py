"""Vehicle detection (COCO YOLO) + space detection (best.pt) + slot geometry.

Both models run as ONNX files with onnxruntime, so the server does not need PyTorch.
After retraining, export again: yolo export model=best.pt format=onnx imgsz=640 dynamic=True
"""
import ast
import os
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).parent
SPACE_MODEL = os.getenv("SPACE_MODEL_PATH") or str(HERE / "best.onnx")
VEHICLE_MODEL = os.getenv("VEHICLE_MODEL_PATH") or str(HERE / "yolo11n.onnx")
CONFIDENCE = float(os.getenv("YOLO_CONFIDENCE", "0.25"))
VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}  # COCO class ids
SIZE = int(os.getenv("YOLO_IMGSZ", "640"))

_models = {}
_lock = Lock()


def _load(path):
    if path not in _models:
        if not Path(path).is_file():
            raise FileNotFoundError(f"YOLO model file not found: {path}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(os.getenv("MODEL_THREADS", "1"))
        options.enable_cpu_mem_arena = False  # keeps memory low on small servers
        session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        names = ast.literal_eval(session.get_modelmeta().custom_metadata_map["names"])
        _models[path] = session, names
    return _models[path]


def _predict(path, image, classes=None):
    """Run a model on a BGR image. Returns (name, class id, confidence, [x1, y1, x2, y2] in 0..1)."""
    h, w = image.shape[:2]
    scale = min(SIZE / h, SIZE / w)
    nw, nh = round(w * scale), round(h * scale)
    # Pad only up to the next multiple of 32, the same way the PyTorch model was run.
    pad_w, pad_h = (SIZE - nw) % 32, (SIZE - nh) % 32
    left, top = round(pad_w / 2 - 0.1), round(pad_h / 2 - 0.1)
    canvas = np.full((nh + pad_h, nw + pad_w, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255

    with _lock:
        session, names = _load(path)
        rows = session.run(None, {session.get_inputs()[0].name: blob})[0][0].T

    ids = rows[:, 4:].argmax(1)
    scores = rows[:, 4:].max(1)
    keep = scores > CONFIDENCE
    if classes:
        keep &= np.isin(ids, classes)
    rows, ids, scores = rows[keep], ids[keep], scores[keep]
    if not len(rows):
        return []
    cx, cy, bw, bh = rows[:, :4].T
    xywh = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], 1)
    picked = cv2.dnn.NMSBoxesBatched(xywh.tolist(), scores.tolist(), ids.tolist(), CONFIDENCE, 0.5)  # 0.5 = overlap limit PyTorch used
    found = []
    for i in np.array(picked).flatten()[:500]:
        x, y, width, height = xywh[i]
        box = [(x - left) / scale / w, (y - top) / scale / h,
               (x + width - left) / scale / w, (y + height - top) / scale / h]
        found.append((names[int(ids[i])], int(ids[i]), float(scores[i]), [min(max(float(v), 0.0), 1.0) for v in box]))
    return found


def detect_vehicles(frame):
    return [{"type": VEHICLES[cls], "confidence": conf, "box": box}
            for _, cls, conf, box in _predict(VEHICLE_MODEL, frame, classes=list(VEHICLES))]


def detect_spaces(frame):
    return [{"occupied": name == "space-occupied", "confidence": conf, "box": box}
            for name, _, conf, box in _predict(SPACE_MODEL, frame)]


def _rect(box):
    x1, y1, x2, y2 = box
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32) * 1000


def _poly(points):
    return cv2.convexHull(np.array(points, np.float32) * 1000)


def _overlap(a, b):
    return cv2.intersectConvexConvex(a, b)[0]


def analyse(slots, vehicles, spaces):
    """Return (per-slot state, vehicles outside slots, vehicles straddling two slots).

    A slot is occupied if the lower part of a vehicle box covers enough of it, or if
    best.pt reports an occupied space centred inside it. Coordinates are 0..1.
    """
    polys = {s["id"]: _poly(s["polygon"]) for s in slots}
    state = {sid: {"occupied": False, "vehicle": None, "confidence": 0.0} for sid in polys}
    outside, straddling = [], []
    for v in vehicles:
        x1, y1, x2, y2 = v["box"]
        foot = _rect([x1, y1 + (y2 - y1) * 0.35, x2, y2])
        area = max(cv2.contourArea(foot), 1e-6)
        shares = sorted(((_overlap(foot, p) / area, sid) for sid, p in polys.items()), reverse=True)
        if not shares or shares[0][0] < 0.15:
            outside.append(v)
            continue
        if len(shares) > 1 and shares[1][0] >= 0.3:
            straddling.append({**v, "slots": [shares[0][1], shares[1][1]]})
        for share, sid in shares:
            covered = share * area / max(cv2.contourArea(polys[sid]), 1e-6)
            if share >= 0.3 and covered >= 0.2:
                state[sid] = {"occupied": True, "vehicle": v["type"], "confidence": v["confidence"]}
    for space in spaces:
        x1, y1, x2, y2 = space["box"]
        centre = ((x1 + x2) * 500, (y1 + y2) * 500)
        for sid, p in polys.items():
            if space["occupied"] and not state[sid]["occupied"] and cv2.pointPolygonTest(p, centre, False) >= 0:
                state[sid] = {"occupied": True, "vehicle": "unknown", "confidence": space["confidence"]}
    return state, outside, straddling
