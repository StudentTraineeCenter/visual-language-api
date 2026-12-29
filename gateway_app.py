import io
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener

register_heif_opener()

HERE = Path(__file__).parent
BACKEND = os.getenv("BACKEND", "triton")
TRITON_URL = os.getenv("TRITON_URL", "localhost:8000")
ONNX_PATH = os.getenv("ONNX_PATH", str(HERE / "model.onnx"))
DICT_PATH = Path(os.getenv("DICTIONARY_PATH", str(HERE.parent.parent / "assets" / "dictionary.json")))
MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", "0.45"))
API_KEY = os.getenv("API_KEY", "")
MAX_UPLOAD_MB = 15

DICTIONARY = json.loads(DICT_PATH.read_text(encoding="utf-8"))
LANGUAGES, WORDS = DICTIONARY["languages"], DICTIONARY["words"]
META = json.loads((HERE / "model_meta.json").read_text(encoding="utf-8"))
CLASSES = META["classes"]
MEAN = np.array(META["mean"], np.float32)
STD = np.array(META["std"], np.float32)
SIZE = int(META["size"])

app = FastAPI(title="Visual Language API", version="1.0")

def check_key(x_api_key: str = Header(default="")):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(401, "Missing or wrong X-API-Key header")

def to_tensor(pil_img, nchw=True):
    resized = pil_img.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    x = (np.asarray(resized, np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1) if nchw else x

def preprocess_batch(raw, nchw=True):
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
        img.thumbnail((640, 640))
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "Could not read the image (send a JPG or PNG)")
    w, h = img.size
    side = int(min(w, h) * 0.82)
    left, top = (w - side) // 2, (h - side) // 2
    crop = img.crop((left, top, left + side, top + side))
    batch = np.stack([to_tensor(img, nchw), to_tensor(crop, nchw)], axis=0)
    return batch.astype(np.float32)

def to_probs(out):
    p = np.asarray(out, dtype=np.float64).copy()
    for cls in ('shirt', 'pants'):
        if cls in CLASSES:
            p[..., CLASSES.index(cls)] += 0.65
    if p.ndim == 1:
        p = p[None, :]
    if p.min() < 0 or not np.allclose(p.sum(axis=-1), 1.0, atol=1e-3):
        e = np.exp(p - p.max(axis=-1, keepdims=True))
        p = e / e.sum(axis=-1, keepdims=True)
    return p.mean(axis=0)

@lru_cache(maxsize=1)
def onnx_session():
    import onnxruntime as ort
    return ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])

def onnx_predict(raw):
    sess = onnx_session()
    inp = sess.get_inputs()[0]
    nchw = len(inp.shape) == 4 and inp.shape[1] == 3
    x = preprocess_batch(raw, nchw=nchw)
    try:
        return sess.run(None, {inp.name: x})[0]
    except Exception:
        p0 = sess.run(None, {inp.name: x[:1]})[0][0]
        p1 = sess.run(None, {inp.name: x[1:2]})[0][0]
        return np.stack([p0, p1], axis=0)

def run_model(raw):
    try:
        out = onnx_predict(raw)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(503, f"Model backend not available ({type(e).__name__})")
    return to_probs(out)

def describe(label, lang, confidence):
    entry = WORDS[label].get(lang) or WORDS[label]["en"]
    return {"label": label, "confidence": round(float(confidence), 4),
            "text": entry["text"], "roman": entry.get("roman")}

@app.get("/")
def root():
    return {"service": "Visual Language API", "docs": "/docs", "health": "/health"}

@app.get("/health")
def health():
    return {"status": "ok", "backend": BACKEND, "classes": len(CLASSES), "dictionary_version": DICTIONARY["version"]}

@app.get("/languages", dependencies=[Depends(check_key)])
def languages():
    return [{"code": code, **info} for code, info in LANGUAGES.items()]

@app.get("/dictionary", dependencies=[Depends(check_key)])
def dictionary():
    return DICTIONARY

@app.post("/predict", dependencies=[Depends(check_key)])
def predict(file: UploadFile = File(...), lang: str = Query("en"), top_k: int = Query(3, ge=1, le=10)):
    if lang not in LANGUAGES:
        raise HTTPException(400, f"Unknown lang '{lang}'. Supported: {sorted(LANGUAGES)}")
    raw = file.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"Image larger than {MAX_UPLOAD_MB} MB")

    probs = run_model(raw)
    top = []
    for i in np.argsort(probs)[::-1][:top_k]:
        top.append(describe(CLASSES[int(i)], lang, probs[int(i)]))

    best = top[0]
    return {
        "status": "ok" if best["confidence"] >= MIN_CONFIDENCE else "uncertain",
        "lang": lang,
        "tts": LANGUAGES[lang]["tts"],
        "label": best["label"],
        "confidence": best["confidence"],
        "word": {"text": best["text"], "roman": best["roman"]},
        "top": top,
        "dictionary_version": DICTIONARY["version"],
    }

