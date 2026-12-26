import os
import urllib.request
from pathlib import Path

MODEL_URL = os.environ["MODEL_URL"]
MODEL_FILE = Path("/tmp/model_int8.onnx")

if not MODEL_FILE.exists():
    print("Downloading quantized ONNX model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)

os.environ["BACKEND"] = "onnx"
os.environ["ONNX_PATH"] = str(MODEL_FILE)
os.environ["DICTIONARY_PATH"] = "dictionary.json"

from gateway_app import app  # noqa: E402
