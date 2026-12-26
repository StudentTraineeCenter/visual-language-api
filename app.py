import glob
import os

onnx_files = sorted(glob.glob("*.onnx"))
if not onnx_files:
    raise RuntimeError("No .onnx model file found in /app!")

os.environ["BACKEND"] = "onnx"
os.environ["ONNX_PATH"] = onnx_files[0]
os.environ["DICTIONARY_PATH"] = "dictionary.json"

from gateway_app import app  # noqa: E402
