import glob
import os
from pathlib import Path

MODEL_FILE = Path("/tmp/model_int8.onnx")

if not MODEL_FILE.exists():
    parts = sorted(glob.glob("model_part_*"))
    if not parts:
        raise RuntimeError("No model_part_* files found!")
    with MODEL_FILE.open("wb") as out:
        for p in parts:
            out.write(Path(p).read_bytes())

os.environ["BACKEND"] = "onnx"
os.environ["ONNX_PATH"] = str(MODEL_FILE)
os.environ["DICTIONARY_PATH"] = "dictionary.json"

from gateway_app import app  # noqa: E402
