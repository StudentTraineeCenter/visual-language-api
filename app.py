import gc
import glob
import os
from pathlib import Path

MODEL_FILE = Path("/tmp/model_int4.onnx")

if not MODEL_FILE.exists():
    parts = sorted(glob.glob("model_part_*"))
    if not parts:
        raise RuntimeError("No model_part_* files found!")
    with MODEL_FILE.open("wb") as out:
        for p in parts:
            path = Path(p)
            out.write(path.read_bytes())
            path.unlink()
    gc.collect()

os.environ["BACKEND"] = "onnx"
os.environ["ONNX_PATH"] = str(MODEL_FILE)
os.environ["DICTIONARY_PATH"] = "dictionary.json"

import onnxruntime as ort

_orig_session = ort.InferenceSession
def _low_mem_session(path, **kwargs):
    so = ort.SessionOptions()
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    return _orig_session(path, sess_options=so, **kwargs)
ort.InferenceSession = _low_mem_session

from gateway_app import app, onnx_session  # noqa: E402

print("Preloading ONNX session...")
onnx_session()
print("ONNX session ready!")
