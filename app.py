import os
os.environ["BACKEND"] = "onnx"
os.environ["ONNX_PATH"] = "model_int8.onnx"
os.environ["DICTIONARY_PATH"] = "dictionary.json"

from gateway_app import app  # noqa: E402
