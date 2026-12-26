import os
os.environ["BACKEND"] = "onnx"
os.environ["ONNX_PATH"] = "model.onnx"
os.environ["DICTIONARY_PATH"] = "dictionary.json"

from gateway_app import app, onnx_session  # noqa: E402

onnx_session()
print("Lightweight MobileNetV3 ONNX session ready!")
