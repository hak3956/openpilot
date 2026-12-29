# The network that finds people, two-wheelers, cars and trucks (v32)

- `yolox_tiny.1/2.trt10.3.0.engine`, `make_engine.py` and `LICENSE` come from https://github.com/leehyuk1108/carrotpilot (branch WIP-FR,
  `tools/jetlink/cars`), unchanged. How they were made is in `make_engine.py`.
- The network is YOLOX-tiny of Megvii, https://github.com/Megvii-BaseDetection/YOLOX, release 0.1.1rc0, `yolox_tiny.onnx`
  (sha256 `427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7`), trained on COCO, Apache License 2.0 (`LICENSE`).
- The two files work with TensorRT 10.3.0 on Orin (L4T 36.4) only. With anything else nothing is looked for, the HUD goes on.
- Their author built them on an Orin NX and had not loaded them on an Orin Nano, which has the same chip.
