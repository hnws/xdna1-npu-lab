"""Run Frigate's own LocalObjectDetector + zmq plugin against the NPU sidecar.

  docker run --rm --network frigate_default --entrypoint python3 -w /opt/frigate \
    -e PYTHONPATH=/opt/frigate -v $PWD/../models:/config/model_cache:ro \
    -v $PWD/test_frigate_side.py:/w/test.py:ro -v /path/to/image.jpg:/w/image.jpg:ro \
    ghcr.io/blakeblackshear/frigate:<your tag> /w/test.py

It prints what Frigate would detect in the picture and the round trip as Frigate
sees it. Works with Frigate 0.18 and 0.19. ENDPOINT overrides the sidecar address.
"""
import os
import time

import numpy as np
from PIL import Image

from frigate.detectors.detector_config import ModelConfig
from frigate.detectors.plugins.zmq_ipc import ZmqDetectorConfig
from frigate.object_detection.base import LocalObjectDetector

ENDPOINT = os.environ.get("ENDPOINT", "tcp://frigate-npu:5555")
LABELS = "/labelmap/coco-80.txt"

model = ModelConfig(path="/config/model_cache/yolo_nas_l_320_xint8_adaround.onnx", model_type="ssd",
                    width=320, height=320, input_tensor="nchw", input_pixel_format="rgb",
                    input_dtype="float", labelmap_path=LABELS)
cfg = ZmqDetectorConfig(type="zmq", endpoint=ENDPOINT, model=model)
det = LocalObjectDetector(detector_config=cfg, labels=LABELS)
offload = getattr(det.detect_api, "input_transform_offload", None)
print("input conversion:", {True: "in the sidecar (offload on)", False: "in Frigate (offload off)",
                            None: "in Frigate (this Frigate has no offload)"}[offload])

frame = np.asarray(Image.open("/w/image.jpg").convert("RGB").resize((320, 320)))[None]
print("detections:", [(l, round(s, 2), tuple(round(float(v), 3) for v in b)) for l, s, b in det.detect(frame, 0.4)])
for _ in range(10):
    det.detect_raw(frame)
lat = []
for _ in range(int(os.environ.get("N", "200"))):
    t0 = time.perf_counter(); det.detect_raw(frame); lat.append((time.perf_counter() - t0) * 1000)
print(f"Frigate-side round trip: median {np.median(lat):.1f} ms, p95 {np.percentile(lat, 95):.1f} ms, "
      f"p99 {np.percentile(lat, 99):.1f} ms, {1000 / np.mean(lat):.0f} detections/s max")
