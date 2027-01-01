#!/usr/bin/env python3
"""Build a test set for test_sidecar.py from your own cameras, through Frigate's API.

For each camera named: the current frame and the snapshots of its latest events,
each whole and as two random crops (Frigate also sends crops), resized to 320x320.
Run it in Frigate's image, which has Pillow and numpy:

    docker run --rm --network frigate_default --entrypoint python3 -v $PWD:/w -w /w \
      ghcr.io/blakeblackshear/frigate:<your tag> collect_frames.py --out frames.npy cam1 cam2

The result holds pictures from your cameras. Keep it out of git (*.npy is ignored).
"""
import argparse
import io
import json
import urllib.request

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("cameras", nargs="+", help="camera names as in Frigate's config")
ap.add_argument("--api", default="http://frigate:5000/api")
ap.add_argument("--out", default="frames.npy")
ap.add_argument("--events", type=int, default=30, help="event snapshots per camera")
args = ap.parse_args()


def get(path):
    with urllib.request.urlopen(args.api + path, timeout=20) as r:
        return r.read()


rng = np.random.default_rng(1)
frames = []


def add(data):
    im = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = im.size
    frames.append(np.asarray(im.resize((320, 320))))
    for _ in range(2):
        s = int(min(w, h) * rng.uniform(0.35, 0.9))
        x0, y0 = int(rng.integers(0, w - s + 1)), int(rng.integers(0, h - s + 1))
        frames.append(np.asarray(im.crop((x0, y0, x0 + s, y0 + s)).resize((320, 320))))


for cam in args.cameras:
    before = len(frames)
    add(get(f"/{cam}/latest.jpg"))
    for ev in json.loads(get(f"/events?cameras={cam}&has_snapshot=1&limit={args.events}")):
        for name in ("snapshot-clean.webp", "snapshot.jpg?bbox=0&timestamp=0&crop=0"):
            try:
                add(get(f"/events/{ev['id']}/{name}"))
                break
            except Exception:  # noqa: BLE001  (an event without that file)
                continue
    print(f"{cam}: {len(frames) - before} frames")
np.save(args.out, np.stack(frames).astype(np.uint8))
print(f"{len(frames)} frames in {args.out}")
