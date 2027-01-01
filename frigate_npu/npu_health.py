#!/usr/bin/env python3
"""Ask the running detector for its status, over the same socket Frigate uses.

Exit 0 when it answers and is fine, 1 when it does not answer or the last five
requests all failed. The container's healthcheck runs this; for people:

    docker exec frigate-npu /opt/ryzenai/bin/python /app/npu_health.py

Environment: HEALTH_ENDPOINT (default: BIND on 127.0.0.1), HEALTH_TIMEOUT (3 s).
"""
import json
import os
import sys

import zmq

bind = os.environ.get("BIND", "tcp://*:5555")
endpoint = os.environ.get("HEALTH_ENDPOINT") or bind.replace("*", "127.0.0.1").replace("0.0.0.0", "127.0.0.1")
timeout_ms = int(float(os.environ.get("HEALTH_TIMEOUT", "3")) * 1000)

sock = zmq.Context().socket(zmq.REQ)
sock.setsockopt(zmq.LINGER, 0)
sock.setsockopt(zmq.SNDTIMEO, timeout_ms)
sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
sock.connect(endpoint)
try:
    sock.send(json.dumps({"health": True}).encode())
    status = json.loads(sock.recv())
except Exception as exc:  # noqa: BLE001
    print(f"no answer from {endpoint}: {type(exc).__name__}: {exc}")
    sys.exit(1)
print(json.dumps(status))
sys.exit(0 if status.get("ok") else 1)
