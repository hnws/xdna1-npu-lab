#!/usr/bin/env python3
"""Tests for the NPU sidecar. Run them inside the sidecar image.

Without a server (input conversion, result layout, fast decode against the plain one):

    docker run --rm --network none --entrypoint /opt/ryzenai/bin/python \
      -v $PWD/..:/w:ro -v /path/to/frames.npy:/frames.npy:ro frigate-npu \
      /w/frigate_npu/test_sidecar.py --frames /frames.npy \
      --model /w/models/yolo_nas_l_320_xint8_adaround.onnx

Against a running server, add --endpoint tcp://frigate-npu:5555 and the network:
protocol, both input forms, bad requests, latency. Before an update, --keep FILE stores the
running server's answers; afterwards --baseline FILE compares the new ones with them.

frames.npy is (N, 320, 320, 3) uint8 RGB, see collect_frames.py. Without --frames
the tests use noise, which finds no objects.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "yolonas_int8")]
import nas_raw  # noqa: E402
import npu_zmq_detector as det  # noqa: E402

S = det.SIZE
failed = []


def check(name, ok, detail=""):
    print(("ok    " if ok else "FAIL  ") + name + (f": {detail}" if detail else ""))
    if not ok:
        failed.append(name)


def frigate_transform(frame):
    """What Frigate does to a captured frame itself (object_detection/base.py, nchw + float)."""
    t = np.transpose(frame, (0, 3, 1, 2)).astype(np.float32)
    t /= 255
    return t


def old_to_frigate(dets):
    out = np.zeros((det.MAX_DET, 6), np.float32)
    for i, (x1, y1, x2, y2, score, cls) in enumerate(dets[:det.MAX_DET]):
        out[i] = [cls, score, *np.clip(np.array([y1, x1, y2, x2]) / S, 0.0, 1.0)]
    return out


def refuses(header, payload):
    try:
        det.to_model_input(header, payload)
    except (ValueError, KeyError, TypeError):
        return True
    return False


def unit_tests(frames):
    n = min(len(frames), 60)
    exact = contiguous = True
    for i in range(n):
        f = np.ascontiguousarray(frames[i])[None]
        want = frigate_transform(f)
        got = det.to_model_input({"shape": [1, S, S, 3], "dtype": "uint8", "input_tensor": "nchw",
                                  "input_dtype": "float"}, f.tobytes())
        exact &= np.array_equal(got, want) and got.dtype == np.float32
        contiguous &= got.flags.c_contiguous and got.shape == (1, 3, S, S)
        for header, payload in (
            ({"shape": [1, 3, S, S], "dtype": "float32"}, want.tobytes(order="C")),            # Frigate, no offload
            ({"shape": [1, S, S, 3], "dtype": "float32"}, (f.astype(np.float32) / 255).tobytes()),
            ({"shape": [1, 3, S, S], "dtype": "uint8"}, np.ascontiguousarray(f.transpose(0, 3, 1, 2)).tobytes()),
            ({"shape": [S, S, 3], "dtype": "uint8"}, f.tobytes()),
        ):
            got = det.to_model_input(header, payload)
            exact &= np.array_equal(got, want) and got.dtype == np.float32
            contiguous &= got.flags.c_contiguous and got.shape == (1, 3, S, S)
        got = det.to_model_input({"shape": [1, 3, S, S], "dtype": "float32"},   # float_denorm: 0..255
                                 np.ascontiguousarray(f.transpose(0, 3, 1, 2)).astype(np.float32).tobytes())
        exact &= np.array_equal(got, want) or f.max() <= 1
    check("input conversion equals Frigate's own, all five forms", exact, f"{n} frames")
    check("model input is (1, 3, 320, 320) float32, contiguous", contiguous)
    good = np.zeros((1, S, S, 3), np.uint8).tobytes()
    check("refuses a wrong frame size", refuses({"shape": [1, 640, 640, 3], "dtype": "uint8"}, bytes(640 * 640 * 3)))
    check("refuses a wrong byte count", refuses({"shape": [1, S, S, 3], "dtype": "uint8"}, good[:-1]))
    check("refuses a float32 header on uint8 bytes", refuses({"shape": [1, S, S, 3], "dtype": "float32"}, good))
    check("refuses another dtype", refuses({"shape": [1, S, S, 3], "dtype": "float64"}, bytes(S * S * 3 * 8)))
    check("refuses a header without a shape", refuses({"dtype": "uint8"}, good))
    rng = np.random.default_rng(1)
    same = True
    for k in (0, 1, 5, 20, 33):
        d = np.concatenate([rng.uniform(-40, 360, (k, 4)), rng.uniform(0, 1, (k, 1)),
                            rng.integers(0, 80, (k, 1))], 1).astype(np.float32)
        same &= np.array_equal(det.to_frigate(d), old_to_frigate(d))
    check("result layout equals the old row-by-row code", same)


class FakeSock:
    """Hands serve() a list of requests, then raises the stop flag."""

    def __init__(self, requests):
        self.requests, self.sent = list(requests), []

    def recv_multipart(self):
        import zmq

        if not self.requests:
            det._stop = True
            raise zmq.Again()
        return self.requests.pop(0)

    def send_multipart(self, frames):
        self.sent.append(frames)


class FakeSess:
    """run() follows a script: True answers with an empty picture, False raises."""

    def __init__(self, script):
        self.script, self.calls = list(script), 0

    def run(self, _names, _feed):
        self.calls += 1
        how = self.script.pop(0) if self.script else True
        if how is False:
            raise RuntimeError("the NPU said no")
        return [np.full((1, c, s, s), -10.0, np.float32) for s in (40, 20, 10) for c in (80, 68)]


class FakeWatchdog:
    def __init__(self):
        self.armed = self.disarmed = 0

    def arm(self, *_):
        self.armed += 1

    def disarm(self):
        self.disarmed += 1


def run_serve(requests, script):
    det._stop = False
    faults = []
    keep, det.record_fault = det.record_fault, lambda: faults.append(1)
    logging_off = det.log.disabled
    det.log.disabled = True
    sock, sess, dog, stats = FakeSock(requests), FakeSess(script), FakeWatchdog(), det.Stats()
    try:
        code = det.serve(sess, sock, stats, dog)
    finally:
        det.record_fault, det.log.disabled, det._stop = keep, logging_off, False
    return code, sock, sess, dog, stats, faults


def serve_tests():
    frame = [json.dumps({"shape": [1, S, S, 3], "dtype": "uint8"}).encode(), bytes(S * S * 3)]
    bad = [json.dumps({"shape": [1, 640, 640, 3], "dtype": "uint8"}).encode(), bytes(10)]
    hello = [json.dumps({"model_request": True, "model_name": "m.onnx"}).encode()]
    health = [json.dumps({"health": True}).encode()]

    code, sock, sess, dog, stats, faults = run_serve([frame, bad, hello, health, [b"junk"], frame], [])
    kinds = [len(r) for r in sock.sent]
    check("serve: one reply for every request, in order", code == 0 and kinds == [2, 1, 1, 1, 1, 2],
          f"reply frames {kinds}")
    check("serve: a good frame gets [header, 480 bytes]",
          json.loads(sock.sent[0][0]) == {"shape": [20, 6], "dtype": "float32"} and len(sock.sent[0][1]) == 480)
    check("serve: bad requests get zeros and do not reach the model",
          sock.sent[1] == [det.ZEROS] and sock.sent[4] == [det.ZEROS] and sess.calls == 2)
    check("serve: the handshake carries the offload flag",
          json.loads(sock.sent[2][0]).get("input_transform_offload") is det.OFFLOAD)
    check("serve: the watchdog is disarmed after every inference", dog.armed == dog.disarmed == 2)
    check("serve: counters", stats.total == 2 and stats.errors == 2 and not faults)

    code, sock, sess, dog, stats, faults = run_serve([frame] * 14, [False] * 14)
    check("serve: ten failed inferences in a row end the server with status 70",
          code == det.EXIT_NPU and len(sock.sent) == 10 and all(r == [det.ZEROS] for r in sock.sent)
          and len(faults) == 1 and dog.armed == dog.disarmed, f"replies {len(sock.sent)}, status {code}")

    code, sock, *_ , faults = run_serve([frame] * 9 + [bad] * 8 + [frame] * 3, [False] * 12)
    check("serve: bad requests neither count as NPU failures nor reset the count",
          code == det.EXIT_NPU and len(sock.sent) == 18, f"replies {len(sock.sent)}, status {code}")

    code, sock, *_ , faults = run_serve([frame] * 19, [False] * 9 + [True] + [False] * 9)
    check("serve: a good inference resets the count", code == 0 and len(sock.sent) == 19 and not faults)


def decode_tests(frames, model):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(model, sess_options=so, providers=["CPUExecutionProvider"])
    outs = [sess.run(None, {"images": nas_raw.preprocess(np.asarray(frames[i]))}) for i in range(len(frames))]
    for conf, iou in ((0.4, 0.5), (0.25, 0.5), (0.6, 0.4), (0.05, 0.7), (0.0, 0.5), (1.0, 0.5)):
        same = rows = 0
        for o in outs if conf else outs[:10]:
            a = nas_raw.decode_reference(o, conf=conf, iou=iou, max_det=20)
            b = nas_raw.decode(o, conf=conf, iou=iou, max_det=20)
            same += a.shape == b.shape and np.array_equal(a, b)
            rows += len(a)
        total = len(outs) if conf else 10
        check(f"fast decode equals the plain one at conf {conf}, iou {iou}", same == total,
              f"{same}/{total} frames, {rows} detections")
    for name, f in (("plain", nas_raw.decode_reference), ("fast", nas_raw.decode)):
        t = time.perf_counter()
        for o in outs:
            f(o, conf=det.CONF, iou=det.IOU, max_det=20)
        print(f"      {name} decode: {(time.perf_counter() - t) / len(outs) * 1000:.3f} ms a frame")


class Client:
    """The REQ side, as Frigate's zmq detector plugin sends it."""

    def __init__(self, endpoint, timeout_ms=30000):
        import zmq

        self.sock = zmq.Context().socket(zmq.REQ)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self.sock.connect(endpoint)

    def ask(self, *frames):
        self.sock.send_multipart(list(frames))
        return self.sock.recv_multipart()

    def ask_json(self, obj):
        return json.loads(self.ask(json.dumps(obj).encode())[0])

    def detect(self, frame, offload):
        """frame: (320, 320, 3) uint8. Returns the reply frames."""
        f = np.ascontiguousarray(frame)[None]
        if offload:
            header = {"shape": [1, S, S, 3], "dtype": "uint8", "model_type": "ssd",
                      "input_tensor": "nchw", "input_dtype": "float"}
            return self.ask(json.dumps(header).encode(), f.tobytes(order="C"))
        header = {"shape": [1, 3, S, S], "dtype": "float32", "model_type": "ssd"}
        return self.ask(json.dumps(header).encode(), frigate_transform(f).tobytes(order="C"))


def keep_answers(frames, args):
    """Only float32 requests, as every version of the sidecar and of Frigate speaks them."""
    c = Client(args.endpoint)
    n = min(len(frames), args.count)
    answers = np.zeros((n, det.MAX_DET, 6), np.float32)
    lat = []
    for i in range(n):
        t0 = time.perf_counter()
        reply = c.detect(frames[i], offload=False)
        lat.append((time.perf_counter() - t0) * 1000)
        answers[i] = np.frombuffer(reply[-1], np.float32).reshape(det.MAX_DET, 6)
    np.save(args.keep, answers)
    print(f"{n} answers kept in {args.keep}: {int((answers[:, :, 1] > 0).sum())} detections in "
          f"{int((answers[:, 0, 1] > 0).sum())} frames; round trip median {np.median(lat):.2f} ms")


def server_tests(frames, args):
    c = Client(args.endpoint)
    hs = c.ask_json({"model_request": True, "model_name": "yolo_nas_l_320_xint8_adaround.onnx"})
    check("handshake says the model is ready", hs.get("model_available") is True and hs.get("model_loaded") is True)
    print(f"      input_transform_offload: {hs.get('input_transform_offload')}")
    if args.offload is not None:
        check("handshake offload flag is as expected", hs.get("input_transform_offload") is bool(args.offload))
    st = c.ask_json({"health": True})
    check("status request is answered, model loaded", st.get("ok") is True and st.get("ready") is True, json.dumps(st))

    n = min(len(frames), args.count)
    answers = np.zeros((n, det.MAX_DET, 6), np.float32)
    layout = both_equal = ordered = in_range = True
    for i in range(n):
        a, b = c.detect(frames[i], offload=False), c.detect(frames[i], offload=True)
        layout &= (len(a) == 2 and json.loads(a[0]) == {"shape": [20, 6], "dtype": "float32"} and len(a[1]) == 480)
        both_equal &= a[1] == b[1]
        r = np.frombuffer(a[1], np.float32).reshape(20, 6)
        answers[i] = r
        ordered &= bool(np.all(np.diff(r[:, 1]) <= 0))
        in_range &= bool(r[:, 2:].min() >= 0 and r[:, 2:].max() <= 1)
    found = int((answers[:, :, 1] > 0).sum())
    check("reply is [header, 480 bytes] with shape [20, 6]", layout, f"{n} frames")
    check("float32 request and uint8 request give the same answer", both_equal, f"{n} frames, {found} detections")
    check("rows come best score first", ordered)
    check("coordinates are within 0..1", in_range)
    if args.save:
        np.save(args.save, answers)
        print(f"      answers kept in {args.save}")
    if args.baseline:
        base = np.load(args.baseline)[:n]
        same = int(sum(np.array_equal(base[i], answers[i]) for i in range(n)))
        diff = float(np.abs(base - answers).max())
        check("answers equal the ones kept earlier", same == n, f"{same}/{n} frames identical, largest difference {diff:.2e}")

    if args.skip_bad:
        bad = []
    else:
        bad_request_tests(c, frames, answers)
    latency(c, frames, n, args)


def bad_request_tests(c, frames, answers):
    bad = [
        [b"this is not json"],
        [b"42"],
        [json.dumps({"shape": [1, S, S, 3], "dtype": "uint8"}).encode()],
        [json.dumps({"shape": [1, 640, 640, 3], "dtype": "uint8"}).encode(), bytes(640 * 640 * 3)],
        [json.dumps({"shape": [1, S, S, 3], "dtype": "uint8"}).encode(), bytes(100)],
        [json.dumps({"shape": [1, S, S, 3], "dtype": "float64"}).encode(), bytes(S * S * 3 * 8)],
    ]
    before = c.ask_json({"health": True})["failed"]
    zero = all(r == [det.ZEROS] for r in (c.ask(*b) for b in bad))
    check("bad requests get one frame of zeros", zero, f"{len(bad)} kinds")
    st = c.ask_json({"health": True})
    check("status counts them and turns not ok after five in a row",
          st["failed"] - before == len(bad) and st["ok"] is False, f"failed_in_a_row {st['failed_in_a_row']}")
    ok_again = c.detect(frames[0], offload=True)[1] == answers[0].tobytes()
    st = c.ask_json({"health": True})
    check("the next good request is answered and status is ok again", ok_again and st["ok"] is True)


def latency(c, frames, n, args):
    for offload in (False, True):
        for i in range(10):
            c.detect(frames[i % n], offload)
        lat = []
        for i in range(args.timed):
            f = np.ascontiguousarray(frames[i % n])[None]
            t0 = time.perf_counter()
            c.detect(frames[i % n], offload)
            lat.append((time.perf_counter() - t0) * 1000)
        print(f"      round trip, {'uint8 (offload)' if offload else 'float32        '}: median {np.median(lat):.2f} ms, "
              f"p95 {np.percentile(lat, 95):.2f} ms over {len(lat)} requests (includes this client's own conversion)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", help="(N, 320, 320, 3) uint8 .npy")
    ap.add_argument("--model", help="run the decode comparison with this ONNX on the CPU")
    ap.add_argument("--endpoint", help="test a running server, e.g. tcp://frigate-npu:5555")
    ap.add_argument("--offload", type=int, choices=(0, 1), help="the offload flag the handshake must show")
    ap.add_argument("--count", type=int, default=100, help="frames sent to the server")
    ap.add_argument("--timed", type=int, default=200, help="requests per latency run")
    ap.add_argument("--save", help="keep the server's answers in this .npy")
    ap.add_argument("--baseline", help="compare the server's answers with this .npy")
    ap.add_argument("--keep", help="only send float32 frames and keep the answers in this .npy; "
                                   "works with any version of the sidecar, so use it before an update")
    ap.add_argument("--skip-unit", action="store_true")
    ap.add_argument("--skip-bad", action="store_true",
                    help="send no bad requests: use it on the server Frigate is using, "
                         "whose requests would upset the failure counts this test checks")
    args = ap.parse_args()
    if args.frames:
        frames = np.load(args.frames, mmap_mode="r")
    else:
        frames = np.random.default_rng(0).integers(0, 256, (40, S, S, 3), dtype=np.uint8)
    print(f"{len(frames)} test frames")
    if args.keep:
        keep_answers(frames, args)
        return
    if not args.skip_unit:
        unit_tests(frames)
        serve_tests()
        if args.model:
            decode_tests(frames, args.model)
    if args.endpoint:
        server_tests(frames, args)
    print("FAILED: " + ", ".join(failed) if failed else "all passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
