#!/usr/bin/env python3
"""Frigate ZMQ detector backend running YOLO-NAS (XINT8) on the XDNA 1 NPU.

Frigate's built-in `zmq` detector sends each detection frame over ZeroMQ
(REQ/REP) and expects Frigate's (20, 6) float32 detection array back: rows
[class_id, score, y_min, x_min, y_max, x_max], coordinates 0..1, best score
first. This server answers those requests with AMD's Vitis AI runtime on the
NPU, so Frigate itself needs no custom image -- only a detector config change.

Frigate config, 0.19 and later (the model file must exist in Frigate's
/config/model_cache, but inference happens here):

    models:
      - scene: default
        path: /config/model_cache/yolo_nas_l_320_xint8_adaround.onnx
        model_type: ssd
        width: 320
        height: 320
        input_tensor: nchw
        input_pixel_format: rgb
        input_dtype: float
        labelmap_path: /labelmap/coco-80.txt
        devices:
          - zmq:tcp://frigate-npu:5555

Frigate 0.18 takes the same model settings in a `model:` block, plus
`detectors: {npu: {type: zmq, endpoint: tcp://frigate-npu:5555}}`.

Besides answering requests, the server:
  * takes over Frigate's input conversion (Frigate 0.19+, "input transform
    offload"): Frigate then sends the frame as captured, 0.3 MB of uint8
    instead of 1.2 MB of float32, and the conversion happens here;
  * answers on its port from the first moment, also while the model loads.
    Frigate asks for the model once when its detector process starts and waits
    30 s; without an answer it never asks again. Until the model is loaded,
    frames are answered with "nothing found";
  * ends itself when the NPU stops working, so that Docker starts a fresh
    container: an inference that does not come back within INFER_TIMEOUT
    (a hung NPU command never returns), or ten inferences in a row that fail;
  * waits before it uses the NPU again when that happened twice or more within
    30 minutes (15 s, doubling up to 5 minutes);
  * stops at once on `docker stop`;
  * answers a status request (npu_health.py, used by the container healthcheck);
  * logs every STATS_EVERY seconds how many detections it served and how long
    they took, and says so when they are slow.

Environment:
  MODEL          path of the XINT8 raw-head ONNX
  BIND           default tcp://*:5555
  CACHE_DIR      Vitis AI compile cache, default /cache
  CONF, IOU      score threshold 0.4, NMS overlap 0.5
  OFFLOAD        1 (default): do Frigate's input conversion here; 0: leave it to Frigate
  INFER_TIMEOUT  seconds one inference may take before the server ends itself, default 10; 0: no limit
  LOAD_TIMEOUT   the same for loading the model (the first load compiles it), default 1800; 0: no limit
  SLOW_MS        warn when the average of a stats period is above this, default 30
  STATS_EVERY    seconds between stats lines, default 300
  PROVIDER       npu (default); cpu runs the model on the CPU, for tests only
"""
import faulthandler
import json
import logging
import os
import signal
import sys
import threading
import time

import numpy as np
import zmq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nas_raw  # noqa: E402  (raw-head decode + NMS)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("frigate-npu")


def _flag(name, default):
    return os.environ.get(name, default).strip().lower() not in ("", "0", "false", "no", "off")


MODEL = os.environ.get("MODEL", "/models/yolo_nas_l_320_xint8_adaround.onnx")
BIND = os.environ.get("BIND", "tcp://*:5555")
CACHE_DIR = os.environ.get("CACHE_DIR", "/cache")
CONF = float(os.environ.get("CONF", "0.4"))
IOU = float(os.environ.get("IOU", "0.5"))
OFFLOAD = _flag("OFFLOAD", "1")
INFER_TIMEOUT = max(0.0, float(os.environ.get("INFER_TIMEOUT", "10")))
LOAD_TIMEOUT = max(0.0, float(os.environ.get("LOAD_TIMEOUT", "1800")))
SLOW_MS = float(os.environ.get("SLOW_MS", "30"))
STATS_EVERY = float(os.environ.get("STATS_EVERY", "300"))
PROVIDER = os.environ.get("PROVIDER", "npu").strip().lower()
NPU_POWER = os.environ.get("NPU_POWER", "/sys/class/accel/accel0/device/power")
FAULT_FILE = os.path.join(CACHE_DIR, "npu_faults.json")
FAULT_WINDOW = 1800  # seconds a fault counts towards the start delay
MAX_FAILED_IN_A_ROW = 10  # inferences; then the server ends itself
MAX_DET = 20
SIZE = nas_raw.SIZE
EXIT_NPU = 70  # the NPU hung or kept failing

ZEROS = np.zeros((MAX_DET, 6), np.float32).tobytes()  # Frigate reads this as "nothing found"
REPLY_HEADER = json.dumps({"shape": [MAX_DET, 6], "dtype": "float32"}).encode()
HANDSHAKE = json.dumps({"model_available": True, "model_loaded": True, "model_saved": True,
                        "input_transform_offload": OFFLOAD}).encode()

_stop = False  # set by SIGTERM and SIGINT


def _on_signal(*_):
    global _stop
    _stop = True


def catch_signals():
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)


def npu_session():
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    t0 = time.time()
    if PROVIDER == "cpu":
        log.warning("PROVIDER=cpu: the model runs on the CPU. This is for tests, not for Frigate.")
        sess = ort.InferenceSession(MODEL, sess_options=so, providers=["CPUExecutionProvider"])
        log.info("loaded %s in %.0fs", MODEL, time.time() - t0)
        return sess
    report = f"/tmp/vitisai_report_{os.getpid()}.json"
    os.environ["XLNX_ONNX_EP_REPORT_FILE"] = report
    popts = {
        "target": "X1",
        "xclbin": os.environ["XLNX_VART_FIRMWARE"],
        "cache_dir": CACHE_DIR,
        "cache_key": os.path.splitext(os.path.basename(MODEL))[0],
        "enable_cache_file_io_in_mem": "0",
        "xlnx_enable_py3_round": 0,  # required on Phoenix, else silent CPU fallback
    }
    sess = ort.InferenceSession(MODEL, sess_options=so, providers=["VitisAIExecutionProvider"],
                                provider_options=[popts])
    log.info("loaded %s in %.0fs", MODEL, time.time() - t0)
    if os.path.exists(report):
        stats = {d.get("name"): d for d in json.load(open(report)).get("deviceStat", [])}
        npu, total = stats.get("NPU", {}).get("nodeNum", 0), stats.get("all", {}).get("nodeNum", 0)
        log.info("partition: %d/%d nodes on the NPU", npu, total)
        if not npu:
            raise SystemExit("nothing placed on the NPU -- refusing to serve detections from the CPU")
    return sess


def to_model_input(header, payload):
    """One request's frame -> (1, 3, 320, 320) float32 RGB 0..1 for the model.

    Two forms arrive. With input transform offload Frigate sends the frame as
    captured: uint8, (1, 320, 320, 3). Without it (Frigate 0.18, or OFFLOAD=0)
    Frigate has converted it already: float32, (1, 3, 320, 320), 0..1.
    The uint8 conversion gives the same bits as Frigate's own
    (`astype(float32)`, then `/= 255`).
    """
    dtype = header.get("dtype", "float32")
    if dtype not in ("uint8", "float32"):
        raise ValueError(f"dtype {dtype!r} is not uint8 or float32")
    shape = tuple(int(v) for v in header["shape"])
    if len(shape) == 3:
        shape = (1, *shape)
    if shape == (1, SIZE, SIZE, 3):
        nhwc = True
    elif shape == (1, 3, SIZE, SIZE):
        nhwc = False
    else:
        raise ValueError(f"shape {list(shape)} is not a {SIZE}x{SIZE} RGB frame")
    want = 3 * SIZE * SIZE * (1 if dtype == "uint8" else 4)
    if len(payload) != want:
        raise ValueError(f"frame is {len(payload)} bytes, {want} expected for {dtype} {list(shape)}")
    x = np.frombuffer(payload, dtype=dtype).reshape(shape)
    if nhwc:
        x = x.transpose(0, 3, 1, 2)
    if dtype == "uint8":
        out = np.empty((1, 3, SIZE, SIZE), np.float32)
        np.divide(x, np.float32(255), out=out)
        return out
    if x.max() > 1.5:  # input_dtype float_denorm: 0..255
        return np.ascontiguousarray(x / np.float32(255))
    return np.ascontiguousarray(x)


def to_frigate(dets):
    """nas_raw.decode rows [x1, y1, x2, y2, score, cls] (320 px) -> Frigate (20, 6)."""
    out = np.zeros((MAX_DET, 6), np.float32)
    n = min(len(dets), MAX_DET)
    if n:
        d = dets[:n]
        out[:n, 0] = d[:, 5]
        out[:n, 1] = d[:, 4]
        out[:n, 2:] = np.clip(d[:, [1, 0, 3, 2]] / SIZE, 0.0, 1.0)
    return out


def npu_power():
    """The kernel's power setting of the NPU, for the log."""
    state = []
    for name in ("control", "runtime_status"):
        try:
            state.append(f"{name}={open(os.path.join(NPU_POWER, name)).read().strip()}")
        except OSError:
            state.append(f"{name}=?")
    return ", ".join(state)


class Stats:
    """Counters behind the stats line and the status reply."""

    def __init__(self):
        self.started = time.time()
        self.ready = False  # the model is loaded
        self.not_ready = 0  # frames answered with "nothing found" before that
        self.total = 0
        self.errors = 0
        self.errors_in_a_row = 0
        self.last_error = ""
        self.last_ok = 0.0
        self.last_ms = 0.0
        self.last_period = {}
        self._error_logged = 0.0
        self._errors_not_logged = 0
        self._new_period()

    def _new_period(self):
        self.t0 = time.monotonic()
        self.cpu0 = time.process_time()
        self.lat = []
        self.stage = [0.0, 0.0, 0.0]  # seconds: input conversion, inference, decode
        self.period_errors = 0

    def ok(self, t_input, t_infer, t_decode):
        ms = (t_input + t_infer + t_decode) * 1000
        self.lat.append(ms)
        self.stage[0] += t_input
        self.stage[1] += t_infer
        self.stage[2] += t_decode
        self.total += 1
        self.errors_in_a_row = 0
        self.last_ok = time.time()
        self.last_ms = ms

    def error(self, exc, refused):
        """refused: the request was wrong. Otherwise the inference failed on this side."""
        self.errors += 1
        self.period_errors += 1
        self.errors_in_a_row += 1
        self.last_error = f"{type(exc).__name__}: {exc}"
        now = time.monotonic()
        if now - self._error_logged < 10:  # a wrong Frigate setting fails 40 times a second
            self._errors_not_logged += 1
            return
        more = f" ({self._errors_not_logged} more since the last one logged)" if self._errors_not_logged else ""
        self._error_logged, self._errors_not_logged = now, 0
        if refused:
            log.error("request refused, answered with no detections: %s%s", self.last_error, more)
        else:
            log.error("inference failed, answered with no detections%s", more, exc_info=exc)

    def log_if_due(self):
        dt = time.monotonic() - self.t0
        if dt < STATS_EVERY:
            return
        n = len(self.lat)
        errors = f", {self.period_errors} failed" if self.period_errors else ""
        if n:
            lat = np.asarray(self.lat)
            avg, (p50, p95) = float(lat.mean()), np.percentile(lat, [50, 95])
            cpu = (time.process_time() - self.cpu0) / n * 1000
            self.last_period = {"detections": n, "per_s": round(n / dt, 1), "avg_ms": round(avg, 1),
                                "p50_ms": round(float(p50), 1), "p95_ms": round(float(p95), 1),
                                "max_ms": round(float(lat.max()), 1), "failed": self.period_errors}
            log.info("%d detections in %.0fs (%.1f/s), %.1f ms average (p50 %.1f, p95 %.1f, max %.1f; "
                     "input %.2f + %s %.1f + decode %.2f; %.1f ms CPU each)%s",
                     n, dt, n / dt, avg, p50, p95, lat.max(), self.stage[0] / n * 1000,
                     "CPU" if PROVIDER == "cpu" else "NPU", self.stage[1] / n * 1000,
                     self.stage[2] / n * 1000, cpu, errors)
            if avg > SLOW_MS and PROVIDER != "cpu":
                log.warning("slow: %.1f ms average, above %.0f ms. NPU power: %s. Twice the usual time "
                            "means the NPU clock is at its lowest level (README, Gotchas).",
                            avg, SLOW_MS, npu_power())
        else:
            self.last_period = {"detections": 0, "failed": self.period_errors}
            log.info("0 detections in %.0fs%s", dt, errors)
        self._new_period()

    def status(self):
        now = time.time()
        return {
            "ok": self.errors_in_a_row < 5,
            "ready": self.ready,
            "model": os.path.basename(MODEL),
            "provider": PROVIDER,
            "input_transform_offload": OFFLOAD,
            "uptime_s": round(now - self.started),
            "detections": self.total,
            "failed": self.errors,
            "failed_in_a_row": self.errors_in_a_row,
            "last_error": self.last_error,
            "last_detection_s_ago": round(now - self.last_ok, 1) if self.last_ok else None,
            "last_ms": round(self.last_ms, 1),
            "last_period": self.last_period,
            "frames_before_ready": self.not_ready,
        }


def recent_faults():
    try:
        times = json.load(open(FAULT_FILE))["faults"]
        return [t for t in times if time.time() - FAULT_WINDOW < t <= time.time()]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def record_fault():
    """Remember that the NPU hung or failed, for the delay at the next start."""
    faults = recent_faults() + [time.time()]  # read before the file is opened for writing
    try:
        with open(FAULT_FILE, "w") as f:
            json.dump({"faults": faults}, f)
    except OSError as exc:
        log.error("could not write %s: %s", FAULT_FILE, exc)


def wait_after_faults():
    """After repeated faults, wait before using the NPU again instead of restarting in a tight loop."""
    n = len(recent_faults())
    if n < 2:
        return
    delay = min(300, 15 * 2 ** (n - 2))
    log.warning("the NPU hung or failed %d times in the last %d minutes; waiting %d s before the next "
                "try. Frigate gets no detections until then.", n, FAULT_WINDOW // 60, delay)
    end = time.monotonic() + delay
    while time.monotonic() < end and not _stop:
        time.sleep(0.2)


class Watchdog(threading.Thread):
    """Ends the process when a call into the NPU runtime takes longer than its limit.

    A hung NPU command never returns, so the thread that waits for it cannot
    notice. Exit status 70 makes Docker's restart policy start a fresh container.
    """

    def __init__(self):
        super().__init__(daemon=True, name="watchdog")
        self._armed = None  # (time.monotonic() at the start, limit in seconds, what runs)

    def arm(self, limit, what):
        self._armed = (time.monotonic(), limit, what) if limit > 0 else None

    def disarm(self):
        self._armed = None

    def run(self):
        while True:
            time.sleep(0.5)
            armed = self._armed
            if armed is None:
                continue
            since, limit, what = armed
            if time.monotonic() - since > limit:
                try:
                    log.critical("%s did not come back within %g s (NPU power: %s); ending so that "
                                 "Docker starts a fresh container", what, limit, npu_power())
                    record_fault()
                    faulthandler.dump_traceback()
                finally:
                    os._exit(EXIT_NPU)


def standby(sock, stats, loaded):
    """Answer while the model is not loaded: during the load and during the wait after faults.

    Frigate's detector process asks for the model once, when it starts, and
    waits 30 s. Without an answer it never asks again, and detection stays off
    until Frigate is restarted. So the model question gets "ready" at once, and
    frames get "nothing found" until the model is there.
    """
    while not loaded.is_set():
        try:
            frames = sock.recv_multipart()
        except zmq.Again:
            continue
        try:
            header = json.loads(frames[0])
            if header.get("health"):
                reply = [json.dumps(stats.status()).encode()]
            elif header.get("model_request") or header.get("model_data"):
                log.info("Frigate asked for model %s; it is still loading here, frames get no detections "
                         "until then", header.get("model_name"))
                reply = [HANDSHAKE]
            else:
                stats.not_ready += 1
                reply = [ZEROS]
        except Exception:  # noqa: BLE001  (a request that is not JSON)
            reply = [ZEROS]
        sock.send_multipart(reply)


def serve(sess, sock, stats, watchdog):
    """Answer requests until a stop signal (returns 0) or until the NPU keeps failing (EXIT_NPU)."""
    asked_for = set()
    failed_in_a_row = 0
    while not _stop:
        try:
            frames = sock.recv_multipart()
        except zmq.Again:  # nothing for half a second: look at the stop flag and the clock
            stats.log_if_due()
            continue
        try:
            header = json.loads(frames[0])
            if header.get("health"):
                reply = [json.dumps(stats.status()).encode()]
            elif header.get("model_request") or header.get("model_data"):
                # The model is fixed on this side; tell Frigate it is ready so
                # it never tries to transfer its file.
                name = header.get("model_name")
                log.info("Frigate asked for model %s; serving %s, input conversion %s", name,
                         os.path.basename(MODEL), "here" if OFFLOAD else "in Frigate")
                if name and name != os.path.basename(MODEL) and name not in asked_for:
                    asked_for.add(name)
                    log.warning("Frigate's model is %s, this server runs %s. Frigate's model settings "
                                "(size, labelmap) must fit the model served here.", name,
                                os.path.basename(MODEL))
                reply = [HANDSHAKE]
            else:
                t0 = time.perf_counter()
                x = to_model_input(header, frames[1])
                t1 = time.perf_counter()
                try:
                    watchdog.arm(INFER_TIMEOUT, "an inference")
                    outputs = sess.run(None, {"images": x})
                    watchdog.disarm()
                    t2 = time.perf_counter()
                    out = to_frigate(nas_raw.decode(outputs, conf=CONF, iou=IOU, max_det=MAX_DET))
                except Exception as exc:  # noqa: BLE001  (the fault is on this side, not in the request)
                    watchdog.disarm()
                    failed_in_a_row += 1
                    stats.error(exc, refused=False)
                    reply = [ZEROS]
                else:
                    failed_in_a_row = 0
                    stats.ok(t1 - t0, t2 - t1, time.perf_counter() - t2)
                    reply = [REPLY_HEADER, out.tobytes()]
        except Exception as exc:  # noqa: BLE001  (a request this server cannot read)
            stats.error(exc, refused=True)
            reply = [ZEROS]
        sock.send_multipart(reply)  # every request gets exactly one reply: never leave the REQ side hanging
        if failed_in_a_row >= MAX_FAILED_IN_A_ROW:
            log.critical("%d inferences in a row failed (NPU power: %s); ending so that Docker starts "
                         "a fresh container", failed_in_a_row, npu_power())
            record_fault()
            return EXIT_NPU
        stats.log_if_due()
    return 0


def run():
    faulthandler.enable()  # a crash inside the NPU runtime prints where Python was
    catch_signals()
    sock = zmq.Context().socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.RCVTIMEO, 500)
    sock.bind(BIND)
    stats = Stats()
    loaded = threading.Event()
    answering = threading.Thread(target=standby, args=(sock, stats, loaded), daemon=True, name="standby")
    answering.start()
    log.info("answering on %s; loading the model", BIND)
    watchdog = Watchdog()
    watchdog.start()
    sess = None
    try:
        wait_after_faults()
        if not _stop:
            watchdog.arm(LOAD_TIMEOUT, "loading the model")
            try:
                sess = npu_session()
                sess.run(None, {"images": np.zeros((1, 3, SIZE, SIZE), np.float32)})  # warm-up
            except BaseException:
                record_fault()
                raise
            watchdog.disarm()
            catch_signals()  # again, in case the NPU runtime installed handlers of its own
    finally:
        loaded.set()
        answering.join()  # from here on only this thread uses the socket
    code = 0
    if sess is not None and not _stop:
        stats.ready = True
        log.info("serving Frigate zmq detector requests on %s (input conversion %s, inference timeout %g s)",
                 BIND, "here" if OFFLOAD else "in Frigate", INFER_TIMEOUT)
        code = serve(sess, sock, stats, watchdog)
    sock.close(0)
    if code == 0:
        log.info("stopping on a signal after %d detections, %d failed", stats.total, stats.errors)
    return code


def main():
    code = 1
    try:
        code = run()
    except SystemExit as exc:
        if isinstance(exc.code, int):
            code = exc.code
        elif exc.code:
            log.critical("%s", exc.code)
    except BaseException:  # noqa: BLE001
        log.critical("the server ended on an error", exc_info=True)
    finally:
        logging.shutdown()
        # Leave without unloading the NPU runtime: that can hang, and the kernel
        # frees the NPU context when the process is gone.
        os._exit(code)


if __name__ == "__main__":
    main()
