"""EYE Vision Studio - vision engine.

100% offline computer vision. No language model, no model file, no network call, no cloud.
Only plain OpenCV + NumPy math (and, if the user drops them in models/, local ONNX vision models).

Pipeline
    camera thread  ->  motion gate (cheap)  ->  detector (YOLOv5 / v8 / v11 / v10 / seg / pose)
                   ->  Kalman + Hungarian tracker (2-stage, ByteTrack style)
                   ->  identity (faces)  ->  zones / line counting / events  ->  scene facts

Speed work in this file
    * one letterbox + one blob per frame, buffers reused (no per-frame allocation);
    * vectorised NMS and vectorised IoU matrix in NumPy (no Python loops over candidates);
    * optional ONNX Runtime backend (graph-optimised, threads pinned) with cv2.dnn fallback;
    * YOLOv10/v11 end-to-end exports (already NMS-ed) skip NMS completely;
    * adaptive frame skipping that keeps detection FPS inside a target band instead of a fixed number;
    * one Kalman update per track (constant velocity), so boxes are stable without extra smoothing passes;
    * motion gate: when nothing moves and nothing is tracked, detection runs at a lower rate;
    * face recognition is amortised: each face is embedded once per N frames and matched with one matrix
      multiply against the whole gallery.

Accuracy work
    * class-aware greedy matching with motion prediction (no detector-order swapping of IDs);
    * 2-stage association (high-score, then low-score) so a person who is briefly covered keeps one ID;
    * appearance re-identification for lost tracks (colour histogram + geometry gate);
    * letterbox-aware coordinate mapping, clipped boxes, degenerate boxes dropped before NMS;
    * face margins: the best match must beat the second best person, and blurry/small faces are not named;
    * identity voting over the last frames, so one bad frame cannot rename a person.
"""
import os, time, math, threading, collections, colorsys, logging
import cv2
import numpy as np

log = logging.getLogger("eye")

# ----------------------------------------------------------------- constants
COCO = ("person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,"
        "parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,"
        "tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,"
        "tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,"
        "hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,"
        "cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush")
AR = ("شخص,دراجة,سيارة,موتوسيكل,طائرة,أتوبيس,قطار,شاحنة,قارب,إشارة مرور,صنبور حريق,علامة قف,عداد انتظار,مقعد,"
      "طائر,قطة,كلب,حصان,خروف,بقرة,فيل,دب,حمار وحشي,زرافة,شنطة ظهر,شمسية,شنطة يد,كرافتة,شنطة سفر,فريسبي,زلاجات,"
      "لوح تزلج ثلج,كرة,طائرة ورقية,مضرب بيسبول,قفاز بيسبول,سكيت,لوح ركمجة,مضرب تنس,زجاجة,كأس,كوب,شوكة,سكينة,"
      "معلقة,طبق عميق,موزة,تفاحة,ساندويتش,برتقالة,بروكلي,جزرة,هوت دوج,بيتزا,دونات,تورتة,كرسي,كنبة,نبتة,سرير,"
      "ترابيزة طعام,حمام,تلفزيون,لابتوب,ماوس,ريموت,كيبورد,موبايل,ميكروويف,فرن,محمصة,حوض,ثلاجة,كتاب,ساعة,مزهرية,"
      "مقص,دبدوب,مجفف شعر,فرشاة أسنان")
EN_NAMES = COCO.split(",")
AR_MAP = dict(zip(EN_NAMES, AR.split(",")))
AR2EN = {v: k for k, v in AR_MAP.items()}
KP_EN = ["nose", "left eye", "right eye", "left ear", "right ear", "left shoulder", "right shoulder", "left elbow",
         "right elbow", "left wrist", "right wrist", "left hip", "right hip", "left knee", "right knee",
         "left ankle", "right ankle"]
KP_AR = ["الأنف", "العين اليسرى", "العين اليمنى", "الأذن اليسرى", "الأذن اليمنى", "الكتف اليسرى", "الكتف اليمنى",
         "الكوع الأيسر", "الكوع الأيمن", "المعصم الأيسر", "المعصم الأيمن", "الورك الأيسر", "الورك الأيمن",
         "الركبة اليسرى", "الركبة اليمنى", "الكاحل الأيسر", "الكاحل الأيمن"]
SKEL = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
        (0, 1), (0, 2), (1, 3), (2, 4)]
PALETTES = ("normal", "infrared", "uv", "thermal", "night")
MODES = ("all", "people", "objects", "motion", "faces", "heat", "game")
REID_SECONDS = 3.0
LOST_SECONDS = 1.2
KP_THR = .35

try:
    cv2.setUseOptimized(True)
except Exception:
    pass

# ------------------------------------------------------------------ helpers
def apply_cpu_budget(threads):
    """Limits OpenCV's thread pool so the camera engine and the UI do not fight over 2-core machines.
    0 keeps OpenCV's default. Returns the number of threads OpenCV now uses."""
    try:
        if int(threads) > 0:
            cv2.setNumThreads(int(threads))
        return cv2.getNumThreads()
    except Exception:
        return 0


def color_for(label):
    h = (sum(map(ord, str(label))) * 47 % 360) / 360
    r, g, b = colorsys.hsv_to_rgb(h, .72, 1)
    return "#%02x%02x%02x" % (int(r * 255), int(g * 255), int(b * 255))


def hex2bgr(h):
    return tuple(int(h[i:i + 2], 16) for i in (5, 3, 1))


def beep(freq=880, ms=80):
    if os.name != "nt":
        return
    def _b():
        try:
            import winsound
            winsound.Beep(freq, ms)
        except Exception:
            pass
    threading.Thread(target=_b, daemon=True).start()


def iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx)); iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / float(aw * ah + bw * bh - inter + 1e-9)


def iou_matrix(a, b):
    """Vectorised IoU for two [x, y, w, h] box lists. Returns an (N, M) float32 array."""
    a = np.asarray(a, np.float32).reshape(-1, 4); b = np.asarray(b, np.float32).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    ax1, ay1 = a[:, 0:1], a[:, 1:2]
    ax2, ay2 = ax1 + np.maximum(a[:, 2:3], 0), ay1 + np.maximum(a[:, 3:4], 0)
    bx1, by1 = b[:, 0][None], b[:, 1][None]
    bx2, by2 = bx1 + np.maximum(b[:, 2][None], 0), by1 + np.maximum(b[:, 3][None], 0)
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    inter = iw * ih
    area_a = np.maximum(a[:, 2:3], 0) * np.maximum(a[:, 3:4], 0)
    area_b = np.maximum(b[:, 2][None], 0) * np.maximum(b[:, 3][None], 0)
    return (inter / (area_a + area_b - inter + 1e-9)).astype(np.float32)


def centers(boxes):
    b = np.asarray(boxes, np.float32).reshape(-1, 4)
    return np.stack([b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)


def _letterbox(frame, s, canvas=None):
    """Resize with the aspect ratio kept, centred on a grey canvas. Returns (image, ratio, pad_x, pad_y)."""
    h, w = frame.shape[:2]
    r = min(s / w, s / h)
    nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
    px, py = (s - nw) // 2, (s - nh) // 2
    if r == 1.0 and nw == s and nh == s:
        return frame, r, 0, 0
    img = canvas if canvas is not None and canvas.shape[:2] == (s, s) else np.full((s, s, 3), 114, np.uint8)
    img[:] = 114
    img[py:py + nh, px:px + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else frame
    return img, r, px, py


def pose_hints(kps, thr=KP_THR):
    """Plain-language body hints from the 17 COCO joints (kps = [(x, y, conf), ...])."""
    if not kps or len(kps) < 17:
        return []
    def p(i):
        return kps[i] if kps[i][2] >= thr else None
    out = []
    ls, rs, lw, rw = p(5), p(6), p(9), p(10)
    lh = lw is not None and ls is not None and lw[1] < ls[1]
    rh = rw is not None and rs is not None and rw[1] < rs[1]
    if lh and rh:
        out.append("both hands raised")
    elif lh:
        out.append("left hand raised")
    elif rh:
        out.append("right hand raised")
    return out


def _accelerate(net):
    """CUDA / OpenCL when this OpenCV build has them. Returns the backend name."""
    try:
        if cv2.cuda.getCudaEnabledDeviceCount() > 0:
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA); net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
            return "CUDA"
    except Exception:
        pass
    try:
        if cv2.ocl.haveOpenCL():
            cv2.ocl.setUseOpenCL(True); net.setPreferableTarget(cv2.dnn.DNN_TARGET_OPENCL)
            return "OpenCL"
    except Exception:
        pass
    return "CPU"


# ---------------------------------------------------------------- palettes
_UV = np.zeros((256, 1, 3), np.uint8)
_stops = [(0, (0, 0, 0)), (90, (60, 0, 110)), (170, (170, 40, 255)), (230, (255, 140, 255)), (255, (255, 255, 255))]
for _i in range(256):
    for (_a, _ca), (_b, _cb) in zip(_stops, _stops[1:]):
        if _a <= _i <= _b:
            _t = (_i - _a) / (_b - _a)
            _UV[_i, 0] = [int(_ca[k] + (_cb[k] - _ca[k]) * _t) for k in range(3)]
            break
_CLAHE = cv2.createCLAHE(2.0, (8, 8))


def palette(frame, name):
    """Display filter only. Detection always runs on the real camera image."""
    if not name or name == "normal":
        return frame
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    g = cv2.addWeighted(gray, .5, _CLAHE.apply(gray), .5, 0)   # blend: CLAHE alone washes out flat areas
    if name == "infrared":
        return cv2.applyColorMap(g, cv2.COLORMAP_INFERNO)
    if name == "thermal":
        return cv2.applyColorMap(g, cv2.COLORMAP_JET)
    if name == "uv":
        return cv2.LUT(cv2.merge([g, g, g]), _UV)
    if name == "night":
        return cv2.LUT(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), _NIGHT_LUT)
    return frame


def _night_lut():
    """Green-boosted curve with a lifted toe: one 256-entry table, so the filter costs a single LUT call."""
    lut = np.zeros((256, 1, 3), np.uint8)
    for i in range(256):
        v = min(255, int(i * 1.05 + 8))
        lut[i, 0] = [int(v * .18), v, int(v * .30)]
    return lut


_NIGHT_LUT = _night_lut()


def decide_who(votes, min_votes=3, ratio=.6):
    """Stable identity from recent per-frame votes. Blank/'?' means 'a face, but not recognised'."""
    if len(votes) < min_votes:
        return None
    name, c = collections.Counter(votes).most_common(1)[0]
    return name if name and name != "?" and c >= ratio * len(votes) else None


def draw_cv(f, tracks, now=None, faces=None):
    """Annotated frame for snapshots, recordings and the poster image."""
    now = now or time.time()
    for t in tracks:
        if now - t.seen > .8:
            continue
        x, y, w, h = map(int, t.box)
        c = hex2bgr(color_for(t.label)) if not t.who else (80, 220, 34)
        cv2.rectangle(f, (x, y), (x + w, y + h), c, 2)
        txt = f"{t.who} (ID {t.id})" if t.who else f"{t.label} #{t.id} {int(t.conf * 100)}%"
        cv2.putText(f, txt, (x, max(14, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, .55, c, 2, cv2.LINE_AA)
    for fc in faces or ():
        x, y, w, h = map(int, fc["box"])
        col = (80, 220, 34) if fc.get("name") else (150, 150, 150)
        cv2.rectangle(f, (x, y), (x + w, y + h), col, 1)
        if fc.get("name"):
            cv2.putText(f, fc["name"], (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, .5, col, 1, cv2.LINE_AA)
    return f


# -------------------------------------------------------------- scene facts
def filter_dets(dets, conf, class_conf):
    """Confidence per object type: class_conf overrides the global threshold for that label."""
    return [d for d in dets if d["conf"] >= class_conf.get(d["label"], conf)]


def inside_zone(t, z, fw, fh):
    x0, y0, x1, y1 = z["rect"]
    nx, ny = t.cx / max(fw, 1), t.cy / max(fh, 1)
    return x0 <= nx <= x1 and y0 <= ny <= y1


def format_item(o):
    """One tracked object as exact key=value facts."""
    name = f' "{o["who"]}"' if o.get("who") else ""
    s = (f'#{o["id"]} {o["label"]}{name} zone={o["zone"]} xy={o["cx"]},{o["cy"]} wh={o["w"]}x{o["h"]}px '
         f'({o["pw"]}%x{o["ph"]}% of frame) size={o["size"]} conf={o["conf"]} age={o["age"]:.1f}s dir={o["dir"]}')
    if o.get("pose"):
        s += " pose=" + ", ".join(o["pose"])
    return s


def zone_of(cx, cy, fw, fh):
    """3x3 frame zone name, e.g. 'top-left' or 'center'."""
    v = "top" if cy < fh / 3 else "bottom" if cy > 2 * fh / 3 else "middle"
    h = "left" if cx < fw / 3 else "right" if cx > 2 * fw / 3 else "center"
    return "center" if (v, h) == ("middle", "center") else f"{v}-{h}"


def direction(vx, vy, fw):
    k = fw * .05                       # 5 % of the frame width per second counts as movement
    if abs(vx) < k and abs(vy) < k:
        return "still"
    h = "right" if vx > k else "left" if vx < -k else ""
    v = "down" if vy > k else "up" if vy < -k else ""
    return "moving " + "-".join(x for x in (v, h) if x)


# ---------------------------------------------------------------- detector
class Detector:
    """Objects: YOLO .onnx (80 COCO classes). Body points: YOLO-pose .onnx (file name must contain 'pose').

    Supported export layouts
        YOLOv8 / YOLO11      [1, 84, N]          4 box + 80 class scores
        YOLOv5               [1, 25200, 85]      4 box + objectness + 80 classes
        segmentation         [1, 116, N]         mask coefficients are ignored, classes still parsed
        YOLOv10 / v11 end2end[1, N, 6]           x1 y1 x2 y2 score class  (NMS already applied)
        YOLO-pose            [1, 56, N]          4 box + score + 17 * (x, y, conf)

    Backend: ONNX Runtime when installed (faster, graph-optimised), else cv2.dnn (CUDA/OpenCL aware).
    With no model at all the engine still works: HOG people detector + Haar faces (both built into OpenCV).
    """

    # class-level defaults: keeps the object usable when it is built by hand (tests, tools)
    net = None; session = None; pose = None; pose_session = None
    size = 640; pose_size = 640
    model_name = None; pose_name = None
    conf = .25; accel = "CPU"; backend = "built-in"; hog = None

    def __init__(self, model_dir):
        self.net = self.pose = None
        self.session = self.pose_session = None       # ONNX Runtime sessions
        self.size = self.pose_size = 640
        self.model_name = self.pose_name = None
        self.conf = .25
        self.accel = "CPU"
        self.backend = "built-in"
        self._canvas = {}
        os.makedirs(model_dir, exist_ok=True)
        files = sorted(f for f in os.listdir(model_dir) if f.lower().endswith(".onnx"))
        for f in files:
            low = f.lower()
            if "yunet" in low or "sface" in low:
                continue                                  # face models belong to identity.py
            is_pose = "pose" in low
            if (is_pose and self.pose is not None) or (not is_pose and self.net is not None):
                continue
            path = os.path.join(model_dir, f)
            loaded = self._load(path)
            if not loaded:
                continue
            if is_pose:
                self.pose, self.pose_session, self.pose_size, self.pose_name = loaded[0], loaded[1], loaded[2], f
            else:
                self.net, self.session, self.size, self.model_name = loaded[0], loaded[1], loaded[2], f
        try:
            self.hog = cv2.HOGDescriptor()
            self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        except Exception:
            self.hog = None

    # ------------------------------------------------------------ loading
    def _load(self, path):
        """Loads one model with ONNX Runtime if available, else cv2.dnn. Returns (net, session, size) or None."""
        session = None
        try:
            import onnxruntime as ort                            # optional: pip install onnxruntime
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            cpu = os.cpu_count() or 2
            opts.intra_op_num_threads = max(1, min(cpu, 4))
            opts.inter_op_num_threads = 1
            opts.enable_mem_pattern = True
            avail = ort.get_available_providers()
            providers = [p for p in ("CUDAExecutionProvider", "OpenVINOExecutionProvider", "CPUExecutionProvider")
                         if p in avail]
            session = ort.InferenceSession(path, sess_options=opts, providers=providers)
            inp = session.get_inputs()[0]
            shape = inp.shape
            size = None
            if isinstance(shape, (list, tuple)) and len(shape) == 4 and isinstance(shape[2], int):
                size = int(shape[2])
            if size is None:
                size = self._probe_ort(session)
            if size:
                self.backend = "onnxruntime"
                self.accel = (session.get_providers()[0].replace("ExecutionProvider", "")) or "CPU"
                return (None, session, size)
            session = None
        except Exception as exc:
            log.debug("onnxruntime path not used for %s: %s", os.path.basename(path), exc)
        try:
            net = cv2.dnn.readNetFromONNX(path)
        except Exception as exc:
            log.warning("could not load ONNX model %s: %s", os.path.basename(path), exc)
            return None
        accel = _accelerate(net)
        size = self._probe(net)
        if not size and accel != "CPU":
            try:
                net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            except Exception:
                pass
            accel = "CPU"; size = self._probe(net)
        if not size:
            log.warning("unsupported or incompatible ONNX model: %s", os.path.basename(path))
            return None
        self.backend = "opencv-dnn"
        self.accel = accel
        return (net, None, size)

    @staticmethod
    def _probe(net):
        for s in (640, 512, 416, 320, 256):
            try:
                net.setInput(np.zeros((1, 3, s, s), np.float32))
                net.forward()
                return s
            except Exception:
                continue
        return 0

    @staticmethod
    def _probe_ort(session):
        for s in (640, 512, 416, 320, 256):
            try:
                name = session.get_inputs()[0].name
                session.run(None, {name: np.zeros((1, 3, s, s), np.float32)})
                return s
            except Exception:
                continue
        return 0

    def warmup(self):
        """One dummy pass per network, so the first real frame is not the slowest. Safe in a background thread."""
        dummy = np.zeros((480, 640, 3), np.uint8)
        for net, sess, size in ((self.net, self.session, self.size), (self.pose, self.pose_session, self.pose_size)):
            if net is None and sess is None:
                continue
            try:
                img, r, px, py = _letterbox(dummy, size)
                blob = self._blob(img, size)
                self._forward(net, sess, blob)
            except Exception as exc:
                log.debug("warm-up skipped: %s", exc)

    # ---------------------------------------------------------- inference
    @staticmethod
    def _blob(img, size):
        """NCHW, RGB, 0..1 float32 - the layout both cv2.dnn and ONNX Runtime expect for YOLO."""
        if img.shape[:2] != (size, size):
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
        blob = cv2.dnn.blobFromImage(img, 1 / 255., (size, size), swapRB=True, crop=False)
        return blob

    def _forward(self, net, sess, blob):
        if sess is not None:
            return sess.run(None, {sess.get_inputs()[0].name: blob})[0]
        net.setInput(blob)
        try:
            return net.forward()
        except Exception:
            try:
                net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            except Exception:
                pass
            self.accel = "CPU"
            net.setInput(blob)
            return net.forward()

    @staticmethod
    def _rows(raw, min_features=5):
        """Normalises common ONNX output layouts to [detections, features]."""
        out = np.asarray(raw)
        if out.ndim == 3:
            if out.shape[0] != 1:
                return np.empty((0, 0), np.float32)
            out = out[0]
        elif out.ndim == 4 and out.shape[0] == 1 and out.shape[1] == 1:
            out = out[0, 0]
        if out.ndim != 2 or min(out.shape) < min_features:
            return np.empty((0, 0), np.float32)
        if out.shape[0] <= 256 and out.shape[1] > 256:      # [features, candidates]
            out = out.T
        elif out.shape[1] <= 256 and out.shape[0] > 256 and out.shape[1] >= min_features:
            pass                                            # already [candidates, features]
        elif out.shape[0] in (56, 84, 85) and out.shape[1] > out.shape[0]:
            out = out.T
        return np.asarray(out, np.float32)

    @staticmethod
    def _boxes(out, r, px, py, w, h, xyxy=False):
        """Letterboxed boxes -> clipped, positive frame rectangles (vectorised)."""
        if len(out) == 0:
            return np.zeros((0, 4), np.float32)
        if xyxy:
            x1, y1, x2, y2 = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
        else:
            cx, cy, bw, bh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
            x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
        x1 = np.floor((x1 - px) / r); y1 = np.floor((y1 - py) / r)
        x2 = np.ceil((x2 - px) / r); y2 = np.ceil((y2 - py) / r)
        x1 = np.clip(np.nan_to_num(x1), 0, w); x2 = np.clip(np.nan_to_num(x2), 0, w)
        y1 = np.clip(np.nan_to_num(y1), 0, h); y2 = np.clip(np.nan_to_num(y2), 0, h)
        bw = np.maximum(0, x2 - x1); bh = np.maximum(0, y2 - y1)
        out = np.stack([x1, y1, bw, bh], 1).astype(np.float32)
        return [[float(v) for v in row] for row in out]

    @staticmethod
    def _nms(boxes, scores, class_ids=None, threshold=.45):
        """Class-aware NMS, vectorised: one sort, one IoU matrix, no per-box Python loop over candidates."""
        boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        scores = np.asarray(scores, np.float32).reshape(-1)
        if len(boxes) == 0:
            return []
        cls = np.zeros(len(boxes), np.int32) if class_ids is None else np.asarray(class_ids, np.int32).reshape(-1)
        keep = []
        for c in np.unique(cls):
            idx = np.nonzero(cls == c)[0]
            if len(idx) == 1:
                keep.append(int(idx[0])); continue
            order = idx[np.argsort(-scores[idx], kind="stable")]
            b = boxes[order]
            x1, y1 = b[:, 0], b[:, 1]
            x2, y2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
            areas = np.maximum(b[:, 2], 0) * np.maximum(b[:, 3], 0)
            alive = np.ones(len(order), bool)
            for i in range(len(order)):
                if not alive[i]:
                    continue
                keep.append(int(order[i]))
                rest = np.nonzero(alive[i + 1:])[0] + i + 1
                if rest.size == 0:
                    alive[i] = False
                    continue
                xx1 = np.maximum(x1[i], x1[rest]); yy1 = np.maximum(y1[i], y1[rest])
                xx2 = np.minimum(x2[i], x2[rest]); yy2 = np.minimum(y2[i], y2[rest])
                inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
                ov = inter / (areas[i] + areas[rest] - inter + 1e-9)
                alive[rest[ov > threshold]] = False
                alive[i] = False
        return sorted(keep, key=lambda i: float(scores[i]), reverse=True)

    def _yolo(self, frame):
        h, w = frame.shape[:2]
        s = self.size
        key = (s, frame.shape[0], frame.shape[1])
        cache = getattr(self, "_canvas", None)
        if cache is None:
            cache = self._canvas = {}
        canvas = cache.get(key)
        if canvas is None:
            canvas = np.full((s, s, 3), 114, np.uint8)
            if len(cache) > 6:
                cache.clear()
            cache[key] = canvas
        img, r, px, py = _letterbox(frame, s, canvas)
        blob = self._blob(img, s)
        raw = self._forward(self.net, self.session, blob)
        out = self._rows(raw, 5)
        if out.size == 0:
            return []

        # --- YOLOv10 / v11 end-to-end: [N, 6] x1 y1 x2 y2 score class, NMS already inside the model
        finite_scores = out[:, 4][np.isfinite(out[:, 4])] if out.shape[1] == 6 else np.empty(0)
        if out.shape[1] == 6 and finite_scores.size and float(finite_scores.max()) <= 1.5:
            sc, class_values = out[:, 4], out[:, 5]
            # Treat model output as untrusted numeric input: NaN/Inf scores and invalid
            # class IDs must not escape as exceptions or silently map to another class.
            class_ids = np.rint(np.nan_to_num(class_values, nan=-1.0, posinf=-1.0, neginf=-1.0)).astype(np.int64)
            valid = (np.isfinite(out[:, :4]).all(1) & np.isfinite(sc) & np.isfinite(class_values)
                     & (sc >= self.conf) & (class_ids >= 0) & (class_ids < len(EN_NAMES))
                     & np.isclose(class_values, class_ids))
            if not np.any(valid):
                return []
            o, class_ids = out[valid], class_ids[valid]
            boxes = np.asarray(self._boxes(o, r, px, py, w, h, xyxy=True), np.float32)
            good = (boxes[:, 2] > 1) & (boxes[:, 3] > 1)
            return [{"label": EN_NAMES[int(c)], "conf": float(min(1., p)),
                     "box": tuple(int(v) for v in b)}
                    for b, c, p in zip(boxes[good], class_ids[good], o[good, 4])]

        # --- classic layouts
        if out.shape[1] == 85:                       # YOLOv5: objectness * class score
            scores = out[:, 5:85] * out[:, 4:5]
        elif out.shape[1] >= 84:                     # v8 / v11 / segmentation (mask channels ignored)
            scores = out[:, 4:84]
        else:
            log.warning("unsupported YOLO output shape: %s", tuple(out.shape))
            return []
        if scores.shape[1] != 80:
            return []
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        cid = scores.argmax(1); cf = scores.max(1)
        valid = np.isfinite(out[:, :4]).all(1) & (out[:, 2] > 0) & (out[:, 3] > 0) & (cf >= self.conf)
        if not np.any(valid):
            return []
        o, cid, cf = out[valid], cid[valid], cf[valid]
        boxes = np.asarray(self._boxes(o, r, px, py, w, h), np.float32)
        good = (boxes[:, 2] > 1) & (boxes[:, 3] > 1)
        if not np.any(good):
            return []
        boxes, cid, cf = boxes[good], cid[good], cf[good]
        keep = self._nms(boxes, cf, cid, .45)
        return [{"label": EN_NAMES[int(cid[i])], "conf": float(cf[i]),
                 "box": tuple(int(v) for v in boxes[i])} for i in keep]

    def _pose(self, frame):
        h, w = frame.shape[:2]; s = self.pose_size
        img, r, px, py = _letterbox(frame, s)
        raw = self._forward(self.pose, self.pose_session, self._blob(img, s))
        out = self._rows(raw, 56)
        if out.size == 0 or out.shape[1] < 56:
            return []
        finite = np.isfinite(out[:, :56]).all(1)
        valid = finite & (out[:, 4] >= self.conf) & (out[:, 2] > 0) & (out[:, 3] > 0)
        out = out[valid]
        if not len(out):
            return []
        boxes = np.asarray(self._boxes(out, r, px, py, w, h), np.float32)
        good = (boxes[:, 2] > 1) & (boxes[:, 3] > 1)
        out, boxes = out[good], boxes[good]
        if not len(out):
            return []
        confs = np.clip(out[:, 4], 0, 1)
        keep = self._nms(boxes, confs, None, .45)
        res = []
        for i in keep:
            row = out[i]
            kps = []
            for j in range(17):
                x = (float(row[5 + 3 * j]) - px) / r
                y = (float(row[6 + 3 * j]) - py) / r
                c = float(np.clip(row[7 + 3 * j], 0, 1))
                kps.append((max(0.0, min(float(w), x)), max(0.0, min(float(h), y)), c))
            res.append({"label": "person", "conf": float(confs[i]),
                        "box": tuple(int(v) for v in boxes[i]), "kps": kps})
        return res

    def _hog(self, frame):
        if self.hog is None:
            return []
        h, w = frame.shape[:2]; k = 480 / w
        small = cv2.resize(frame, (480, int(h * k)))
        rects, ws = self.hog.detectMultiScale(small, winStride=(8, 8), padding=(8, 8), scale=1.05)
        out = []
        for (x, y, bw, bh), q in zip(rects, np.array(ws).flatten() if len(ws) else []):
            if q > .4:
                out.append({"label": "person", "conf": min(.99, float(q) / 2 + .35),
                            "box": (int(x / k), int(y / k), int(bw / k), int(bh / k))})
        return out

    def run(self, frame, want_pose=None):
        if self.net is None and self.session is None and self.pose_session is None and self.pose is None:
            return self._hog(frame)
        dets = self._yolo(frame) if (self.net is not None or self.session is not None) else []
        has_pose = self.pose is not None or self.pose_session is not None
        run_pose = has_pose and (want_pose is None or want_pose)
        # body points cost a full network pass: only when a person is actually in view
        if run_pose and (self.net is None and self.session is None or any(d["label"] == "person" for d in dets)):
            ps = self._pose(frame)
            if self.net is None and self.session is None:
                dets = ps
            else:
                if ps:
                    pm = iou_matrix([d["box"] for d in dets if d["label"] == "person"], [p["box"] for p in ps])
                    persons = [d for d in dets if d["label"] == "person"]
                    for i, d in enumerate(persons):
                        if pm.shape[1] and pm[i].max() > .4:
                            d["kps"] = ps[int(pm[i].argmax())]["kps"]
        return dets


# ----------------------------------------------------------------- tracker
def _hungarian(cost):
    """Minimum-cost assignment (short Jonker-Volgenant). Returns [(row, col), ...] for finite costs."""
    cost = np.asarray(cost, np.float64)
    if cost.size == 0:
        return []
    n, m = cost.shape
    flipped = n > m
    if flipped:
        cost = cost.T
        n, m = m, n
    INF = 1e12
    u = np.zeros(n + 1); v = np.zeros(m + 1)
    p = np.zeros(m + 1, np.int32); way = np.zeros(m + 1, np.int32)
    for i in range(1, n + 1):
        p[0] = i; j0 = 0
        minv = np.full(m + 1, INF); used = np.zeros(m + 1, bool)
        while True:
            used[j0] = True
            i0 = p[j0]; delta = INF; j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur; way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]; j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta; v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]; p[j0] = p[j1]; j0 = j1
    pairs = []
    for j in range(1, m + 1):
        if p[j]:
            r, c = p[j] - 1, j - 1
            if cost[r, c] < INF / 2:
                pairs.append((c, r) if flipped else (r, c))
    return pairs


class Track:
    """One tracked object.

    Position is reported from the measurement itself (no filtering lag, so boxes stay accurate and the
    counting line is exact). Velocity is a smoothed alpha-beta estimate and is used only for
    * prediction before association (so IDs survive crossings and detector order changes) and for direction.
    """
    __slots__ = ("id", "label", "conf", "box", "kps", "who", "votes", "in_zones", "cx", "cy", "trail", "seen",
                 "born", "speed", "vx", "vy", "hits", "announced", "lost", "hist", "raw_cx", "raw_cy")

    def __init__(s, tid, d, now):
        s.id = tid; s.label = d["label"]; s.conf = d["conf"]; s.box = tuple(float(v) for v in d["box"])
        s.kps = d.get("kps"); s.who = None
        s.votes = collections.deque(maxlen=12); s.in_zones = set()
        x, y, w, h = s.box
        s.cx, s.cy = x + w / 2, y + h / 2
        s.raw_cx, s.raw_cy = s.cx, s.cy
        s.trail = collections.deque([(s.cx, s.cy)], maxlen=45)
        s.seen = s.born = now
        s.speed = 0.; s.vx = s.vy = 0.; s.hits = 1; s.announced = False
        s.hist = d.get("hist")

    def predict(s, dt=1.0):
        """Motion-predicted box: where the object should be after dt seconds. Used for association only."""
        dt = max(0.0, min(float(dt), .75))
        x, y, w, h = s.box
        s.box = (x + s.vx * dt, y + s.vy * dt, w, h)
        s.cx, s.cy = s.box[0] + w / 2, s.box[1] + h / 2
        return s.box

    def correct(s, box, keep_box=False):
        """Takes the new box. keep_box=True keeps the prediction (used for weak, noisy detections)."""
        if not keep_box:
            s.box = tuple(float(v) for v in box)
            s.cx, s.cy = s.box[0] + s.box[2] / 2, s.box[1] + s.box[3] / 2


def smooth_box(old, new):
    """Kept for compatibility: the Kalman filter already smooths, so a light blend is enough here."""
    if iou(old, new) < .3:
        return tuple(int(v) for v in new)
    return tuple(int(round(o + .5 * (n - o))) for o, n in zip(old, new))


def _hist(frame, box, bins=8):
    """Small HSV colour histogram: cheap appearance signature used for re-identification."""
    if frame is None:
        return None
    H, W = frame.shape[:2]
    x, y, w, h = [int(v) for v in box]
    x0, y0 = max(0, x), max(0, y); x1, y1 = min(W, x + max(w, 1)), min(H, y + max(h, 1))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    crop = frame[y0:y1, x0:x1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [bins, bins], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist.flatten().astype(np.float32)


class Tracker:
    """Motion-aware, class-aware tracker.

    Stage 1: high-confidence detections vs live tracks (Kalman prediction + IoU + distance + scale + colour)
    Stage 2: remaining tracks vs low-confidence detections (ByteTrack idea: weak boxes keep a covered object alive)
    Stage 3: leftover detections try the re-identification pool (3 s), then become new tracks
    Assignment is global (Hungarian), so detector ordering never swaps IDs.
    """

    TRACK_THR = .45          # a detection above this can update any track (stage 1)
    NEW_TRACK_THR = .30      # below this a detection may only *keep* a track alive, never start one
    REID_THR = .85           # colour-similarity needed to re-attach a lost track

    def __init__(s):
        s.tracks = {}; s.nid = 1; s.events = []; s.hist = collections.deque(maxlen=300)
        s.cin = s.cout = 0; s.line = .55
        s.reid = {}                          # tid -> (track, time lost)
        s.frame = None

    # ------------------------------------------------------------- helpers
    def _emit(s, now, kind, label, tid):
        s.events.append((kind, label, tid)); s.hist.append((now, kind, label, tid))

    def drain(s):
        ev, s.events = s.events, []
        return ev

    @staticmethod
    def _cost(dets, tracks, fw, fh, dt_list):
        """Cost matrix between detections and predicted track boxes."""
        if not dets or not tracks:
            return None, None
        db = np.array([d["box"] for d in dets], np.float32)
        tb = np.array([t[0] for t in tracks], np.float32)
        ious = iou_matrix(db, tb)
        dc = centers(db); tc = centers(tb)
        dist = np.linalg.norm(dc[:, None, :] - tc[None, :, :], axis=2)
        scale = np.maximum(np.maximum(db[:, 2:3], db[:, 3:4]),
                           np.maximum(tb[:, 2][None], tb[:, 3][None])) + 1.0
        nd = dist / scale
        area_a = np.maximum(db[:, 2:3] * db[:, 3:4], 1.0)
        area_b = np.maximum(tb[:, 2][None] * tb[:, 3][None], 1.0)
        size_pen = np.minimum(1.0, np.abs(np.log(area_a / area_b)))
        cost = .55 * (1.0 - ious) + .30 * np.minimum(1.0, nd) + .10 * size_pen
        # appearance term (only where both sides have a histogram)
        for i, d in enumerate(dets):
            hd = d.get("hist")
            if hd is None:
                continue
            for j, t in enumerate(tracks):
                ht = t[1]
                if ht is not None and ht.shape == hd.shape:
                    cost[i, j] += .05 * (1.0 - float(np.dot(hd, ht) / (np.linalg.norm(hd) * np.linalg.norm(ht) + 1e-9)))
        # gate: far away and no overlap -> not the same object
        gate = (nd > 1.6) & (ious < .02)
        cost[gate] = 1e6
        return cost, ious

    def _match(s, dets, tracks, fw, fh, thr=1e5):
        """Returns (pairs, unmatched_dets, unmatched_tracks) using Hungarian assignment."""
        if not dets or not tracks:
            return [], list(range(len(dets))), list(range(len(tracks)))
        cost, _ = s._cost(dets, tracks, fw, fh, None)
        pairs = [(i, j) for i, j in _hungarian(cost) if cost[i, j] < thr]
        ud = [i for i in range(len(dets)) if i not in {p[0] for p in pairs}]
        ut = [j for j in range(len(tracks)) if j not in {p[1] for p in pairs}]
        return pairs, ud, ut

    # ------------------------------------------------------------- update
    def update(self, dets, now, fh, frame=None, fw=None):
        """dets: [{'label', 'conf', 'box', 'kps'(optional)}]. fh/fw in pixels of the full frame."""
        if frame is not None:
            self.frame = frame
            fw = fw or frame.shape[1]
        if fw is None:
            fw = max([d["box"][0] + d["box"][2] for d in dets], default=640) or 640
        # appearance signature for people (cheap, only when a frame is available)
        if self.frame is not None:
            for d in dets:
                if "hist" not in d and d["label"] == "person":
                    d["hist"] = _hist(self.frame, d["box"])
        # ---- predict every live track with its constant-velocity Kalman filter
        for t in self.tracks.values():
            t.box = t.predict(max(0.0, now - t.seen))
        live = list(self.tracks.values())
        # ---- stage 1: strong detections vs all live tracks
        high = [d for d in dets if d["conf"] >= self.TRACK_THR]
        low = [d for d in dets if d["conf"] < self.TRACK_THR]
        pairs, ud, ut = self._match(high, [(t.box, t.hist) for t in live], fw, fh)
        matched = set()
        for i, j in pairs:
            if high[i]["label"] != live[j].label:
                continue
            self._apply(live[j], high[i], now, fh, fw)
            matched.add(id(high[i]))
        # ---- stage 2: leftover tracks vs weak detections (keeps a briefly covered object alive)
        rest_tracks = [live[j] for j in ut]
        rest_dets = [d for d in high if id(d) not in matched] + low
        if rest_tracks and rest_dets:
            p2, _, _ = self._match(rest_dets, [(t.box, t.hist) for t in rest_tracks], fw, fh, thr=.62)
            for i, j in p2:
                t = rest_tracks[j]
                if rest_dets[i]["label"] != t.label or now - t.seen > .35:
                    continue
                self._apply(t, rest_dets[i], now, fh, fw, weak=True)
                matched.add(id(rest_dets[i]))
        # ---- stage 3: new tracks, or a returning object that keeps its old ID
        for d in dets:
            if id(d) in matched or d["box"][2] <= 1 or d["box"][3] <= 1:
                continue
            if d["conf"] < self.NEW_TRACK_THR:            # noise, not a new object
                continue
            back = self._reidentify(d, now)
            if back is not None:
                self.tracks[back.id] = back
            else:
                self.tracks[self.nid] = Track(self.nid, d, now)
                self.nid += 1
        # ---- retire tracks that have not been seen for a while (they stay in the re-ID pool)
        for tid in [k for k, t in self.tracks.items() if now - t.seen > LOST_SECONDS]:
            t = self.tracks.pop(tid)
            self.reid[tid] = (t, now)
            if t.announced:
                self._emit(now, "lost", t.label, t.id)
        for tid, (t, gone) in list(self.reid.items()):
            if now - gone > REID_SECONDS * 2:
                del self.reid[tid]

    def _apply(s, t, d, now, fh, fw, weak=False):
        """Folds one detection into one track: velocity, box, events, counting line."""
        dt = max(now - t.seen, 1e-3)
        x, y, w, h = d["box"]
        mcx, mcy = x + w / 2, y + h / 2
        prev_raw_cy = t.raw_cy
        t.correct(d["box"], keep_box=weak)
        t.conf = float(d["conf"])
        if d.get("kps"):
            t.kps = d["kps"]
        if d.get("hist") is not None:
            t.hist = d["hist"]
        if not weak:
            raw_vx = (mcx - t.raw_cx) / dt
            raw_vy = (mcy - t.raw_cy) / dt
            t.vx = .62 * t.vx + .38 * raw_vx
            t.vy = .62 * t.vy + .38 * raw_vy
            t.speed = .65 * t.speed + .35 * math.hypot(raw_vx, raw_vy) / max(t.box[3], 1)
            t.raw_cx, t.raw_cy = mcx, mcy
        t.seen = now; t.hits += 1
        t.trail.append((t.cx, t.cy))
        if t.hits == 3 and not t.announced:
            t.announced = True; s._emit(now, "new", t.label, t.id)
        if t.label == "person" and fh:
            ly = s.line * fh
            if prev_raw_cy < ly <= mcy:                 # exact measurement, so the count is not smeared
                s.cin += 1; s._emit(now, "in", t.label, t.id)
            elif prev_raw_cy >= ly > mcy:
                s.cout += 1; s._emit(now, "out", t.label, t.id)

    def _reidentify(s, d, now):
        """A person or object that vanished for a moment (pillar, bad frame) and came back nearby keeps its ID,
        its identity votes and its trail. Gated by geometry, label and colour similarity."""
        x, y, w, h = d["box"]; cx, cy = x + w / 2, y + h / 2
        best, best_score = None, 0.0
        for tid, (tr, gone) in list(s.reid.items()):
            if now - gone > REID_SECONDS:
                del s.reid[tid]; continue
            if tr.label != d["label"]:
                continue
            ov = iou(d["box"], tr.box)
            dist = math.hypot(cx - tr.cx, cy - tr.cy) / (max(w, h, tr.box[2], tr.box[3]) + 1)
            if not (ov > .2 or dist < .6):
                continue
            sim = 1.0
            hd, ht = d.get("hist"), tr.hist
            if hd is not None and ht is not None and hd.shape == ht.shape:
                sim = float(np.dot(hd, ht) / (np.linalg.norm(hd) * np.linalg.norm(ht) + 1e-9))
                if sim < s.REID_THR and ov < .35:
                    continue                       # looks like a different object
            score = ov + .5 * max(0.0, 1.0 - dist) + .3 * sim
            if score > best_score:
                best, best_score = tr, score
        if best is None:
            return None
        del s.reid[best.id]
        best.correct(d["box"]); best.conf = d["conf"]; best.kps = d.get("kps") or best.kps
        best.seen = now; best.hits += 1
        best.vx = best.vy = 0.0; best.speed = 0.0
        best.raw_cx, best.raw_cy = best.cx, best.cy
        best.trail.append((best.cx, best.cy))
        if d.get("hist") is not None:
            best.hist = d["hist"]
        return best


# ------------------------------------------------------------------ motion
class Motion:
    """Frame-difference motion at 1/4 resolution (cheap), with a decaying heat map for the overlay/PTZ."""

    def __init__(s):
        s.bg = cv2.createBackgroundSubtractorMOG2(history=250, varThreshold=28, detectShadows=False)
        s.heat = None; s.mask = None; s.boxes = []; s.level = 0.
        s.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def update(s, f):
        h, w = f.shape[:2]; sw = 320; sh = max(1, int(sw * h / w))
        sm = cv2.GaussianBlur(cv2.resize(f, (sw, sh), interpolation=cv2.INTER_AREA), (5, 5), 0)
        m = s.bg.apply(sm, learningRate=-1)
        _, m = cv2.threshold(m, 200, 255, cv2.THRESH_BINARY)
        cv2.morphologyEx(m, cv2.MORPH_OPEN, s.kernel, dst=m, iterations=1)
        cv2.dilate(m, s.kernel, dst=m, iterations=3)
        s.level = float(cv2.countNonZero(m)) * 100.0 / (sw * sh)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        k = w / sw
        min_area = sw * sh * .004
        s.boxes = [tuple(int(v * k) for v in cv2.boundingRect(c)) for c in cs if cv2.contourArea(c) > min_area]
        if s.heat is None or s.heat.shape != m.shape:
            s.heat = np.zeros(m.shape, np.float32)
        s.heat *= .992
        s.heat[m > 0] += .02
        np.clip(s.heat, 0, 1, out=s.heat)
        s.mask = m

    def heat_overlay(self, frame, alpha=.6):
        if self.heat is None:
            return frame
        h, w = frame.shape[:2]
        col = cv2.resize(cv2.applyColorMap((self.heat * 255).astype(np.uint8), cv2.COLORMAP_JET),
                         (w, h), interpolation=cv2.INTER_LINEAR)
        a = (cv2.resize(self.heat, (w, h), interpolation=cv2.INTER_LINEAR) * alpha)[..., None]
        return (frame * (1 - a) + col * a).astype(np.uint8)


# -------------------------------------------------------------------- core
class Core:
    """Owns the camera thread and the detection thread, and answers 'what is in the scene?'."""

    # defaults so a Core built by hand (tests, tools, bench) still behaves
    lock = threading.RLock()
    fps = 0.0; dfps = 0.0; det_every = 1; speed = "balanced"
    zones = (); class_conf = {}
    faces = (); fsize = (640, 480)

    TARGET_DET_FPS = {"balanced": 20.0, "fast": 26.0, "accurate": 12.0}

    def __init__(s, base, face_cls=None):
        models = os.path.join(base, "models")
        s.det = Detector(models)
        if face_cls is None:
            from identity import FaceEngine as face_cls
        s.face = face_cls(models, base)
        s.trk = Tracker(); s.mot = Motion()
        # RLock: update_zones() is called while the detection thread already holds the lock,
        # and scene()/state() read the same data from the UI thread. A plain Lock deadlocked here.
        s.lock = threading.RLock(); s.cl = threading.Lock()
        s.frame = None; s.fid = 0; s.cap = None; s.is_file = False
        s.mirror = True; s.paused = False; s.alive = True; s.mode = "all"; s.conf = .45; s.palette = "normal"
        s.dets = []; s.faces = []; s.fsize = (640, 480); s.fps = s.dfps = 0.
        s.rec = None; s.rec_path = None; s.err = ""; s.seen_log = {}
        s.det_every = 1; s._n = 0
        s.speed = "balanced"; s._adapt_t = 0.0; s._adapt_frames = collections.deque(maxlen=45)
        s.ptz = None
        try:
            from ptz import VirtualPTZ
            s.ptz = VirtualPTZ()
        except Exception:
            s.ptz = None
        s.src = None; s.src_kind = None; s.source_status = "offline"
        s.frame_ts = 0.0; s.latency_ms = 0.; s.infer_ms = 0.; s.errors = 0; s._feed_t = 0.
        s.zones = []; s.class_conf = {}
        s.cpu_threads = 0; s.narration = ""
        s.gpu = False
        threading.Thread(target=s.det.warmup, name="EYE-Warmup", daemon=True).start()
        s._cap_thread = threading.Thread(target=s._cap, name="EYE-Capture", daemon=True)
        s._det_thread = threading.Thread(target=s._det, name="EYE-Detection", daemon=True)
        s._cap_thread.start(); s._det_thread.start()

    @property
    def running(s):
        return bool(s.cap is not None) and not s.paused

    # ------------------------------------------------------------- camera
    @staticmethod
    def _make_capture(src, kind):
        if kind == "camera":
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
        elif kind == "stream":
            backends = [cv2.CAP_FFMPEG, cv2.CAP_ANY]
        else:
            backends = [cv2.CAP_ANY]
        seen = set()
        for backend in backends:
            if backend in seen:
                continue
            seen.add(backend)
            try:
                cap = cv2.VideoCapture(src, backend)
                if cap is not None and cap.isOpened():
                    if kind == "camera":
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                        cap.set(cv2.CAP_PROP_FPS, 30)
                        try:
                            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        except Exception:
                            pass
                    elif kind == "stream":
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    return cap
                if cap is not None:
                    cap.release()
            except Exception as exc:
                log.debug("capture backend %s failed: %s", backend, exc)
        return None

    def open(s, src, kind=None):
        """kind: 'camera' (device index), 'file' (video file) or 'stream' (phone / network camera)."""
        kind = kind or ("camera" if isinstance(src, int) else "file")
        cap = s._make_capture(src, kind)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            s.source_status = "offline"
            log.warning("could not open %s source: %s", kind, src)
            return False
        with s.cl:
            s.cap = cap; s.src = src; s.src_kind = kind; s.is_file = kind == "file"
        with s.lock:
            s.mot = Motion(); s.trk.tracks.clear(); s.faces = []; s.frame = None; s.fid = 0; s.dets = []
            if s.ptz is not None:
                s.ptz.reset()
        s.source_status = "live"
        return True

    def close(s, timeout=3.0):
        s.alive = False
        s.stop_rec()
        s.cap = None
        current = threading.current_thread()
        cap_thread = getattr(s, "_cap_thread", None)
        for worker in (cap_thread, getattr(s, "_det_thread", None)):
            if worker is not None and worker is not current and worker.is_alive():
                worker.join(timeout=max(0.0, timeout))
        if s.rec is not None and (cap_thread is None or not cap_thread.is_alive()):
            try:
                s.rec.release()
            except Exception:
                pass
            s.rec = None
        if cap_thread is not None and cap_thread.is_alive():
            log.warning("capture thread is still finishing; its camera handle will be released by its owner")

    def set_ptz(s, enabled):
        if s.ptz is not None:
            s.ptz.enabled = bool(enabled); s.ptz.reset()

    def set_speed(s, name):
        s.speed = name if name in s.TARGET_DET_FPS else "balanced"
        s.det_every = 2 if name == "fast" else 1

    def health(s):
        return {"fps": round(s.fps, 1), "det_fps": round(s.dfps, 1), "latency_ms": s.latency_ms,
                "infer_ms": s.infer_ms, "source": s.source_status, "source_kind": s.src_kind,
                "errors": s.errors, "accel": getattr(s.det, "accel", "CPU"),
                "backend": getattr(s.det, "backend", "built-in"),
                "ptz": (s.ptz.state if (s.ptz is not None and s.ptz.enabled) else "off"),
                "det_every": getattr(s, "det_every", 1), "speed": getattr(s, "speed", "balanced")}

    def get_frame(s):
        with s.lock:
            return None if s.frame is None else s.frame.copy()

    def state(s):
        with s.lock:
            return {"frame": s.frame, "fid": s.fid, "tracks": list(s.trk.tracks.values()),
                    "faces": list(s.faces), "events": s.trk.drain()}

    def start_rec(s, path):
        s.rec_path = path

    def stop_rec(s):
        s.rec_path = None

    # --------------------------------------------------------------- scene
    def update_zones(s, now):
        with s.lock:
            fw, fh = s.fsize
            for t in list(s.trk.tracks.values()):
                if t.label != "person" or now - t.seen > .5:
                    continue
                inside = {z["name"] for z in s.zones if inside_zone(t, z, fw, fh)}
                for name in sorted(inside - t.in_zones):
                    s.trk._emit(now, "zone", name, t.id)
                t.in_zones = inside

    def scene(s):
        """Everything the built-in assistant needs, as numbers. Pure Python, about 0.05 ms on a crowded frame."""
        now = time.time(); fw, fh = s.fsize
        live = [t for t in list(s.trk.tracks.values()) if now - t.seen < 1.]
        live.sort(key=lambda t: (t.label != "person", -(t.box[2] * t.box[3]), t.id))
        objects = []
        for t in live[:12]:
            x, y, w, h = t.box
            ar = w * h / max(1, fw * fh); sz = "big" if ar > .15 else "medium" if ar > .03 else "small"
            objects.append({"id": t.id, "label": t.label, "who": t.who, "zone": zone_of(t.cx, t.cy, fw, fh),
                            "cx": int(t.cx), "cy": int(t.cy), "w": int(w), "h": int(h),
                            "pw": round(100 * w / max(fw, 1)), "ph": round(100 * h / max(fh, 1)), "size": sz,
                            "conf": int(t.conf * 100), "age": round(now - t.born, 1),
                            "dir": direction(t.vx, t.vy, fw).replace(" ", "-") if t.speed > .25 else "still",
                            "pose": pose_hints(t.kps), "moving": t.speed > .25})
        items = [format_item(o) for o in objects]
        rel = []
        for i, a in enumerate(live[:8]):
            for b in live[i + 1:8]:
                dx, dy = b.cx - a.cx, b.cy - a.cy
                if math.hypot(dx, dy) / math.hypot(fw, fh) >= .35:
                    continue
                word = (("left of" if dx > 0 else "right of") if abs(dx) > abs(dy) else ("above" if dy > 0 else "below"))
                near = " and near it" if math.hypot(dx, dy) / math.hypot(fw, fh) < .12 else ""
                rel.append(f"{a.label} #{a.id} is {word} {b.label} #{b.id}{near}")
        recent = []
        for ts, kind, label, tid in list(s.trk.hist)[-40:]:
            if now - ts <= 10:
                if kind == "seen":
                    txt = f"{label} recognised"
                elif kind == "zone":
                    txt = f"person #{tid} entered zone {label}"
                else:
                    txt = f"{label} #{tid} " + {"new": "appeared", "lost": "left", "in": "crossed IN",
                                                 "out": "crossed OUT"}.get(kind, kind)
                recent.append(f"{txt} {now - ts:.0f} s ago")
        mz = None
        m = s.mot.mask
        if m is not None and m.size and m.any():
            ys, xs = np.nonzero(m)
            mz = zone_of(xs.mean() / m.shape[1] * fw, ys.mean() / m.shape[0] * fh, fw, fh)
        zones = [{"name": z["name"], "count": sum(1 for t in live if t.label == "person" and inside_zone(t, z, fw, fh))}
                 for z in s.zones]
        faces = list(s.faces)
        face_list = [{"name": f["name"], "score": f["score"],
                      "zone": zone_of(f["box"][0] + f["box"][2] / 2, f["box"][1] + f["box"][3] / 2, fw, fh)}
                     for f in faces]
        return {"counts": dict(collections.Counter(t.label for t in live)), "items": items, "objects": objects,
                "relations": rel, "zones": zones, "recent": recent, "motion_zone": mz, "face_list": face_list,
                "moving": [f"{t.label} #{t.id}" for t in live if t.speed > .25],
                "motion": round(s.mot.level, 1), "in": s.trk.cin, "out": s.trk.cout, "faces": len(faces),
                "names": sorted({f["name"] for f in faces if f["name"]}),
                "unknown": sum(1 for f in faces if not f["name"]), "frame": [fw, fh],
                "fps": round(s.fps, 1), "det_fps": round(s.dfps, 1)}

    # ------------------------------------------------------------ threads
    def _cap(s):
        """Capture thread: owns the capture object, so opening a new source never races with a read."""
        cap = None; last = time.time(); fails = 0; backoff = 1.0
        while s.alive:
            if s.cap is not cap:
                if cap is not None:
                    cap.release()
                cap = s.cap; fails = 0; last = time.time()
            if cap is None or s.paused:
                time.sleep(.03); continue
            try:
                ok, f = cap.read()
            except Exception as exc:
                log.warning("capture read failed: %s", exc)
                ok, f = False, None
            if not ok or f is None:
                if not s.alive:
                    break
                if s.src_kind == "file":
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0); time.sleep(.03); continue
                fails += 1
                s.source_status = "reconnecting" if s.src_kind in ("stream", "camera") else "lost"
                if s.src_kind in ("stream", "camera") and fails >= 30:
                    log.info("%s stalled, reconnecting in %.0f s", s.src_kind, backoff)
                    time.sleep(min(backoff, 8)); backoff = min(backoff * 2, 8); fails = 0
                    s.open(s.src, s.src_kind)
                    continue
                time.sleep(.03); continue
            fails = 0; backoff = 1.0; s.source_status = "live"
            if s.mirror and s.src_kind == "camera":
                f = cv2.flip(f, 1)
            s.mot.update(f)
            now = time.time()
            with s.lock:
                s.frame = f; s.fid += 1; s.frame_ts = now
            rp = s.rec_path
            if rp and s.rec is None:
                os.makedirs(os.path.dirname(rp) or ".", exist_ok=True)
                s.rec = cv2.VideoWriter(rp, cv2.VideoWriter_fourcc(*"mp4v"), 20, (f.shape[1], f.shape[0]))
            if rp and s.rec is not None:
                s.rec.write(draw_cv(f.copy(), list(s.trk.tracks.values()), now, s.faces))
            elif not rp and s.rec is not None:
                s.rec.release(); s.rec = None
            if now > last and s.src_kind != "file":
                s.fps = .9 * s.fps + .1 / (now - last)
            if s.src_kind == "file":
                fps = cap.get(cv2.CAP_PROP_FPS) or 30
                s.fps = fps
                time.sleep(max(0.0, 1 / fps - (now - last)))
            last = now
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        if s.rec is not None:
            try:
                s.rec.release()
            except Exception:
                pass
            s.rec = None

    def _feed_ptz(s, now):
        """Activity that tells the virtual PTZ where to look."""
        if s.ptz is None:
            return
        fw, fh = s.fsize
        for t in s.trk.tracks.values():
            if t.label == "person" and now - t.seen < .5 and t.speed > .25:
                s.ptz.heat.add(t.cx / fw, t.cy / fh, 1.0)
        for (x, y, w, h) in s.mot.boxes:
            s.ptz.heat.add((x + w / 2) / fw, (y + h / 2) / fh, .3)
        weight = {"zone": 4.0, "in": 3.0, "out": 3.0, "new": 2.0}
        for ts, kind, label, tid in reversed(s.trk.hist):
            if ts <= s._feed_t:
                break
            w = weight.get(kind, 0.0)
            if w:
                tr = s.trk.tracks.get(tid)
                if tr is not None:
                    s.ptz.heat.add(tr.cx / fw, tr.cy / fh, w)
        s._feed_t = now

    def _adapt(s, now, infer_ms):
        """Keeps detection FPS inside a target band instead of using a fixed skip count."""
        s._adapt_frames.append(infer_ms)
        if now - s._adapt_t < 1.0 or len(s._adapt_frames) < 8:
            return
        s._adapt_t = now
        avg = sum(s._adapt_frames) / len(s._adapt_frames)
        target_ms = 1000.0 / s.TARGET_DET_FPS.get(s.speed, 20.0)
        if s.speed == "accurate":
            s.det_every = 1
        elif avg > target_ms * 1.25 and s.det_every < 3:
            s.det_every += 1
        elif avg < target_ms * .6 and s.det_every > 1:
            s.det_every -= 1

    def _det(s):
        last = -1; ptz_t = time.time(); t0 = time.time()
        while s.alive:
            with s.lock:
                f, fid, ft = s.frame, s.fid, s.frame_ts
            if f is None or fid == last:
                time.sleep(.004); continue
            last = fid; s.fsize = (f.shape[1], f.shape[0])
            now = time.time()
            if s.ptz is not None and s.ptz.enabled:
                with s.lock:
                    s._feed_ptz(now)
                s.ptz.update(now, now - ptz_t)
            ptz_t = now
            if s.mode in ("motion", "game"):
                continue
            s._n += 1
            every = s.det_every
            # motion gate: a still scene with nothing tracked does not need every frame
            if every == 1 and not s.trk.tracks and s.mot.level < .15 and s.speed != "accurate":
                every = 2
            if every > 1 and s._n % every:
                continue
            t_start = time.time()
            try:
                dets = s.det.run(f) if s.mode != "faces" else []
                faces = s.face.identify(f) if s.mode in ("all", "people", "faces") else []
            except Exception as e:
                s.errors += 1; s.err = str(e)
                log.warning("detection step failed: %s", e)
                time.sleep(.3); continue
            dets = filter_dets(dets, s.conf, s.class_conf)
            now = time.time()
            s.latency_ms = round((now - ft) * 1000, 1); s.infer_ms = round((now - t_start) * 1000, 1)
            with s.lock:
                s.dets = dets; s.faces = faces
                s.trk.update(dets, now, f.shape[0], frame=f, fw=f.shape[1])
                for fc in faces:
                    x, y, w, h = fc["box"]; cx, cy = x + w / 2, y + h / 2
                    for t in s.trk.tracks.values():
                        bx, by, bw, bh = t.box
                        if t.label == "person" and bx <= cx <= bx + bw and by <= cy <= by + bh:
                            t.votes.append(fc["name"] or "?")
                for t in s.trk.tracks.values():
                    t.who = decide_who(list(t.votes))
                s.update_zones(now)
                for fc in faces:
                    nm = fc["name"]
                    if nm and now - s.seen_log.get(nm, 0) > 30:
                        s.seen_log[nm] = now; s.trk.events.append(("seen", nm, 0))
            dt = now - t0; t0 = now
            if dt > 0:
                s.dfps = .85 * s.dfps + .15 / dt
            s._adapt(now, s.infer_ms)
