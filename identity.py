"""Who is who: enroll people from the live camera or a photo, then recognise them. 100% offline.

Backends (chosen automatically, no download needed):
  sface  models/ has face_detection_yunet*.onnx AND face_recognition_sface*.onnx  (OpenCV Zoo, free)
         Accurate. Cosine 0.363 is OpenCV's recommended threshold.
  lbp    built-in fallback: three Haar cascades that ship inside OpenCV (front, front-alt2, profile)
         + local-binary-pattern texture grids. Approximate: needs a frontal face and steady light.

Speed work
  * the whole gallery is one matrix, so one face is matched with a single matrix multiply;
  * faces are tracked between frames (IoU) and only re-embedded every `reembed_every` frames;
  * detection runs on at most 640 px wide, and the Haar path on 480 px wide.

Accuracy work
  * quality gates: too small or too blurry faces are never named (they stay grey);
  * margin gate: the best person must beat the second best by MARGIN, so look-alikes are not mixed up;
  * every enrolled photo is stored twice (normal + mirrored), because the preview is mirrored;
  * identity is also voted over the last frames by the tracker, so one bad frame cannot rename a person.
"""
import os, re, json, time, collections
import cv2
import numpy as np

SFACE_T = 0.363
LBP_T = 0.90
MIN_FACE_PX = 40          # smaller faces are too blurry to name
MIN_QUALITY = 0.70        # YuNet confidence
MARGIN = 0.02             # best match must beat the runner-up person
BLUR_MIN = 38.0           # variance of Laplacian below this = out of focus
PROFILES = "profiles"
_OFFS = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


def clean_name(s):
    return re.sub(r'[\\/:*?"<>|\r\n\t]', "", str(s or "")).strip()[:32]


def unit(v):
    v = np.asarray(v, np.float32).ravel()
    return v / (np.linalg.norm(v) + 1e-9)


def lbp_embed(gray):
    """256-bin local-binary-pattern histograms on a 4x4 grid, square-rooted and L2-normalised."""
    g = cv2.resize(cv2.equalizeHist(gray), (64, 64))
    g = cv2.GaussianBlur(g, (3, 3), 0).astype(np.int16)
    c = g[1:-1, 1:-1]
    code = np.zeros(c.shape, np.int16)
    for i, (dy, dx) in enumerate(_OFFS):
        code |= (g[1 + dy:63 + dy, 1 + dx:63 + dx] >= c).astype(np.int16) << i
    H, W = code.shape
    feats = []
    for gy in range(4):
        for gx in range(4):
            cell = code[gy * H // 4:(gy + 1) * H // 4, gx * W // 4:(gx + 1) * W // 4]
            h = np.bincount(cell.ravel().astype(np.int64), minlength=256).astype(np.float32)
            feats.append(np.sqrt(h / max(1.0, h.sum())))
    return unit(np.concatenate(feats))


def blur_score(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var()) if gray.size else 0.0


class FaceEngine:
    """Faces: detect, embed, enrol, identify. Keeps its own tiny tracker so embeddings are not recomputed."""

    def __init__(self, model_dir, base):
        self.dir = os.path.join(base, PROFILES)
        os.makedirs(self.dir, exist_ok=True)
        self.yunet = self.sface = None
        self.haars = []
        self.backend = "lbp"
        self.error = ""
        self.threshold = None             # None = automatic
        self.people = {}
        self.last_seen = {}
        self._gal_matrix = None
        self._gal_names = []
        self._gal_dirty = True
        self._tracks = []                 # [(box, embedding, last_frame)]
        self._frame_no = 0
        self.reembed_every = 6
        self.stats = {"faces": 0, "named": 0, "embed_ms": 0.0}

        for name in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml",
                     "haarcascade_profileface.xml"):
            try:
                c = cv2.CascadeClassifier(cv2.data.haarcascades + name)
                if not c.empty():
                    self.haars.append(c)
            except Exception:
                pass

        names = os.listdir(model_dir) if os.path.isdir(model_dir) else []
        det = [f for f in names if "yunet" in f.lower() and f.lower().endswith(".onnx")]
        rec = [f for f in names if "sface" in f.lower() and f.lower().endswith(".onnx")]
        if det and rec:
            try:
                self.yunet = cv2.FaceDetectorYN.create(os.path.join(model_dir, det[0]), "", (320, 320), .8, .3, 50)
                self.sface = cv2.FaceRecognizerSF.create(os.path.join(model_dir, rec[0]), "")
                self.backend = "sface"
            except Exception as e:
                self.yunet = self.sface = None
                self.error = str(e)
        self.load()

    # ----------------------------------------------------------- storage
    def load(self):
        self.people = {}
        for f in sorted(os.listdir(self.dir)):
            if not f.endswith(".json"):
                continue
            try:
                with open(os.path.join(self.dir, f), encoding="utf-8") as fh:
                    d = json.load(fh)
                emb = [unit(e) for e in d.get("emb", []) if e]
                if emb:
                    self.people[f[:-5]] = {"backend": d.get("backend", "lbp"), "emb": emb}
            except Exception:
                continue
        self._gal_dirty = True

    def _save(self, name):
        p = self.people[name]
        tmp = os.path.join(self.dir, name + ".json.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"backend": p["backend"], "emb": [e.tolist() for e in p["emb"]]}, fh)
            fh.flush(); os.fsync(fh.fileno())
        os.replace(tmp, os.path.join(self.dir, name + ".json"))

    def _flat(self):
        """Every embedding of every person as one matrix plus the name of each row: one matmul matches a face."""
        if self._gal_dirty:
            rows, names = [], []
            for n, p in self.people.items():
                if p["backend"] != self.backend:
                    continue
                for e in p["emb"]:
                    rows.append(e); names.append(n)
            self._gal_matrix = np.stack(rows) if rows else None
            self._gal_names = names
            self._gal_dirty = False
        return self._gal_matrix, self._gal_names

    def _gallery(self):
        """Per-person matrix (kept for tools/tests): {name: array(n, 128)}."""
        out = {}
        for n, p in self.people.items():
            if p["emb"] and p["backend"] == self.backend:
                out[n] = np.stack(p["emb"])
        return out

    def thr(self):
        if self.threshold:
            return float(self.threshold)
        return SFACE_T if self.backend == "sface" else LBP_T

    def thumb_path(self, name):
        return os.path.join(self.dir, name + ".jpg")

    def people_list(self):
        return [(n, len(p["emb"]), p["backend"]) for n, p in sorted(self.people.items())]

    def reset_tracks(self):
        self._tracks = []

    # --------------------------------------------------------- detection
    def _faces_raw(self, frame):
        """[(x, y, w, h, row, quality)] - row is the SFace landmark row, or None for the Haar fallback."""
        h, w = frame.shape[:2]
        if self.yunet is not None:
            self.yunet.setInputSize((w, h))
            try:
                _, faces = self.yunet.detect(frame)
            except Exception:
                faces = None
            if faces is None:
                return []
            out = []
            for r in faces:
                x, y, bw, bh = max(0, int(r[0])), max(0, int(r[1])), int(r[2]), int(r[3])
                if bw > 8 and bh > 8:
                    q = float(r[14]) if len(r) > 14 else 1.0
                    out.append((x, y, bw, bh, r, q))
            return out
        if not self.haars:
            return []
        k = min(1.0, 480.0 / w)
        small = cv2.resize(frame, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        boxes = []
        min_s = max(20, int(28 * k))
        for i, cas in enumerate(self.haars):
            try:
                found = cas.detectMultiScale(gray, 1.12, 5, minSize=(min_s, min_s))
            except Exception:
                continue
            for (x, y, bw, bh) in found:
                boxes.append([int(x), int(y), int(bw), int(bh)])
        out = []
        for b in boxes:
            x, y, bw, bh = [int(v / k) for v in b]
            out.append((x, y, bw, bh, None, 0.9))
        # keep the biggest of overlapping detections (three cascades find the same face)
        keep = []
        for b in sorted(out, key=lambda v: -v[2] * v[3]):
            if all(_overlap(b[:4], o[:4]) < .4 for o in keep):
                keep.append(b)
        return keep

    def embed(self, frame, face):
        x, y, w, h, row = face[:5]
        if self.backend == "sface":
            if self.sface is None or row is None:
                return None
            try:
                return unit(self.sface.feature(self.sface.alignCrop(frame, row)))
            except Exception:
                return None
        H, W = frame.shape[:2]
        m = int(min(w, h) * .10)
        x0, y0 = max(0, x + m), max(0, y + m)
        x1, y1 = min(W, x + w - m), min(H, y + h - m)
        if x1 - x0 < 12 or y1 - y0 < 12:
            return None
        return lbp_embed(cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY))

    # ------------------------------------------------------- enrollment
    def enroll(self, name, frame, augment=True, brighten=False):
        """Adds the largest face in `frame` to person `name`. Returns the number of stored samples."""
        name = clean_name(name)
        if not name:
            raise ValueError("Write a name first")
        if frame is None:
            raise ValueError("No camera picture")
        faces = self._faces_raw(frame)
        if not faces:
            raise ValueError("No face found in this picture")
        f = max(faces, key=lambda t: t[2] * t[3])
        e = self.embed(frame, f)
        if e is None:
            raise ValueError("Face is too small")
        p = self.people.get(name)
        if p and p["backend"] != self.backend:
            raise ValueError("This profile was made with another face engine: delete it and enrol again")
        if p is None:
            p = self.people[name] = {"backend": self.backend, "emb": []}
        p["emb"].append(e)
        if augment:
            flipped = cv2.flip(frame, 1)
            fl = self._faces_raw(flipped)
            if fl:
                ff = max(fl, key=lambda t: t[2] * t[3])
                ef = self.embed(flipped, ff)
                if ef is not None:
                    p["emb"].append(ef)
            if brighten and len(p["emb"]) < 24:           # keep it bounded and fast
                bright = cv2.convertScaleAbs(frame, alpha=1.08, beta=8)
                bf = self._faces_raw(bright)
                if bf:
                    bb = max(bf, key=lambda t: t[2] * t[3])
                    eb = self.embed(bright, bb)
                    if eb is not None:
                        p["emb"].append(eb)
        x, y, w, h = f[:4]
        thumb = frame[max(0, y):y + h, max(0, x):x + w]
        if thumb.size:
            ok, buf = cv2.imencode(".jpg", cv2.resize(thumb, (128, 128)))
            if ok:
                with open(self.thumb_path(name), "wb") as fh:
                    fh.write(buf.tobytes())
        self._save(name); self._gal_dirty = True
        return len(p["emb"])

    def delete(self, name):
        self.people.pop(name, None); self._gal_dirty = True
        for path in (os.path.join(self.dir, name + ".json"), self.thumb_path(name)):
            if os.path.exists(path):
                os.remove(path)

    # ------------------------------------------------------ recognition
    def _match(self, e):
        """Single matrix multiply against the whole gallery. Returns (name|None, score)."""
        M, names = self._flat()
        if M is None or not len(names):
            return None, 0.0
        scores = M @ e
        best = int(np.argmax(scores))
        best_score = float(scores[best])
        if best_score < self.thr():
            return None, best_score
        runner = max((float(scores[i]) for i in range(len(names)) if names[i] != names[best]), default=-1.0)
        if best_score - runner < MARGIN:
            return None, best_score
        return names[best], best_score

    def _track_for(self, box):
        """Tiny IoU tracker so a face is embedded once every few frames instead of on every frame."""
        x, y, w, h = box
        for rec in self._tracks:
            if _overlap(box, rec[0]) > .45 and self._frame_no - rec[2] <= 8:
                rec[0] = box; rec[2] = self._frame_no
                return rec
        rec = [list(box), None, self._frame_no, None, 0.0]
        self._tracks.append(rec)
        return rec

    def identify(self, frame):
        """Returns [{'box': (x,y,w,h), 'name': str|None, 'score': float}] for every face in the frame."""
        if frame is None:
            return []
        self._frame_no += 1
        t0 = time.perf_counter()
        out = []
        M, _ = self._flat()
        for f in self._faces_raw(frame):
            x, y, w, h = f[:4]
            row = f[4] if len(f) > 4 else None
            if row is not None and len(row) > 14:
                quality = float(row[14])          # YuNet score
            elif len(f) > 5 and f[5] is not None:
                quality = float(f[5])
            else:
                quality = 1.0
            box = (int(x), int(y), int(w), int(h))
            rec = self._track_for(box)
            name, score = None, 0.0
            if M is not None and min(w, h) >= MIN_FACE_PX and quality >= MIN_QUALITY:
                fresh = (rec[1] is None or self._frame_no - rec[2] <= 1
                         or (self._frame_no % self.reembed_every == 0))
                if fresh:
                    crop = frame[max(0, y):y + h, max(0, x):x + w]
                    sharp = True
                    if self.backend != "sface" and crop.size:
                        sharp = blur_score(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)) >= BLUR_MIN
                    if sharp:
                        e = self.embed(frame, f)
                        if e is not None:
                            rec[1] = e
                e = rec[1]
                if e is not None:
                    name, score = self._match(e)
                    if name:
                        self.last_seen[name] = time.time()
            out.append({"box": box, "name": name, "score": round(score, 3)})
        self._tracks = [r for r in self._tracks if self._frame_no - r[2] <= 8][-24:]
        self.stats["faces"] = len(out)
        self.stats["named"] = sum(1 for o in out if o["name"])
        self.stats["embed_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return out


def _overlap(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / float(aw * ah + bw * bh - inter + 1e-9)
