"""Settings.

Validated on load (a damaged or hand-edited file never stops the app) and saved safely: the new file is
written to a temporary name, flushed to disk and then swapped in, so a crash while saving cannot corrupt it.

Every key here belongs to this computer only. There is no server address, no API key and no model path,
because the program does not talk to any model server.
"""
import json, os

PALETTES = ("normal", "infrared", "uv", "thermal", "night")
SPEEDS = ("balanced", "fast", "accurate")
DEFAULTS = {
    "developer": "محمد السيد · M-Eleven",   # shown in the Credits window
    "lang": "en",
    "camera": 0,
    "conf": .45,
    "best": 0,                     # best score of the Motion Pop game
    "palette": "normal",
    "names": True,                 # names above heads
    "skel": False,                 # body points
    "alarm_unk": True,             # alarm only for people who are not enrolled
    "face_t": 0,                   # 0 = automatic match threshold
    "speed": "balanced",
    "ptz": False,                  # virtual PTZ auto-follow
    "phone_url": "",
    "phone_preset": "ip_webcam",
    "cv_threads": 2,               # OpenCV thread budget (0 = leave OpenCV alone)
    "assist_control": True,        # the built-in assistant may change modes and switches
    "det_conf": .25,               # detector threshold before the UI confidence filter
}
_TEXT = ("developer", "phone_url")
_FLAGS = ("names", "skel", "alarm_unk", "ptz", "assist_control")


def clean(raw):
    out = dict(DEFAULTS)
    if not isinstance(raw, dict):
        return out

    def number(key, lo, hi, cast=float):
        try:
            out[key] = min(max(cast(raw[key]), lo), hi)
        except (KeyError, TypeError, ValueError):
            pass

    number("conf", .2, .9); number("camera", 0, 4, int); number("face_t", 0, .95)
    number("cv_threads", 0, 16, int); number("best", 0, 10 ** 9, int); number("det_conf", .1, .9)
    for k in _FLAGS:
        if isinstance(raw.get(k), bool):
            out[k] = raw[k]
    for k in _TEXT:
        if isinstance(raw.get(k), str):
            out[k] = raw[k][:500]
    if raw.get("palette") in PALETTES:
        out["palette"] = raw["palette"]
    if raw.get("speed") in SPEEDS:
        out["speed"] = raw["speed"]
    if raw.get("lang") in ("en", "ar"):
        out["lang"] = raw["lang"]
    if raw.get("phone_preset") in ("ip_webcam", "droidcam"):
        out["phone_preset"] = raw["phone_preset"]
    if 0 < out["face_t"] < .2:              # too low to be a real threshold: treat as automatic
        out["face_t"] = 0
    return out


def load(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return clean(json.load(fh))
    except (OSError, ValueError):
        return dict(DEFAULTS)


def save(path, cfg):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(clean(cfg), fh, ensure_ascii=False, indent=2)
        fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, path)
