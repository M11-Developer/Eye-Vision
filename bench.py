"""Speed report:  py -3.11 bench.py   (Linux/macOS: python3 bench.py)

Numbers come from this computer. The detector figures use a stand-in network, so you can compare them with
your own machine; the tracker, scene, palette and assistant figures are the real code paths.
"""
import statistics, sys, time
import numpy as np
import cv2
import engine, brain
from engine import Tracker, Motion, palette, Core, Detector, _hungarian, iou_matrix


def timeit(fn, n=300):
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1000


class FakeNet:
    """Returns a YOLOv8-shaped tensor with `k` boxes, so the detector path can be measured without a model."""
    def __init__(self, k=12):
        self.out = np.zeros((1, 84, 8400), np.float32)
        for i in range(k):
            self.out[0, :4, i] = [320 + i, 300, 90, 160]
            self.out[0, 4, i] = .9

    def setInput(self, b):
        pass

    def forward(self):
        return self.out


def crowded_core(n=10):
    tr = Tracker(); now = time.time()
    frame = (np.random.rand(480, 640, 3) * 255).astype(np.uint8)
    for k in range(2):
        dets = [{"label": "person", "conf": .9, "box": (20 + i * 50, 60 + k * 3, 60, 150)} for i in range(n)]
        dets.append({"label": "cup", "conf": .8, "box": (300, 300, 40, 40)})
        tr.update(dets, now - .1 + k * .1, 480, frame=frame, fw=640)
    c = Core.__new__(Core)
    c.trk = tr; c.fsize = (640, 480); c.faces = []; c.zones = []; c.fps = 30.0; c.dfps = 20.0

    class M:
        level = 3.0; mask = None; boxes = []
    c.mot = M()
    return c


def main():
    print("=== EYE Vision Studio - speed report (this computer) ===\n")
    frame = (np.random.rand(480, 640, 3) * 255).astype(np.uint8)
    c = crowded_core(10)
    print(f"scene facts (10 people + cup)     : {timeit(lambda: Core.scene(c), 500):.3f} ms")
    tr = Tracker()
    dets = [{"label": "person", "conf": .9, "box": (20 + i * 50, 60, 60, 150)} for i in range(10)]
    clock = {"t": time.time()}

    def step():
        clock["t"] += .05
        tr.update(dets, clock["t"], 480)
    print(f"tracker update (10 people)        : {timeit(step, 200):.3f} ms")
    a = np.random.rand(40, 4).astype(np.float32) * 100
    b = np.random.rand(40, 4).astype(np.float32) * 100
    a[:, 2:4] = 20; b[:, 2:4] = 20
    print(f"IoU matrix 40x40 (vectorised)     : {timeit(lambda: iou_matrix(a, b), 500):.3f} ms")
    cost = np.random.rand(20, 20).astype(np.float64)
    print(f"Hungarian 20x20 (association)     : {timeit(lambda: _hungarian(cost), 200):.3f} ms")
    d = Detector.__new__(Detector)
    d.net, d.session, d.size, d.pose, d.pose_session, d.pose_size, d.conf, d.hog = FakeNet(), None, 640, None, None, 640, .25, None
    d._canvas = {}
    boxes = np.array([[100 + i, 100, 60, 120] for i in range(30)], np.float32)
    scores = np.random.rand(30).astype(np.float32)
    classes = np.random.randint(0, 3, 30)
    print(f"detector post-process (30 boxes)  : {timeit(lambda: Detector._nms(boxes, scores, classes, .45), 300):.3f} ms")
    print(f"letterbox 640x480 -> 640          : {timeit(lambda: engine._letterbox(frame, 640), 300):.3f} ms")
    print(f"palette {engine.palette.__name__} uv 640x480      : {timeit(lambda: palette(frame, 'uv'), 100):.2f} ms")
    m = Motion()
    print(f"motion update 640x480             : {timeit(lambda: m.update(frame), 60):.2f} ms")
    sc = Core.scene(c)
    bank = ["كام شخص؟", "مين موجود؟", "إيه اللي بيتحرك؟", "صف المشهد", "how many people", "where is the cup",
            "turn the alarm on", "infrared", "سجّل الوش ده باسم أحمد"]
    t0 = time.perf_counter()
    for _ in range(2000):
        for q in bank:
            brain.answer(q, sc, "ar")
    print(f"assistant (rules, 9 questions)    : {(time.perf_counter() - t0) / 2000 * 1000:.4f} ms per question")
    try:
        import onnxruntime                                  # noqa: F401
        print("\nONNX Runtime is installed: the detector uses it automatically.")
    except Exception:
        print("\nONNX Runtime is not installed (optional): OpenCV DNN is used.")
    print("\nReminder: no model file is involved anywhere in these numbers.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
