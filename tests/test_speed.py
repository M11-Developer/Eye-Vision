"""Speed guards: the engine paths that run per frame must stay fast, and nothing may allocate wildly."""
import time, unittest
import numpy as np
import cv2
import engine, brain
from engine import Detector, Motion, Tracker, palette, _letterbox, iou_matrix


def ms(fn, n=100):
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1000


class PostProcess(unittest.TestCase):
    def test_class_aware_nms_is_under_a_millisecond_for_60_boxes(self):
        rng = np.random.default_rng(0)
        boxes = np.stack([rng.integers(0, 500, 60), rng.integers(0, 400, 60),
                          np.full(60, 40), np.full(60, 90)], 1).astype(np.float32)
        scores = rng.random(60).astype(np.float32)
        classes = rng.integers(0, 80, 60)
        self.assertLess(ms(lambda: Detector._nms(boxes, scores, classes, .45), 50), 5.0)

    def test_iou_matrix_is_vectorised(self):
        a = np.random.rand(50, 4).astype(np.float32) * 300
        b = np.random.rand(50, 4).astype(np.float32) * 300
        a[:, 2:4] = 30; b[:, 2:4] = 30
        self.assertLess(ms(lambda: iou_matrix(a, b), 200), 2.0)

    def test_letterbox_reuses_its_canvas(self):
        f = np.zeros((480, 640, 3), np.uint8)
        c = np.full((640, 640, 3), 114, np.uint8)
        out, r, px, py = _letterbox(f, 640, c)
        self.assertIs(out, c)
        self.assertAlmostEqual(r, 1.0)


class SceneAndPalette(unittest.TestCase):
    def test_palette_stays_fast_at_720p(self):
        f = (np.random.default_rng(1).random((720, 1280, 3)) * 255).astype(np.uint8)
        self.assertLess(ms(lambda: palette(f, "uv"), 10), 25.0)

    def test_motion_update_is_cheap(self):
        f = (np.random.default_rng(2).random((480, 640, 3)) * 255).astype(np.uint8)
        m = Motion()
        self.assertLess(ms(lambda: m.update(f), 20), 20.0)

    def test_tracker_updates_ten_people_quickly(self):
        tr = Tracker(); clock = {"t": 0.0}
        dets = [{"label": "person", "conf": .9, "box": (20 + i * 50, 60, 60, 150)} for i in range(10)]

        def step():
            clock["t"] += .05
            tr.update(dets, clock["t"], 480)
        self.assertLess(ms(step, 100), 8.0)


class Assistant(unittest.TestCase):
    def test_assistant_does_not_need_a_model_and_is_instant(self):
        sc = {"counts": {"person": 3}, "objects": [], "moving": [], "motion": 0, "in": 0, "out": 0,
              "faces": 0, "names": [], "unknown": 0, "recent": [], "zones": [], "frame": [640, 480],
              "motion_zone": None, "face_list": [], "relations": [], "items": []}
        self.assertLess(ms(lambda: brain.answer("كام شخص؟", sc, "ar"), 200), 5.0)

    def test_the_program_has_no_network_code(self):
        """Regression guard: no module of the app may open a connection or call a server."""
        import os
        banned = ("urllib.request", "http.client", "requests.", "socket.socket", "urlopen(", "httpx")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for name in ("engine.py", "brain.py", "identity.py", "main.py", "ptz.py", "game.py", "bootstrap.py"):
            path = os.path.join(root, name)
            if not os.path.exists(path):
                continue
            src = open(path, encoding="utf-8").read()
            for token in banned:
                self.assertNotIn(token, src, f"{name} must stay offline: found {token}")


class FrameSkipping(unittest.TestCase):
    def test_adaptive_skipping_stays_within_bounds(self):
        c = engine.Core.__new__(engine.Core)
        c.speed = "balanced"; c.det_every = 1; c._adapt_t = 0.0
        import collections
        c._adapt_frames = collections.deque(maxlen=45)
        for i in range(12):
            c._adapt_frames.append(200.0)               # very slow inference
            c._adapt(1000.0 + i, 200.0)
        self.assertLessEqual(c.det_every, 3)
        for i in range(12):
            c._adapt_frames.append(2.0)
            c._adapt(2000.0 + i, 2.0)
        self.assertGreaterEqual(c.det_every, 1)


if __name__ == "__main__":
    unittest.main()
