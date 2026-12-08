"""Engine: OpenCV thread budget, detector warm-up, and re-identification of briefly lost tracks."""
import time, unittest
import numpy as np, cv2
import engine
from engine import Tracker, Detector, apply_cpu_budget


class CpuBudget(unittest.TestCase):
    def test_threads_are_limited_when_asked(self):
        before = cv2.getNumThreads()
        try:
            self.assertEqual(apply_cpu_budget(1), 1)
        finally:
            cv2.setNumThreads(before)

    def test_zero_keeps_opencv_default(self):
        before = cv2.getNumThreads()
        self.assertEqual(apply_cpu_budget(0), before)


class Warmup(unittest.TestCase):
    def test_warmup_runs_one_pass_per_network(self):
        calls = {"n": 0}
        class Net:
            def setInput(self, b): pass
            def forward(self):
                calls["n"] += 1
                return np.zeros((1, 84, 8400), np.float32)
        d = Detector.__new__(Detector)
        d.net, d.size, d.pose, d.pose_size = Net(), 640, Net(), 640
        d.warmup()
        self.assertEqual(calls["n"], 2)

    def test_warmup_survives_a_broken_network(self):
        class Bad:
            def setInput(self, b): raise RuntimeError("broken")
            def forward(self): raise RuntimeError("broken")
        d = Detector.__new__(Detector)
        d.net, d.size, d.pose, d.pose_size = Bad(), 640, None, 640
        d.warmup()          # must not raise


class Reidentify(unittest.TestCase):
    def det(self, x, label="person"):
        return [{"label": label, "conf": .9, "box": (x, 100, 80, 160)}]

    def test_person_hidden_for_a_moment_keeps_id_and_votes(self):
        tr = Tracker(); now = time.time()
        for i in range(4):
            tr.update(self.det(200), now + i * .1, 480)        # last seen at now + 0.3
        original = tr.tracks[1]
        original.votes.extend(["Ali", "Ali", "Ali"])
        tr.update([], now + 2.0, 480)                          # 1.7 s without a box: lost, kept for re-attach
        self.assertNotIn(1, tr.tracks)
        self.assertIn(1, tr.reid)
        tr.update(self.det(206), now + 2.1, 480)               # back, close to where it was
        self.assertIn(1, tr.tracks)
        self.assertIs(tr.tracks[1], original)
        self.assertEqual(list(original.votes)[-3:], ["Ali", "Ali", "Ali"])

    def test_far_away_object_is_a_new_person(self):
        tr = Tracker(); now = time.time()
        for i in range(4):
            tr.update(self.det(200), now + i * .1, 480)
        tr.update([], now + 3.0, 480)
        tr.update(self.det(600), now + 3.1, 480)
        self.assertEqual(len(tr.tracks), 1)
        self.assertNotEqual(list(tr.tracks.keys())[0], 1)

    def test_reattach_window_is_limited(self):
        tr = Tracker(); now = time.time()
        for i in range(4):
            tr.update(self.det(200), now + i * .1, 480)
        tr.update([], now + 2.0, 480)                          # lost
        tr.update([], now + 10.0, 480)                         # 8 s later: beyond REID_SECONDS (3 s)
        tr.update(self.det(200), now + 10.1, 480)
        self.assertNotIn(1, tr.tracks)


if __name__ == "__main__":
    unittest.main()
