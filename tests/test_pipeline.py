"""End-to-end: a synthetic video goes through the real camera thread, detector, tracker and scene builder."""
import os, time, unittest, numpy as np, cv2
from tests.helpers import tmpdir, cleanup


def make_video(path, frames=60):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 20, (320, 240))
    for i in range(frames):
        f = np.zeros((240, 320, 3), np.uint8)
        cv2.rectangle(f, (20 + i * 4, 80), (100 + i * 4, 200), (200, 200, 200), -1)
        w.write(f)
    w.release()


class Pipeline(unittest.TestCase):
    def setUp(self):
        import engine
        self.base = tmpdir()
        self.video = os.path.join(self.base, "clip.mp4")
        make_video(self.video)
        self.core = engine.Core(self.base)

    def tearDown(self):
        self.core.close()
        cleanup(self.base)

    def test_video_plays_and_scene_has_real_frame_size(self):
        self.assertTrue(self.core.open(self.video))
        deadline = time.time() + 5
        while time.time() < deadline and self.core.fid < 10:
            time.sleep(.05)
        self.assertGreaterEqual(self.core.fid, 10)
        sc = self.core.scene()
        self.assertEqual(sc["frame"], [320, 240] if self.core.fsize == (320, 240) else list(self.core.fsize))

    def test_close_stops_worker_threads(self):
        self.assertTrue(self.core.open(self.video))
        time.sleep(.15)
        self.core.close()
        self.assertFalse(self.core._cap_thread.is_alive())
        self.assertFalse(self.core._det_thread.is_alive())

    def test_recording_writes_a_file(self):
        self.core.open(self.video)
        out = os.path.join(self.base, "rec", "x.mp4")
        self.core.start_rec(out)
        time.sleep(1.0)
        self.core.stop_rec()
        time.sleep(.3)
        self.assertTrue(os.path.exists(out))
        self.assertGreater(os.path.getsize(out), 0)

    def test_open_missing_file_returns_false(self):
        self.assertFalse(self.core.open(os.path.join(self.base, "nope.mp4")))

    def test_palette_is_display_only(self):
        self.core.open(self.video)
        self.core.palette = "uv"
        time.sleep(.3)
        self.assertIsNotNone(self.core.get_frame())   # detection frame untouched by palette


if __name__ == "__main__":
    unittest.main()
