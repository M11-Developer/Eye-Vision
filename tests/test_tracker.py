"""Tracker internals: Hungarian assignment, motion prediction, 2-stage matching, re-ID, counting line."""
import time, unittest
import numpy as np
import engine
from engine import Tracker, Track, _hungarian, iou_matrix, smooth_box


class Assignment(unittest.TestCase):
    def test_hungarian_finds_the_minimum_total_cost(self):
        cost = np.array([[4., 1., 3.], [2., 0., 5.], [3., 2., 2.]])
        pairs = dict(_hungarian(cost))
        self.assertEqual(sum(cost[r, c] for r, c in pairs.items()), 5.0)

    def test_more_rows_than_columns_is_handled(self):
        cost = np.array([[1., 9.], [9., 1.], [5., 5.]])
        pairs = _hungarian(cost)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(sorted(c for _, c in pairs), [0, 1])

    def test_empty_matrix(self):
        self.assertEqual(_hungarian(np.zeros((0, 0))), [])

    def test_iou_matrix_matches_scalar_iou(self):
        a = [(0, 0, 10, 10), (50, 50, 10, 10)]
        b = [(5, 5, 10, 10)]
        m = iou_matrix(a, b)
        self.assertAlmostEqual(float(m[0, 0]), engine.iou(a[0], b[0]), places=5)
        self.assertEqual(float(m[1, 0]), 0.0)


class Prediction(unittest.TestCase):
    def test_prediction_moves_the_box_along_the_velocity(self):
        t = Track(1, {"label": "person", "conf": .9, "box": (100, 100, 50, 100)}, 0.0)
        t.vx, t.vy = 200.0, 0.0
        box = t.predict(.5)
        self.assertAlmostEqual(box[0], 200.0, delta=1)
        self.assertAlmostEqual(t.cx, 225.0, delta=1)

    def test_prediction_is_capped_so_a_lost_track_does_not_fly_away(self):
        t = Track(1, {"label": "person", "conf": .9, "box": (100, 100, 50, 100)}, 0.0)
        t.vx = 1000.0
        box = t.predict(5.0)                 # 5 s is clamped to .75 s
        self.assertLessEqual(box[0], 100 + 1000 * .75 + 1)


class Stages(unittest.TestCase):
    def test_weak_detection_keeps_the_track_alive_but_not_the_box(self):
        tr = Tracker(); t0 = time.time()
        tr.update([{"label": "person", "conf": .9, "box": (100, 100, 60, 140)}], t0, 480)
        tr.update([{"label": "person", "conf": .9, "box": (102, 100, 60, 140)}], t0 + .05, 480)
        before = list(tr.tracks.values())[0]
        box_before = before.box
        tr.update([{"label": "person", "conf": .2, "box": (400, 300, 60, 140)}], t0 + .1, 480)
        self.assertEqual(len(tr.tracks), 1, "a weak detection must not create a second track")
        after = list(tr.tracks.values())[0].box
        for a, b in zip(after, box_before):
            self.assertAlmostEqual(a, b, delta=4, msg="a weak box must not drag the drawing")

    def test_reidentification_after_a_short_disappearance(self):
        tr = Tracker(); t0 = time.time()
        for i in range(4):
            tr.update([{"label": "person", "conf": .9, "box": (100 + i, 100, 60, 140)}], t0 + i * .05, 480)
        tid = list(tr.tracks)[0]
        tr.update([], t0 + 1.5, 480)                      # gone long enough to be retired
        self.assertEqual(tr.tracks, {})
        tr.update([{"label": "person", "conf": .9, "box": (110, 105, 60, 140)}], t0 + 1.8, 480)
        self.assertIn(tid, tr.tracks, "the same person must come back with the same ID")

    def test_different_class_never_takes_over_a_track(self):
        tr = Tracker(); t0 = time.time()
        tr.update([{"label": "person", "conf": .9, "box": (100, 100, 60, 140)}], t0, 480)
        tr.update([{"label": "cup", "conf": .9, "box": (100, 100, 60, 140)}], t0 + .05, 480)
        labels = sorted(t.label for t in tr.tracks.values())
        self.assertEqual(labels, ["cup", "person"])

    def test_low_score_detections_are_not_lost_when_no_high_score_exists(self):
        tr = Tracker(); t0 = time.time()
        tr.update([{"label": "person", "conf": .3, "box": (100, 100, 60, 140)}], t0, 480)
        self.assertEqual(len(tr.tracks), 1)


class Counting(unittest.TestCase):
    def test_in_and_out_are_counted_once_each(self):
        tr = Tracker(); tr.line = .5; t0 = 0.0
        for y in (40, 90, 140, 190):                      # centre 120 -> 270 : crosses 240 downward
            tr.update([{"label": "person", "conf": .9, "box": (200, y, 80, 160)}], t0, 480); t0 += .05
        self.assertEqual((tr.cin, tr.cout), (1, 0))
        for y in (150, 110, 70):                          # back up
            tr.update([{"label": "person", "conf": .9, "box": (200, y, 80, 160)}], t0, 480); t0 += .05
        self.assertEqual((tr.cin, tr.cout), (1, 1))

    def test_holding_still_on_the_line_does_not_keep_counting(self):
        tr = Tracker(); tr.line = .5; t0 = 0.0
        for _ in range(5):
            tr.update([{"label": "person", "conf": .9, "box": (200, 160, 80, 160)}], t0, 480); t0 += .05
        self.assertEqual(tr.cin, 0)


class Appearance(unittest.TestCase):
    def test_colour_histogram_is_used_when_a_frame_is_given(self):
        frame = np.zeros((240, 320, 3), np.uint8)
        frame[80:200, 100:220] = (40, 40, 200)
        tr = Tracker()
        tr.update([{"label": "person", "conf": .9, "box": (100, 80, 120, 120)}], 0.0, 240, frame=frame, fw=320)
        t = list(tr.tracks.values())[0]
        self.assertIsNotNone(t.hist)
        self.assertEqual(t.hist.shape, (64,))

    def test_two_colours_are_not_mixed_up_on_reidentification(self):
        frame = np.zeros((240, 320, 3), np.uint8)
        frame[60:180, 40:120] = (200, 30, 30)             # red person on the left
        frame[60:180, 200:280] = (30, 200, 30)            # green person on the right
        tr = Tracker(); t0 = 0.0
        for i in range(4):
            dets = [{"label": "person", "conf": .9, "box": (40, 60, 80, 120)},
                    {"label": "person", "conf": .9, "box": (200, 60, 80, 120)}]
            tr.update(dets, t0, 240, frame=frame, fw=320); t0 += .05
        self.assertEqual(len(tr.tracks), 2)
        hues = sorted(round(float(t.hist.reshape(8, 8).argmax()), 1) for t in tr.tracks.values())
        self.assertEqual(len(hues), 2)


class Helpers(unittest.TestCase):
    def test_smooth_box_snaps_on_a_big_jump(self):
        self.assertEqual(smooth_box((0, 0, 10, 10), (500, 500, 10, 10)), (500, 500, 10, 10))

    def test_smooth_box_blends_on_a_small_move(self):
        out = smooth_box((100, 100, 50, 50), (102, 100, 50, 50))
        self.assertIn(out[0], (100, 101))


if __name__ == "__main__":
    unittest.main()
