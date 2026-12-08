import unittest, numpy as np, cv2
import engine
from engine import Detector, Tracker, Track, decide_who, pose_hints, palette, PALETTES, iou, _letterbox, EN_NAMES


class FakeNet:
    """A network whose forward() returns a fixed YOLO-style tensor."""
    def __init__(self, out):
        self.out = out
    def setInput(self, b):
        pass
    def forward(self):
        return self.out


def yolo_tensor(rows):
    """rows: list of (cx, cy, w, h, [(class, score)]) in letterbox coordinates."""
    o = np.zeros((1, 84, 8400), np.float32)
    for i, (cx, cy, w, h, cls) in enumerate(rows):
        o[0, :4, i] = [cx, cy, w, h]
        for c, sc in cls:
            o[0, 4 + c, i] = sc
    return o


def pose_tensor(person_rows):
    """person_rows: list of (box, score, keypoints[17][x,y,c])."""
    o = np.zeros((1, 56, 8400), np.float32)
    for i, (box, sc, kps) in enumerate(person_rows):
        o[0, :4, i] = box
        o[0, 4, i] = sc
        for j, (x, y, c) in enumerate(kps):
            o[0, 5 + 3 * j:8 + 3 * j, i] = [x, y, c]
    return o


def detector_with(net=None, pose=None):
    d = Detector.__new__(Detector)
    d.net, d.size, d.pose, d.pose_size, d.conf, d.hog = net, 640, pose, 640, .25, None
    return d


class Detection(unittest.TestCase):
    def test_class_aware_nms_keeps_overlapping_different_classes(self):
        # a person and a bag standing at the same spot must both survive
        out = yolo_tensor([(320, 320, 200, 200, [(0, .9)]), (322, 322, 200, 200, [(24, .8)])])
        dets = detector_with(net=FakeNet(out)).run(np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(sorted(d["label"] for d in dets), ["backpack", "person"])

    def test_same_class_duplicates_are_suppressed(self):
        out = yolo_tensor([(320, 320, 200, 200, [(0, .9)]), (321, 321, 200, 200, [(0, .8)])])
        dets = detector_with(net=FakeNet(out)).run(np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(len(dets), 1)

    def test_letterbox_maps_back_to_original_pixels(self):
        img, r, px, py = _letterbox(np.zeros((480, 640, 3), np.uint8), 640)
        self.assertEqual(img.shape, (640, 640, 3))
        self.assertAlmostEqual(r, 1.0)
        out = yolo_tensor([(320, 320, 100, 100, [(0, .9)])])
        d = detector_with(net=FakeNet(out)).run(np.zeros((480, 640, 3), np.uint8))[0]
        self.assertEqual(d["box"][2], 100)

    def test_end_to_end_yolo_rejects_nonfinite_and_invalid_classes(self):
        # End-to-end YOLO rows are xyxy, confidence, class. Bad class values must be skipped.
        out = np.array([[[10, 100, 80, 180, .9, 0],
                         [20, 110, 90, 190, .8, np.nan],
                         [30, 120, 100, 200, .7, 99],
                         [40, 130, 110, 210, .6, 1.5],
                         [50, 140, 120, 220, np.inf, 0]]], dtype=np.float32)
        dets = detector_with(net=FakeNet(out)).run(np.zeros((480, 640, 3), np.uint8))
        self.assertEqual([d["label"] for d in dets], ["person"])

    def test_yolov5_objectness_layout_is_supported(self):
        out = np.zeros((1, 100, 85), np.float32)
        out[0, 0, :5] = [320, 320, 100, 100, .9]
        out[0, 0, 5] = .95
        dets = detector_with(net=FakeNet(out)).run(np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0]["label"], "person")
        self.assertAlmostEqual(dets[0]["conf"], .855, places=3)

    def test_yolo_segmentation_extra_channels_do_not_become_classes(self):
        out = np.zeros((1, 116, 8400), np.float32)
        out[0, :4, 0] = [320, 320, 100, 100]
        out[0, 4, 0] = .91       # person score
        out[0, 84:, 0] = .99    # mask coefficients must be ignored by the detector
        dets = detector_with(net=FakeNet(out)).run(np.zeros((480, 640, 3), np.uint8))
        self.assertEqual([d["label"] for d in dets], ["person"])

    def test_boxes_are_clipped_to_original_frame(self):
        d = detector_with()
        boxes = d._boxes(np.array([[5, 5, 20, 20]], np.float32), 1.0, 0, 0, 100, 100)
        self.assertEqual(boxes, [[0, 0, 15, 15]])

    def test_invalid_or_outside_boxes_are_discarded(self):
        out = yolo_tensor([(320, 320, -5, 100, [(0, .99)]), (900, 900, 100, 100, [(0, .98)])])
        dets = detector_with(net=FakeNet(out)).run(np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(dets, [])

    def test_pose_keypoints_attached_to_person(self):
        kps = [(0, 0, 0)] * 17
        kps[5] = (300, 240, .9); kps[9] = (290, 150, .9)         # left wrist above left shoulder
        out = pose_tensor([((320, 320, 200, 400), .95, kps)])
        dets = detector_with(pose=FakeNet(out)).run(np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(dets[0]["label"], "person")
        self.assertEqual(pose_hints(dets[0]["kps"]), ["left hand raised"])

    def test_no_model_falls_back_gracefully(self):
        d = detector_with()
        self.assertEqual(d.run(np.zeros((120, 160, 3), np.uint8)), [])


class Hints(unittest.TestCase):
    def test_both_hands(self):
        kps = [(0, 0, 0)] * 17
        kps[5] = (100, 200, .9); kps[6] = (150, 200, .9); kps[9] = (95, 120, .9); kps[10] = (155, 120, .9)
        self.assertEqual(pose_hints(kps), ["both hands raised"])

    def test_low_confidence_joints_ignored(self):
        kps = [(0, 0, 0)] * 17
        kps[5] = (100, 200, .9); kps[9] = (95, 120, .05)
        self.assertEqual(pose_hints(kps), [])

    def test_missing_keypoints(self):
        self.assertEqual(pose_hints(None), [])
        self.assertEqual(pose_hints([]), [])


class Voting(unittest.TestCase):
    def test_majority_needed_and_min_votes(self):
        self.assertIsNone(decide_who(["Ali"]))
        self.assertEqual(decide_who(["Ali", "Ali", "?", "Ali"]), "Ali")
        self.assertIsNone(decide_who(["Ali", "Sara", "Omar"]))
        self.assertIsNone(decide_who(["?", "?", "?"]))

    def test_one_wrong_frame_does_not_flip_identity(self):
        self.assertEqual(decide_who(["Ali"] * 9 + ["Sara"]), "Ali")


class Tracking(unittest.TestCase):
    def dets(self, x, label="person"):
        return [{"label": label, "conf": .9, "box": (x, 100, 80, 160)}]

    def test_moving_object_keeps_its_id(self):
        tr = Tracker(); t = 0.0
        for i in range(12):
            tr.update(self.dets(200 + i * 6), t, 480); t += .05
        self.assertEqual(len(tr.tracks), 1)
        self.assertEqual(list(tr.tracks.values())[0].id, 1)

    def test_two_objects_keep_separate_ids(self):
        tr = Tracker(); t = 0.0
        for i in range(8):
            d = [{"label": "person", "conf": .9, "box": (50 + i * 5, 100, 80, 160)},
                 {"label": "person", "conf": .9, "box": (400 - i * 5, 100, 80, 160)}]
            tr.update(d, t, 480); t += .05
        self.assertEqual(len(tr.tracks), 2)

    def test_ids_survive_same_class_objects_crossing_and_detection_order_changes(self):
        tr = Tracker(); t = 0.0
        left_positions = [90, 120, 150, 180, 210, 240]
        right_positions = [310, 280, 250, 220, 190, 160]
        for left, right in zip(left_positions, right_positions):
            # Deliberately reverse detector order after the first frame.
            dets = [{"label": "person", "conf": .95, "box": (left - 10, 80, 20, 40)},
                    {"label": "person", "conf": .95, "box": (right - 10, 80, 20, 40)}]
            if t > 0:
                dets.reverse()
            tr.update(dets, t, 240)
            t += .1
        self.assertAlmostEqual(tr.tracks[1].cx, 240, delta=2)
        self.assertAlmostEqual(tr.tracks[2].cx, 160, delta=2)

    def test_crossing_line_counts_in(self):
        # line at 50% of a 480 px frame = y 240; box centre = y + 80. Walking from above to below = IN.
        tr = Tracker(); tr.line = .5; t = 0.0
        for y in (40, 80, 120, 160, 200):
            tr.update([{"label": "person", "conf": .9, "box": (200, y, 80, 160)}], t, 480); t += .05
        self.assertEqual(tr.cin, 1)

    def test_lost_track_is_reported(self):
        tr = Tracker()
        for i in range(3):                       # a track is only announced after 3 hits
            tr.update(self.dets(200), i * .1, 480)
        tr.update([], 5.0, 480)
        kinds = [e[0] for e in tr.drain()]
        self.assertIn("lost", kinds)


class Palettes(unittest.TestCase):
    def test_every_palette_keeps_shape_and_dtype(self):
        f = (np.random.default_rng(0).random((120, 160, 3)) * 255).astype(np.uint8)
        for p in PALETTES:
            o = palette(f, p)
            self.assertEqual(o.shape, f.shape, p)
            self.assertEqual(o.dtype, np.uint8, p)

    def test_normal_returns_same_frame(self):
        f = np.zeros((4, 4, 3), np.uint8)
        self.assertIs(palette(f, "normal"), f)

    def test_flat_grey_does_not_turn_white_in_uv(self):
        out = palette(np.full((8, 8, 3), 128, np.uint8), "uv")[4, 4]
        self.assertFalse((out == 255).all())

    def test_unknown_palette_is_identity(self):
        f = np.zeros((4, 4, 3), np.uint8)
        self.assertIs(palette(f, "nonsense"), f)


class Geometry(unittest.TestCase):
    def test_iou(self):
        self.assertAlmostEqual(iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertAlmostEqual(iou((0, 0, 10, 10), (20, 20, 5, 5)), 0.0)

    def test_motion_detects_moving_object(self):
        from engine import Motion
        m = Motion()
        for i in range(30):
            f = np.zeros((240, 320, 3), np.uint8)
            cv2.rectangle(f, (20 + i * 6, 80), (80 + i * 6, 180), (255, 255, 255), -1)
            m.update(f)
        self.assertGreater(m.level, 0.5)
        self.assertTrue(len(m.boxes) >= 1)


if __name__ == "__main__":
    unittest.main()
