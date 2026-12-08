import json, os, unittest
from tests.helpers import tmpdir, cleanup
import eye_config as C


class Validation(unittest.TestCase):
    def test_bad_values_are_replaced_by_defaults(self):
        out = C.clean({"conf": "banana", "camera": 99, "palette": "rainbow", "speed": "turbo", "ptz": "yes"})
        self.assertEqual(out["conf"], C.DEFAULTS["conf"])
        self.assertEqual(out["camera"], 4)                       # clamped to the valid range
        self.assertEqual(out["palette"], "normal")
        self.assertEqual(out["speed"], "balanced")
        self.assertFalse(out["ptz"])                             # not a real boolean: default

    def test_numbers_are_clamped(self):
        self.assertEqual(C.clean({"conf": 5})["conf"], .9)
        self.assertEqual(C.clean({"conf": -1})["conf"], .2)

    def test_tiny_face_threshold_means_automatic(self):
        self.assertEqual(C.clean({"face_t": .05})["face_t"], 0)

    def test_non_dict_gives_defaults(self):
        self.assertEqual(C.clean(["nope"]), C.DEFAULTS)

    def test_long_text_is_cut(self):
        self.assertEqual(len(C.clean({"developer": "x" * 900})["developer"]), 500)


class Files(unittest.TestCase):
    def setUp(self):
        self.d = tmpdir(); self.p = os.path.join(self.d, "config.json")

    def tearDown(self):
        cleanup(self.d)

    def test_damaged_file_loads_defaults(self):
        with open(self.p, "w") as fh:
            fh.write("{not json")
        self.assertEqual(C.load(self.p), C.DEFAULTS)

    def test_missing_file_loads_defaults(self):
        self.assertEqual(C.load(os.path.join(self.d, "none.json")), C.DEFAULTS)

    def test_save_then_load_round_trip_leaves_no_temp_file(self):
        cfg = dict(C.DEFAULTS, palette="uv", speed="fast")
        C.save(self.p, cfg)
        self.assertEqual(C.load(self.p)["palette"], "uv")
        self.assertFalse(os.path.exists(self.p + ".tmp"))


if __name__ == "__main__":
    unittest.main()
