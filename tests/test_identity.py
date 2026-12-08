import os, unittest, numpy as np, cv2
from tests.helpers import tmpdir, cleanup, scene_with_patch, texture, FakeRecognizer
import identity
from identity import FaceEngine, lbp_embed, clean_name, MIN_FACE_PX


class LBPBackend(unittest.TestCase):
    def setUp(self):
        self.base = tmpdir(); self.fe = FaceEngine("/no/models", self.base)
        self.fe._faces_raw = lambda fr: [(80, 40, 160, 160, None)]     # stub the detector: face is at a known box

    def tearDown(self):
        cleanup(self.base)

    def test_backend_is_lbp_without_models(self):
        self.assertEqual(self.fe.backend, "lbp")

    def test_lbp_embedding_is_unit_length_and_fixed_size(self):
        e = lbp_embed(cv2.cvtColor(texture(1), cv2.COLOR_BGR2GRAY))
        self.assertEqual(e.shape, (16 * 256,))
        self.assertAlmostEqual(float(np.linalg.norm(e)), 1.0, places=4)

    def test_enroll_stores_original_and_mirror(self):
        self.assertEqual(self.fe.enroll("Ahmed", scene_with_patch(10)), 2)
        self.assertTrue(os.path.exists(os.path.join(self.base, "profiles", "Ahmed.json")))
        self.assertTrue(os.path.exists(self.fe.thumb_path("Ahmed")))

    def test_identify_returns_scores_in_range_and_never_crashes(self):
        self.fe.enroll("Ahmed", scene_with_patch(10))
        out = self.fe.identify(scene_with_patch(10, noise=6))
        self.assertEqual(len(out), 1)
        self.assertTrue(0.0 <= out[0]["score"] <= 1.0)

    def test_same_face_is_recognised_when_threshold_is_relaxed(self):
        # honest note: the built-in LBP fallback is approximate; with its default threshold it may not match.
        self.fe.enroll("Ahmed", scene_with_patch(10))
        self.fe.threshold = 0.5
        out = self.fe.identify(scene_with_patch(10, noise=6))
        self.assertEqual(out[0]["name"], "Ahmed")

    def test_reload_from_disk(self):
        self.fe.enroll("Sara", scene_with_patch(20))
        again = FaceEngine("/no/models", self.base)
        self.assertEqual([p[0] for p in again.people_list()], ["Sara"])

    def test_delete_removes_files(self):
        self.fe.enroll("Sara", scene_with_patch(20))
        self.fe.delete("Sara")
        self.assertEqual(self.fe.people_list(), [])
        self.assertFalse(os.path.exists(self.fe.thumb_path("Sara")))

    def test_empty_name_rejected(self):
        with self.assertRaises(ValueError):
            self.fe.enroll("   ", scene_with_patch(10))

    def test_no_face_rejected(self):
        self.fe._faces_raw = lambda fr: []
        with self.assertRaises(ValueError):
            self.fe.enroll("Ali", scene_with_patch(10))

    def test_clean_name_strips_unsafe_characters(self):
        self.assertEqual(clean_name('  a/b:c*?"<>|  '), "abc")
        self.assertEqual(len(clean_name("x" * 100)), 32)
        self.assertEqual(clean_name("أحمد"), "أحمد")


def _row(score):
    r = np.zeros(15, np.float32); r[14] = score
    return r


class SFaceBackend(unittest.TestCase):
    """Uses a fake 128-d recogniser, so the gallery and matching logic is tested without the real ONNX model."""
    def setUp(self):
        self.base = tmpdir()
        self.fe = FaceEngine("/no/models", self.base)
        self.fe.backend = "sface"
        self.vecs = {}
        self.fe.yunet = object()        # enables the sface branch of embed()
        self.fe.sface = FakeRecognizer(self.vecs)
        self.fe._faces_raw = lambda fr: [(80, 40, 160, 160, _row(0.95))]   # YuNet row: score at index 14
        self.rng = np.random.default_rng(0)

    def tearDown(self):
        cleanup(self.base)

    def vec(self, seed):
        return np.random.default_rng(seed).normal(size=128).astype(np.float32)

    def bind(self, frame_seed, vector):
        key = int(scene_with_patch(frame_seed).mean() * 1000) % 1000
        self.vecs[key] = vector

    def test_enrolled_vectors_are_128d_and_mirror_is_same_type(self):
        self.bind(1, self.vec(1))
        self.fe.enroll("Ali", scene_with_patch(1))
        self.assertEqual(self.fe._gallery()["Ali"].shape, (2, 128))   # regression: mirror used to be 4096-d

    def test_recognises_enrolled_person_and_rejects_stranger(self):
        self.bind(1, self.vec(1)); self.bind(2, self.vec(2)); self.bind(3, self.vec(3))
        self.fe.enroll("Ali", scene_with_patch(1))
        self.assertEqual(self.fe.identify(scene_with_patch(1))[0]["name"], "Ali")
        self.assertIsNone(self.fe.identify(scene_with_patch(3))[0]["name"])

    def test_margin_blocks_look_alikes(self):
        base = self.vec(5)
        near = base + self.rng.normal(scale=0.001, size=128).astype(np.float32)
        self.bind(1, base); self.bind(2, near)
        self.fe.enroll("Ali", scene_with_patch(1))
        self.fe.enroll("Omar", scene_with_patch(2))
        out = self.fe.identify(scene_with_patch(1))[0]
        self.assertIsNone(out["name"], "two almost identical people must not be guessed")

    def test_small_faces_are_not_recognised(self):
        self.bind(1, self.vec(1))
        self.fe.enroll("Ali", scene_with_patch(1))
        self.fe._faces_raw = lambda fr: [(10, 10, MIN_FACE_PX - 5, MIN_FACE_PX - 5, _row(0.95))]
        self.assertIsNone(self.fe.identify(scene_with_patch(1))[0]["name"])

    def test_profiles_from_other_backend_are_ignored_not_mixed(self):
        self.fe.people["Old"] = {"backend": "lbp", "emb": [np.ones(4096, np.float32) / 64]}
        self.fe._gal = None
        self.assertNotIn("Old", self.fe._gallery())
        self.bind(1, self.vec(1))
        self.fe.enroll("Ali", scene_with_patch(1))            # must not crash on the mixed profile
        self.assertIn("Ali", self.fe._gallery())


    def test_low_quality_faces_are_skipped(self):
        self.bind(1, self.vec(1))
        self.fe.enroll("Ali", scene_with_patch(1))
        self.fe._faces_raw = lambda fr: [(80, 40, 160, 160, _row(0.3))]
        self.assertIsNone(self.fe.identify(scene_with_patch(1))[0]["name"])


if __name__ == "__main__":
    unittest.main()
