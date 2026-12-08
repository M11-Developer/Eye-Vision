"""Shared helpers: synthetic images, temp folders, fake face models."""
import os, sys, tempfile, shutil
import numpy as np, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def tmpdir():
    return tempfile.mkdtemp(prefix="eye_test_")


def texture(seed, size=160):
    r = np.random.default_rng(seed)
    g = cv2.GaussianBlur(r.integers(0, 255, (size, size), dtype=np.uint8), (0, 0), 3)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def scene_with_patch(seed, noise=0, frame=(240, 320)):
    """A frame with one textured 'face' patch at a known place."""
    fr = np.full((frame[0], frame[1], 3), 60, np.uint8)
    col = texture(seed)
    if noise:
        col = np.clip(col.astype(int) + np.random.default_rng(seed + 99).integers(-noise, noise, col.shape), 0, 255).astype(np.uint8)
    fr[40:200, 80:240] = col
    return fr


class FakeRecognizer:
    """Stands in for cv2.FaceRecognizerSF: feature = a deterministic 128-d vector from the crop."""
    def __init__(self, table):
        self.table = table          # seed-key -> vector

    def alignCrop(self, frame, row):
        return frame

    def feature(self, crop):
        key = int(crop.mean() * 1000) % 1000
        return self.table.get(key, np.ones(128, np.float32)).reshape(1, 128)


def cleanup(path):
    shutil.rmtree(path, ignore_errors=True)
