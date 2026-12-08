import math, unittest
from ptz import VirtualPTZ, ActivityHeat, MAX_ZOOM


CLOCK = {"t": 0.0}          # one continuous clock for the whole test, so 'idle' and 'dwell' mean what they say


def run(p, seconds, fps=20, at=None):
    """Simulates `seconds` of time. `at` is an (nx, ny) activity point fed every frame, or None."""
    dt = 1 / fps; trail = []
    for _ in range(int(seconds * fps)):
        if at is not None:
            p.heat.add(*at, w=2.0)
        p.update(CLOCK["t"], dt)
        trail.append((p.cx, p.cy, p.state))
        CLOCK["t"] += dt
    return trail


class Safety(unittest.TestCase):
    def test_disabled_never_moves(self):
        p = VirtualPTZ(); trail = run(p, 3, at=(.1, .1))
        self.assertTrue(all(c == (.5, .5, "full") for c in [(x, y, s) for x, y, s in trail]))

    def test_no_activity_stays_full_view(self):
        p = VirtualPTZ(); p.enabled = True
        trail = run(p, 3)
        self.assertEqual(trail[-1][:2], (.5, .5))
        self.assertEqual(p.view(), (0.25, 0.25, 0.75, 0.75))

    def test_moves_towards_activity_without_overshoot(self):
        p = VirtualPTZ(); p.enabled = True
        trail = run(p, 6, at=(.1, .15))
        xs = [t[0] for t in trail]
        self.assertLess(xs[-1], .5)
        self.assertGreaterEqual(xs[-1], .1 - 1e-6)                # never past the target
        self.assertTrue(all(xs[i + 1] <= xs[i] + 1e-9 for i in range(len(xs) - 1)))   # monotone

    def test_speed_limit_is_respected(self):
        p = VirtualPTZ(max_speed=.45); p.enabled = True
        trail = run(p, 4, fps=20, at=(.05, .05))
        steps = [math.hypot(trail[i + 1][0] - trail[i][0], trail[i + 1][1] - trail[i][1]) for i in range(len(trail) - 1)]
        self.assertLessEqual(max(steps), .45 / 20 + 1e-9)

    def test_dead_band_prevents_jitter(self):
        p = VirtualPTZ(deadband=.12); p.enabled = True
        run(p, 5, at=(.5, .5))                                    # settle at the centre
        before = (p.cx, p.cy)
        import random
        random.seed(1)
        for i in range(200):                                       # tiny wobble inside the dead band
            p.heat.add(.5 + random.uniform(-.03, .03), .5 + random.uniform(-.03, .03), w=2.0)
            p.update(i * .05, .05)
        self.assertLess(math.hypot(p.cx - before[0], p.cy - before[1]), .02)

    def test_dwell_prevents_reacting_to_a_glance(self):
        p = VirtualPTZ(dwell=1.0); p.enabled = True
        p.heat.add(.1, .1, w=2.0); p.update(CLOCK["t"], .05)        # one frame of movement, then nothing
        run(p, 3, at=None)
        self.assertEqual((round(p.cx, 3), round(p.cy, 3)), (.5, .5))

    def test_returns_to_full_view_when_idle(self):
        p = VirtualPTZ(idle_return=2.0); p.enabled = True
        CLOCK["t"] = 0.0
        run(p, 4, at=(.9, .9))
        self.assertGreater(p.cx, .6)
        run(p, 8, at=None)
        self.assertAlmostEqual(p.cx, .5, places=2)

    def test_window_stays_inside_the_frame_at_every_corner(self):
        for target in [(0, 0), (1, 1), (0, 1), (1, 0)]:
            p = VirtualPTZ(zoom=3.0); p.enabled = True
            run(p, 6, at=target)
            x0, y0, x1, y1 = p.view()
            self.assertTrue(0 <= x0 and x1 <= 1 + 1e-9 and 0 <= y0 and y1 <= 1 + 1e-9, target)

    def test_zoom_is_capped(self):
        self.assertEqual(VirtualPTZ(zoom=10).zoom, MAX_ZOOM)
        self.assertEqual(VirtualPTZ(zoom=0.2).zoom, 1.0)

    def test_heat_fades(self):
        h = ActivityHeat()
        h.add(.5, .5, 10)
        for _ in range(200):
            h.tick()
        self.assertIsNone(h.peak(1.2))


if __name__ == "__main__":
    unittest.main()


class EngineIntegration(unittest.TestCase):
    """The detector thread's view of activity: a walking person pulls the window towards them."""
    def make_core(self):
        import engine
        from engine import Core, Tracker
        c = Core.__new__(Core)
        c.trk = Tracker(); c.fsize = (640, 480); c.faces = []; c.mot = type("M", (), {"boxes": [], "mask": None, "level": 0})()
        c.ptz = VirtualPTZ(); c.ptz.enabled = True; c._feed_t = 0.0
        return c

    def test_walking_person_pulls_the_window(self):
        import time
        c = self.make_core()
        now = time.time()
        for i in range(60):                           # a person walking left-to-right in the top-left area
            x = 20 + i * 2
            d = [{"label": "person", "conf": .9, "box": (x, 40, 60, 150)}]
            c.trk.update(d, now + i * .05, 480)
            c.trk.tracks[1].speed = 1.0               # marked as moving (the detector computes this from motion)
            c._feed_ptz(now + i * .05)
            c.ptz.update(now + i * .05, .05)
        self.assertLess(c.ptz.cx, .5)
        self.assertLess(c.ptz.cy, .5)

    def test_health_reports_every_field(self):
        import engine
        c = self.make_core()
        c.fps = 25.0; c.dfps = 12.0; c.latency_ms = 80.0; c.infer_ms = 40.0; c.source_status = "live"
        c.src_kind = "camera"; c.errors = 0; c.det = type("D", (), {"accel": "CPU"})()
        h = engine.Core.health(c)
        for k in ("fps", "det_fps", "latency_ms", "infer_ms", "source", "source_kind", "errors", "accel", "ptz"):
            self.assertIn(k, h)
        self.assertEqual(h["ptz"], "full")
