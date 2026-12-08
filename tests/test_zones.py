"""Alert zones and per-class confidence."""
import time, unittest
import engine
from engine import Core, Tracker, filter_dets, inside_zone


def scene_line(sc):
    """The compact text the assistant shows for the event log."""
    out = [f"PEOPLE {sc['counts'].get('person', 0)}"]
    if sc["zones"]:
        out.append("ZONES " + " ".join(f"{z['name']}={z['count']}" for z in sc["zones"]))
    return " | ".join(out)


def core_with(zones, boxes):
    c = Core.__new__(Core)
    c.trk = Tracker(); c.fsize = (640, 480); c.faces = []; c.zones = zones; c.class_conf = {}

    class M:
        level = 0; mask = None; boxes = []
    c.mot = M()
    now = time.time()
    dets = [{"label": "person", "conf": .9, "box": b} for b in boxes]
    c.trk.update(dets, now - .1, 480); c.trk.update(dets, now, 480)
    return c, now


class Zones(unittest.TestCase):
    DOOR = {"name": "Door", "rect": (0.5, 0.5, 1.0, 1.0)}

    def test_person_inside_zone_is_counted(self):
        c, _ = core_with([self.DOOR], [(400, 300, 60, 150)])
        sc = Core.scene(c)
        self.assertEqual(sc["zones"], [{"name": "Door", "count": 1}])

    def test_entering_logs_one_event_only(self):
        c, now = core_with([self.DOOR], [(10, 10, 60, 150)])
        c.update_zones(now)
        t = list(c.trk.tracks.values())[0]
        t.cx, t.cy = 500, 400; t.seen = now
        c.update_zones(now + .1); c.update_zones(now + .2)
        zone_events = [h for h in c.trk.hist if h[1] == "zone"]
        self.assertEqual(len(zone_events), 1)
        self.assertEqual(zone_events[0][2], "Door")

    def test_zone_event_is_described_in_the_scene(self):
        c, now = core_with([self.DOOR], [(10, 10, 60, 150)])
        t = list(c.trk.tracks.values())[0]; t.cx, t.cy = 500, 400; t.seen = now
        c.update_zones(now)
        sc = Core.scene(c)
        self.assertTrue(any("entered zone Door" in r for r in sc["recent"]))
        self.assertIn("ZONES Door=1", scene_line(sc))

    def test_inside_zone_geometry(self):
        t = type("T", (), {"cx": 320, "cy": 240})()
        self.assertTrue(inside_zone(t, {"rect": (0.0, 0.0, 1.0, 1.0)}, 640, 480))
        self.assertFalse(inside_zone(t, {"rect": (0.0, 0.0, 0.2, 0.2)}, 640, 480))


class ConfidencePerClass(unittest.TestCase):
    def test_per_class_threshold_overrides_global(self):
        dets = [{"label": "person", "conf": .30, "box": (0, 0, 1, 1)},
                {"label": "cup", "conf": .30, "box": (0, 0, 1, 1)}]
        kept = filter_dets(dets, .45, {"person": .25})
        self.assertEqual([d["label"] for d in kept], ["person"])

    def test_global_threshold_applies_to_other_classes(self):
        dets = [{"label": "cup", "conf": .40, "box": (0, 0, 1, 1)}]
        self.assertEqual(filter_dets(dets, .45, {"person": .25}), [])


if __name__ == "__main__":
    unittest.main()
