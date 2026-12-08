"""Builds the whole App in both editions (Easy and Full) with a headless tkinter stand-in and drives its actions."""
import os, sys, json, time, unittest, numpy as np
from tests.helpers import tmpdir, cleanup, scene_with_patch
import tests.fake_tk as fake_tk

fake_tk.install()
import main as M                       # noqa: E402  (imports the fake tkinter)
import engine                          # noqa: E402


class App(unittest.TestCase):
    def build(self, easy):
        self.base = tmpdir()
        self.cfg_path = os.path.join(self.base, "config.json")
        M.BASE = self.base
        M.CFG = self.cfg_path
        M.EASY = easy
        self.app = M.App()
        self.addCleanup(self.close)
        return self.app

    def close(self):
        self.app.core.alive = False
        time.sleep(.05)
        cleanup(self.base)

    def tick_once(self):
        f = scene_with_patch(7)
        tr = engine.Tracker(); now = time.time()
        d = [{"label": "person", "conf": .9, "box": (80, 40, 160, 160), "kps": [(0, 0, 0)] * 17}]
        tr.update(d, now - .1, 240); tr.update(d, now, 240)
        t = list(tr.tracks.values())[0]; t.who = "Ahmed"
        st = {"frame": f, "fid": 1, "tracks": [t],
              "faces": [{"box": (100, 60, 80, 80), "name": "Ahmed", "score": .8}], "events": []}
        self.app.render(f, st, now)

    # ---------------------------------------------------------- full edition
    def test_full_app_builds_with_all_tabs(self):
        app = self.build(easy=False)
        self.assertFalse(hasattr(app, "home"))
        self.assertEqual(app.core.palette, "normal")
        self.assertFalse(hasattr(app, "ai"))            # no model object exists in this version

    def test_full_app_drives_every_control(self):
        app = self.build(easy=False)
        app.set_palette("uv"); self.assertEqual(app.core.palette, "uv")
        app.mode.set("people"); app.on_mode(); self.assertEqual(app.core.mode, "people")
        app.v_names.set(True); app.v_skel.set(True); app.v_alarm.set(True)
        self.tick_once()
        app.update_stats(); app.refresh_people()
        app.thr_sc._val = "0.7"; app.auto_t.set(False); app.thr_mode()
        self.assertAlmostEqual(app.core.face.threshold, 0.7)
        app.auto_t.set(True); app.thr_mode(); self.assertIsNone(app.core.face.threshold)

    def test_command_works_with_no_model(self):
        app = self.build(easy=False)
        app.v_names.set(False)
        app.entry._val = "turn on names"
        app.ask()
        self.assertTrue(app.v_names.get())              # the rule engine applied the command

    def test_question_is_answered_from_the_scene(self):
        app = self.build(easy=False)
        app.ask("how many people?")
        self.assertTrue(isinstance(app.answer, str) and app.answer)

    def test_enroll_without_face_reports_clearly(self):
        app = self.build(easy=False)
        app.core.get_frame = lambda: np.zeros((240, 320, 3), np.uint8)
        app.enroll_frame("Ali", app.core.get_frame())    # no face in a black frame: must not raise
        self.assertNotIn("Ali", app.core.face.people)

    def test_enroll_from_camera_frame(self):
        app = self.build(easy=False)
        app.core.face._faces_raw = lambda fr: [(80, 40, 160, 160, None, 1.0)]
        app.enroll_frame("Ali", scene_with_patch(3))
        self.assertIn("Ali", app.core.face.people)
        app.refresh_people()

    def test_credits_and_close_write_config(self):
        app = self.build(easy=False)
        app.credits()
        app.close()
        self.assertTrue(os.path.exists(self.cfg_path))
        with open(self.cfg_path, encoding="utf-8") as fh:
            cfg = json.load(fh)
        self.assertIn("palette", cfg)
        self.assertNotIn("ai_url", cfg)                  # no model/server settings are stored

    def test_zone_drawn_with_mouse_is_saved_and_logged(self):
        app = self.build(easy=False)
        app.view = (0, 0, 1.0, 0.0, 0.0, 640, 480)
        app.zone_mode.set(True)

        class E:
            pass
        a = E(); a.x, a.y = 64, 48
        b = E(); b.x, b.y = 320, 240
        app.on_click(a); app.on_drag(b); app.on_release(b)
        self.assertEqual(len(app.core.zones), 1)
        x0, y0, x1, y1 = app.core.zones[0]["rect"]
        self.assertAlmostEqual(x0, 0.1); self.assertAlmostEqual(x1, 0.5)
        app.log_event(("zone", "Zone 1", 3))
        app.clear_zones(); self.assertEqual(app.core.zones, [])

    def test_clicks_map_to_full_frame_while_zoomed(self):
        app = self.build(easy=False)
        app.view = (0, 0, 2.0, 160.0, 120.0, 640, 480)
        x, y = app._norm(100, 50)
        self.assertAlmostEqual(x, (160 + 50) / 640)
        self.assertAlmostEqual(y, (120 + 25) / 480)

    def test_tiny_zone_is_ignored(self):
        app = self.build(easy=False)
        app.view = (0, 0, 1.0, 0.0, 0.0, 640, 480); app.zone_mode.set(True)

        class E:
            pass
        a = E(); a.x, a.y = 100, 100
        b = E(); b.x, b.y = 102, 102
        app.on_click(a); app.on_release(b)
        self.assertEqual(app.core.zones, [])

    def test_version_is_fixed_at_1_0_0(self):
        self.assertEqual(M.APP_VERSION, "1.0.0")

    def test_guide_pages_cycle(self):
        app = self.build(easy=False)
        first = app.g_idx
        app.guide_step(1)
        self.assertNotEqual(app.g_idx, first)
        for _ in range(len(M.GUIDE) - 1):
            app.guide_step(1)
        self.assertEqual(app.g_idx, first)               # wraps around

    def test_every_guide_asset_is_named(self):
        for asset, title, body in M.GUIDE:
            self.assertTrue(asset.endswith(".png"))
            self.assertIn(title, M.S["en"])
            self.assertIn(body, M.S["en"])
            self.assertIn(title, M.S["ar"])
            self.assertIn(body, M.S["ar"])

    def test_language_switch_changes_every_label(self):
        app = self.build(easy=False)
        app.lang = "en"; app.apply_lang()
        self.assertIn("Control", M.S["en"]["control"])
        app.toggle_lang()
        self.assertEqual(app.lang, "ar")

    # ------------------------------------------------------------ easy edition
    def test_easy_app_builds_home_screen(self):
        app = self.build(easy=True)
        self.assertTrue(hasattr(app, "home"))
        self.assertTrue(hasattr(app, "hm_status"))

    def test_easy_buttons_drive_the_same_engine(self):
        app = self.build(easy=True)
        app.set_mode("game"); self.assertEqual(app.core.mode, "game")
        app.set_palette_easy("infrared"); self.assertEqual(app.core.palette, "infrared")
        self.assertEqual(app.pal_cb.current(), engine.PALETTES.index("infrared"))
        app.set_mode("all")

    def test_easy_save_my_face(self):
        app = self.build(easy=True)
        app.hm_name._val = "Mona"
        app.core.get_frame = lambda: np.zeros((240, 320, 3), np.uint8)
        app.easy_enroll()                                  # black frame: no face, must explain, not crash
        self.assertTrue(app.hm_answer is not None)

    def test_easy_ask_and_answer_shows_on_home(self):
        app = self.build(easy=True)
        app.hm_ask_e._val = "show only cups"
        app.easy_ask()
        self.assertEqual(app.cb.current(), engine.EN_NAMES.index("cup") + 1)

    def test_easy_ptz_toggle_switches_the_engine(self):
        app = self.build(easy=True)
        app.v_ptz.set(True); app.on_ptz()
        self.assertTrue(app.core.ptz.enabled)
        self.assertTrue(app.cfg["ptz"])
        app.v_ptz.set(False); app.on_ptz()
        self.assertFalse(app.core.ptz.enabled)

    def test_bad_phone_address_is_refused_on_screen(self):
        app = self.build(easy=True)
        app.phone_v.set("8.8.8.8")
        app.connect_phone()
        self.assertEqual(app.core.source_status, "offline")

    def test_easy_tick_runs_without_errors(self):
        app = self.build(easy=True)
        app.tick()


if __name__ == "__main__":
    unittest.main()
