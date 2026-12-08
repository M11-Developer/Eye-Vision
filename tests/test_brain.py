"""The built-in assistant: rules only, no model, deterministic answers in Arabic and English."""
import time, unittest
import brain


def scene(**kw):
    base = {"counts": {"person": 2}, "objects": [
                {"id": 1, "label": "person", "who": "Ahmed", "zone": "top-left", "cx": 100, "cy": 80,
                 "w": 60, "h": 150, "pw": 9, "ph": 31, "size": "medium", "conf": 92, "age": 3.2,
                 "dir": "moving-right", "pose": [], "moving": True},
                {"id": 2, "label": "person", "who": None, "zone": "center", "cx": 320, "cy": 240,
                 "w": 70, "h": 160, "pw": 11, "ph": 33, "size": "medium", "conf": 88, "age": 1.0,
                 "dir": "still", "pose": [], "moving": False},
                {"id": 3, "label": "cup", "who": None, "zone": "bottom-right", "cx": 500, "cy": 400,
                 "w": 40, "h": 40, "pw": 6, "ph": 8, "size": "small", "conf": 71, "age": 5.0,
                 "dir": "still", "pose": [], "moving": False}],
            "items": [], "moving": ["person #1"], "motion": 4.2, "motion_zone": "top-left",
            "in": 3, "out": 1, "faces": 2, "names": ["Ahmed"], "unknown": 1, "frame": [640, 480],
            "face_list": [], "relations": [], "recent": ["person #1 entered zone Door 2 s ago"], "zones": []}
    base.update(kw)
    return base


class Answers(unittest.TestCase):
    def test_count_in_arabic(self):
        text, _ = brain.answer("كام شخص؟", scene(), "ar")
        self.assertIn("2", text)

    def test_count_with_names_and_unknowns(self):
        text, _ = brain.answer("how many people", scene(), "en")
        self.assertIn("Ahmed", text)
        self.assertIn("unrecognised", text)

    def test_who_is_present(self):
        text, _ = brain.answer("مين موجود؟", scene(), "ar")
        self.assertIn("Ahmed", text)

    def test_where_in_arabic_uses_the_zone_name(self):
        text, _ = brain.answer("فين الكوب", scene(), "ar")
        self.assertIn("كوب", text)

    def test_where_in_english(self):
        text, _ = brain.answer("where is the cup", scene(), "en")
        self.assertIn("bottom right", text)

    def test_missing_object_is_reported_not_invented(self):
        text, _ = brain.answer("where is the bicycle", scene(), "en")
        self.assertIn("do not see", text)

    def test_moving_objects(self):
        text, _ = brain.answer("what is moving?", scene(), "en")
        self.assertIn("person #1", text)
        text, _ = brain.answer("إيه اللي بيتحرك", scene(), "ar")
        self.assertIn("person #1", text)

    def test_motion_zone(self):
        text, _ = brain.answer("فين الحركة؟", scene(), "ar")
        self.assertIn("فوق شمال", text)

    def test_unknown_people(self):
        text, _ = brain.answer("في حد غريب؟", scene(), "ar")
        self.assertIn("1", text)
        text, _ = brain.answer("any unknown?", scene(unknown=0), "en")
        self.assertIn("No", text)

    def test_line_counts(self):
        text, _ = brain.answer("كام واحد عدى؟", scene(), "ar")
        self.assertIn("3", text); self.assertIn("1", text)

    def test_describe_is_never_empty(self):
        for lang in ("ar", "en"):
            text, _ = brain.answer("describe", scene(), lang)
            self.assertTrue(len(text) > 10)
            text, _ = brain.answer("صف المشهد", scene(counts={}, objects=[], moving=[], faces=0, names=[], unknown=0), lang)
            self.assertTrue(len(text) > 5)

    def test_help_lists_the_available_questions(self):
        text, _ = brain.answer("help", {}, "en")
        self.assertIn("how many people", text)

    def test_empty_scene_does_not_crash(self):
        text, _ = brain.answer("anything at all", {}, "en")
        self.assertTrue(isinstance(text, str))


class Commands(unittest.TestCase):
    def act(self, q, lang="en"):
        return brain.answer(q, scene(), lang)[1]

    def test_mode_commands(self):
        self.assertEqual(self.act("show people only"), {"mode": "people"})
        self.assertEqual(self.act("اعرض الأشخاص بس"), {"mode": "people"})
        self.assertEqual(self.act("اعرض الأجسام"), {"mode": "objects"})

    def test_palette_commands(self):
        self.assertEqual(self.act("infrared"), {"palette": "infrared"})
        self.assertEqual(self.act("شغل الفلتر تحت الحمراء"), {"palette": "infrared"})
        self.assertEqual(self.act("وضع ليلي"), {"palette": "night"})

    def test_switch_commands(self):
        self.assertTrue(self.act("شغّل الإنذار")["alarm"])
        self.assertFalse(self.act("اقفل الإنذار")["alarm"])
        self.assertTrue(self.act("show the trails")["trails"])

    def test_focus_command_understands_arabic_objects(self):
        self.assertEqual(self.act("ركّز على كوب")["focus"], "cup")
        self.assertEqual(self.act("focus on cell phone")["focus"], "cell phone")

    def test_record_and_snapshot(self):
        self.assertTrue(self.act("سجّل الفيديو")["record"])
        self.assertTrue(self.act("خد لقطة")["snapshot"])

    def test_enroll_command_takes_the_name(self):
        self.assertEqual(self.act("سجّل الوش ده باسم أحمد")["enroll"], "أحمد")
        self.assertEqual(self.act("remember this face as Mona")["enroll"], "Mona")

    def test_language_and_speed_commands(self):
        self.assertEqual(self.act("english")["lang"], "en")
        self.assertEqual(self.act("سريع")["speed"], "fast")

    def test_control_switch_off_disables_actions_but_still_answers(self):
        text, act = brain.answer("شغّل الإنذار", scene(), "ar", control=False)
        self.assertEqual(act, {})
        self.assertTrue(text)

    def test_answer_is_fast_and_deterministic(self):
        sc = scene()
        t0 = time.perf_counter()
        for _ in range(300):
            brain.answer("صف المشهد", sc, "ar")
        ms = (time.perf_counter() - t0) / 300 * 1000
        self.assertLess(ms, 5.0)
        self.assertEqual(brain.answer("كام شخص؟", sc, "ar"), brain.answer("كام شخص؟", sc, "ar"))


class Narration(unittest.TestCase):
    def test_caption_mentions_people(self):
        self.assertIn("2", brain.narrate(scene(), "ar"))
        self.assertIn("people", brain.narrate(scene(), "en"))

    def test_empty_caption(self):
        self.assertIn("empty", brain.narrate({}, "en"))


if __name__ == "__main__":
    unittest.main()
