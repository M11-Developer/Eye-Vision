"""Tools around the app: the doctor report, the speed report and the crash log."""
import os, unittest
from tests.helpers import tmpdir, cleanup
import eye_log, doctor, bench


class Doctor(unittest.TestCase):
    def test_report_lists_the_runtime_and_the_engine(self):
        rows = doctor.run()
        names = [r[0] for r in rows]
        for needed in ("Python", "OpenCV", "NumPy", "Detector", "Face engine", "Assistant"):
            self.assertIn(needed, names)
        self.assertTrue(all(isinstance(r[1], bool) for r in rows))

    def test_report_file_is_written(self):
        doctor.run()
        path = os.path.join(os.path.dirname(os.path.abspath(doctor.__file__)), "doctor_report.txt")
        self.assertTrue(os.path.exists(path))
        with open(path, encoding="utf-8") as fh:
            self.assertIn("checks passed", fh.read())


class Bench(unittest.TestCase):
    def test_bench_helpers_run_without_a_model(self):
        c = bench.crowded_core(5)
        sc = __import__("engine").Core.scene(c)
        self.assertEqual(sc["counts"].get("person"), 5)

    def test_timeit_returns_milliseconds(self):
        self.assertGreater(bench.timeit(lambda: None, 10), 0.0)


class Logging(unittest.TestCase):
    def test_setup_creates_log_file(self):
        base = tmpdir()
        try:
            path = eye_log.setup(base)
            eye_log.LOG.info("hello from test")
            for h in eye_log.LOG.handlers:
                h.flush()
            self.assertTrue(os.path.exists(path))
            with open(path, encoding="utf-8") as fh:
                self.assertIn("hello from test", fh.read())
        finally:
            cleanup(base)


if __name__ == "__main__":
    unittest.main()
