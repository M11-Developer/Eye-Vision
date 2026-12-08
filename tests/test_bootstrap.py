"""The launcher: Python version check, dependency check, and no model download anywhere."""
import sys, unittest
import bootstrap


class Python(unittest.TestCase):
    def test_current_interpreter_passes(self):
        bootstrap.check_python()          # must not raise on any supported Python

    def test_description_mentions_the_interpreter(self):
        self.assertIn("Python", bootstrap.python_description())
        self.assertIn(sys.executable, bootstrap.python_description())

    def test_old_python_is_rejected(self):
        old = bootstrap.MIN_PYTHON
        try:
            bootstrap.MIN_PYTHON = (99, 0)
            with self.assertRaises(RuntimeError):
                bootstrap.check_python()
        finally:
            bootstrap.MIN_PYTHON = old


class Dependencies(unittest.TestCase):
    def test_runtime_packages_are_importable(self):
        self.assertEqual(bootstrap.missing_packages(), [])

    def test_install_only_finishes_without_starting_the_app(self):
        self.assertEqual(bootstrap.main(["--install-only"]), 0)


class NoModelDownload(unittest.TestCase):
    def test_bootstrap_does_not_reference_a_model_or_a_server(self):
        source = open(bootstrap.__file__, encoding="utf-8").read()
        for banned in ("urllib", "http.client", "socket", "download_file", "requests"):
            self.assertNotIn(banned, source)


if __name__ == "__main__":
    unittest.main()
