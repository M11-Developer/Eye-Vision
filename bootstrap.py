"""EYE Vision Studio bootstrap.

Run it with the same interpreter that should own the dependencies:
    py -3.11 bootstrap.py
That way pip and the app can never end up on two different Python installations.

What it does
  1. checks the Python version;
  2. installs the two runtime packages (opencv-python-headless, numpy) with THIS interpreter if they are missing;
  3. starts main.py with the same interpreter.
There is nothing to download or connect to: the program has no model file and no server.
"""
from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
REQUIREMENTS = BASE / "requirements.txt"
MIN_PYTHON = (3, 9)
PACKAGES = (("cv2", "opencv-python-headless"), ("numpy", "numpy"))


def python_description() -> str:
    return f"Python {sys.version.split()[0]} | {sys.executable}"


def check_python() -> None:
    if sys.version_info < MIN_PYTHON:
        raise RuntimeError(f"EYE needs Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer. "
                           f"The selected interpreter is {python_description()}")


def missing_packages() -> list[str]:
    missing = []
    for module, package in PACKAGES:
        try:
            importlib.import_module(module)
        except Exception:
            missing.append(package)
    return missing


def ensure_dependencies() -> bool:
    missing = missing_packages()
    if not missing:
        import cv2
        import numpy
        print(f"Runtime ready: {python_description()}")
        print(f"OpenCV {cv2.__version__} | NumPy {numpy.__version__}")
        return True

    print(f"Python was found: {python_description()}")
    print("Missing runtime packages: " + ", ".join(missing))
    pip_check = subprocess.run([sys.executable, "-m", "pip", "--version"], cwd=str(BASE),
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               encoding="utf-8", errors="replace")
    if pip_check.returncode:
        print("pip is not available; trying Python's built-in ensurepip...")
        if subprocess.run([sys.executable, "-m", "ensurepip", "--upgrade"], cwd=str(BASE)).returncode:
            raise RuntimeError("Python is installed, but pip could not be enabled for this interpreter. "
                               "Do not reinstall Python yet; read the message above.")
    print("Installing requirements for this interpreter...")
    if subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                       "-r", str(REQUIREMENTS)], cwd=str(BASE)).returncode:
        raise RuntimeError("Python was detected correctly, but package installation failed. "
                           "Check the pip/network/permission error above; reinstalling Python is not the fix.")
    still = missing_packages()
    if still:
        raise RuntimeError("Installation finished, but these packages still cannot be imported: " + ", ".join(still))
    import cv2
    import numpy
    print(f"Dependencies ready: OpenCV {cv2.__version__} | NumPy {numpy.__version__}")
    return True


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        check_python()
        ensure_dependencies()
    except RuntimeError as exc:
        print(f"\n[EYE] {exc}\n", file=sys.stderr)
        return 1
    if "--install-only" in argv:
        print("Dependencies are ready. Nothing else to do.")
        return 0
    args = [sys.executable, str(BASE / "main.py")] + argv
    print("Starting EYE Vision Studio (offline: nothing to download)...")
    try:
        return subprocess.call(args, cwd=str(BASE))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
