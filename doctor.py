"""Health check:  py -3.11 doctor.py   (Linux/macOS: python3 doctor.py)

Prints one line per check and writes doctor_report.txt next to the program.
This report is the first thing to send when something does not work.
"""
import os, sys, platform, time
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)


def run():
    rows = []
    rows.append(("Python", sys.version_info >= (3, 9), f"{platform.python_version()} | {sys.executable}"))
    rows.append(("System", True, f"{platform.system()} {platform.release()} ({platform.machine()})"))
    try:
        import cv2
        rows.append(("OpenCV", True, cv2.__version__))
    except Exception as exc:
        rows.append(("OpenCV", False, str(exc)))
        cv2 = None
    try:
        import numpy as np
        rows.append(("NumPy", True, np.__version__))
    except Exception as exc:
        rows.append(("NumPy", False, str(exc)))
        np = None
    try:
        import onnxruntime as ort
        rows.append(("ONNX Runtime", True, f"{ort.__version__} (faster detector backend)"))
    except Exception:
        rows.append(("ONNX Runtime", True, "not installed - optional, OpenCV DNN is used"))
    models = os.path.join(BASE, "models")
    onnx = sorted(f for f in os.listdir(models) if f.lower().endswith(".onnx")) if os.path.isdir(models) else []
    rows.append(("Vision models", True, ", ".join(onnx) if onnx else "none (built-in detectors will be used)"))
    if cv2 is not None:
        try:
            import engine, identity
            det = engine.Detector(models)
            rows.append(("Detector", True, f"{det.model_name or 'built-in HOG'} · backend {det.backend} · accel {det.accel} · input {det.size}"))
            fe = identity.FaceEngine(models, BASE)
            rows.append(("Face engine", True, f"{fe.backend} · {len(fe.people)} enrolled"))
            t0 = time.perf_counter()
            cap = engine.Core._make_capture(0, "camera")
            dt = (time.perf_counter() - t0) * 1000
            if cap is not None and cap.isOpened():
                ok, frame = cap.read()
                cap.release()
                rows.append(("Camera 0", bool(ok), f"{frame.shape[1]}x{frame.shape[0]} in {dt:.0f} ms" if ok else "opened but read failed"))
            else:
                rows.append(("Camera 0", False, "not available (you can still press V to open a video file)"))
        except Exception as exc:
            rows.append(("Engine", False, f"{exc}"))
    try:
        probe = os.path.join(BASE, ".write_test")
        with open(probe, "w", encoding="utf-8") as fh:
            fh.write("ok")
        os.remove(probe)
        rows.append(("Write access", True, BASE))
    except Exception as exc:
        rows.append(("Write access", False, str(exc)))
    rows.append(("Threads", True, f"{os.cpu_count()} CPU cores available"))
    try:
        import brain
        t0 = time.perf_counter()
        for _ in range(1000):
            brain.answer("كام شخص؟", {"counts": {"person": 2}}, "ar")
        rows.append(("Assistant", True, f"{(time.perf_counter() - t0):.3f} ms per answer, no model needed"))
    except Exception as exc:
        rows.append(("Assistant", False, str(exc)))

    lines = ["EYE Vision Studio - doctor report", "=" * 40, ""]
    for name, ok, detail in rows:
        lines.append(f"[{'OK' if ok else '--'}] {name}: {detail}")
    passed = sum(1 for r in rows if r[1])
    lines += ["", f"{passed}/{len(rows)} checks passed"]
    text = "\n".join(lines)
    out = os.path.join(BASE, "doctor_report.txt")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)
    print(f"\nReport saved to {out}")
    return rows


if __name__ == "__main__":
    run()
