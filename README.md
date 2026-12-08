# EYE Vision Studio 1.0.0

A Python/Tkinter desktop application for local camera vision: people and object detection, motion tracking, zones, line counting, face recognition, and a rules-based assistant. This is a **desktop application, not a hosted browser demo**; the portfolio should link to this repository and its releases.

Image analysis runs on the device. No cloud account or model download is required. A phone camera can optionally connect over the local network or USB/ADB. Optional models are not bundled; see [`models/README.txt`](models/README.txt) and observe their individual licenses.

[العربية: دليل التشغيل والتفاصيل](README_AR.md) · [Releases](https://github.com/M11-Developer/Eye-Vision/releases) · [Portfolio](https://m-eleven.vercel.app/)

## Features

- Camera and video input with local processing.
- Built-in HOG person detection; optional local YOLO ONNX models for broader object detection.
- Object tracking, motion cues, zones, line-crossing counts, and optional pose/face features.
- Optional YuNet/SFace and ONNX Runtime integrations; the app remains usable without model files.
- Arabic/English rule-based assistant; no generative AI service or cloud processing.

## Run

Requires Python 3.9+ and Tkinter (usually included with desktop Python distributions).

- **Windows:** run `run.bat`.
- **Linux/macOS:** run `./run.sh`.
- Or install dependencies with `python -m pip install -r requirements.txt`, then run `python main.py`.

Dependencies: `opencv-python-headless` and `numpy`. Tkinter provides the UI; headless OpenCV avoids requiring OpenCV's separate GUI/GL libraries. On Linux, make sure your Python installation includes Tkinter.

## Development checks

```sh
python run_tests.py
python doctor.py
python bench.py
```

The test suite includes camera/video integration checks and may log warnings when the environment has no physical camera. Performance results depend on your hardware and models.

## Ownership and license

**Author:** M-Eleven / Mohamed El-Sayed Abdelfatah<br>
**Email:** [ma7292537@gmail.com](mailto:ma7292537@gmail.com)<br>
[GitHub](https://github.com/M11-Developer) · [YouTube](https://www.youtube.com/@M11-Dev) · [TikTok](https://www.tiktok.com/@m11_dev) · [Portfolio](https://m-eleven.vercel.app/)

Licensed under the Apache License 2.0. Keep applicable copyright and license notices when redistributing. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Third-party libraries and optional model files retain their own licenses.
