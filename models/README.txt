MODELS FOLDER - everything here is OPTIONAL.
The app runs with no file in this folder at all (built-in HOG + Haar detectors).
Nothing here is a language model: no chat model file, no download, no internet.

1) OBJECTS (YOLO, 80 COCO classes) - one file, e.g. yolov8n.onnx
     py -3.11 -m pip install ultralytics
     yolo export model=yolov8n.pt format=onnx imgsz=640 opset=12
   Supported exports: YOLOv5, YOLOv8, YOLO11, segmentation, and YOLOv10/v11 end-to-end.
   With no file: people are found by OpenCV's HOG detector, faces by Haar cascades.

2) BODY POINTS (17 joints, skeleton + raised hands) - yolov8n-pose.onnx
     yolo export model=yolov8n-pose.pt format=onnx imgsz=640 opset=12
   The file name must contain "pose".

3) FACE RECOGNITION (accurate names) - both files from the OpenCV Zoo:
     face_detection_yunet_2023mar.onnx      (name contains "yunet")
     face_recognition_sface_2021dec.onnx    (name contains "sface")
   Without them the app uses the built-in Haar + LBP recogniser (approximate).

4) Optional speed-up:  py -3.11 -m pip install onnxruntime
   The engine uses it automatically when it is installed (graph-optimised, multi-threaded),
   and falls back to OpenCV's own DNN module when it is not.

All of the above stay on this computer. The program never opens a network connection.
