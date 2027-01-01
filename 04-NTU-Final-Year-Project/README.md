# Intelligent Autonomous Drone

**NTU final-year project · April 2023**

I evaluated visual tracking in flight with the DJI Tello EDU and tested defect detection on the M300 RTK on the ground.

## Tello flight control

The [PID controller](1.%20Flight%20Control%20Algorithm/pid_control.py) uses the camera feed to centre a printed target. I measured the [altitude response](1.%20Flight%20Control%20Algorithm/img/pid_1.png) before evaluating [all three axes](1.%20Flight%20Control%20Algorithm/img/pid_2.png). The original SSD configuration and labels are preserved in the [Tello experiments folder](../01-Tello-Experiments/models/mobilenet_SSD/). The stock pretrained graph is no longer bundled; see [model provenance and download](../THIRD_PARTY_NOTICES.md#tensorflow-ssd-mobilenet-v3-large-coco).

> **Flight safety** — The controller and keyboard scripts request takeoff when imported.

## M300 defect detection

I trained YOLOv5s to detect cracks and corrosion in drone and phone photographs. The model reached 76.2% mAP@0.5 on 361 validation images at 640 × 640.

The [training settings](2.%20Model%20Deployment/hyp.yaml), [class distribution](2.%20Model%20Deployment/img/labels.jpg) and [validation curves](2.%20Model%20Deployment/img/results.png) document the YOLOv5s experiment.

The [C++ camera application](2.%20Model%20Deployment/camera-stream-callback-sample-modified.cpp) draws bounding boxes and saves flagged frames on the Jetson Xavier NX. In a separate ground test with 320 × 320 inputs, the Jetson processed 34 frames per second, excluding capture and display. The application references the original ONNX export and label file, which are outside this repository.

[Project overview and results](../README.md)
