# Intelligent Autonomous Drone

**NTU final-year project · April 2023**

I evaluated visual tracking in flight with the DJI Tello EDU and tested defect detection on the M300 RTK on the ground.

## Tello flight control

The [PID controller](1.%20Flight%20Control%20Algorithm/pid_control.py) uses the camera feed to centre a printed target. I measured the [altitude response](1.%20Flight%20Control%20Algorithm/img/pid_1.png) before evaluating [all three axes](1.%20Flight%20Control%20Algorithm/img/pid_2.png). The [SSD model files](../01-Tello-Experiments/models/mobilenet_SSD/) are in the Tello experiments folder.

> **Flight safety** — The controller and keyboard scripts request takeoff when imported.

## M300 defect detection

The [training settings](2.%20Model%20Deployment/hyp.yaml), [class distribution](2.%20Model%20Deployment/img/labels.jpg) and [validation curves](2.%20Model%20Deployment/img/results.png) document the YOLOv5s experiment.

The [C++ camera application](2.%20Model%20Deployment/camera-stream-callback-sample-modified.cpp) draws bounding boxes and saves flagged frames on the Jetson Xavier NX. It references the original 320 × 320 ONNX export and label file, which are outside this repository.

[Project overview and results](../README.md)
