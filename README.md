# Drone inspection with visual tracking and YOLOv5

**Nanyang Technological University · Electrical and Electronic Engineering · Final-year project, 2022–23**

I wanted a drone to keep a defect in view long enough to photograph it and flag the image for an inspector. I first tested visual tracking in flight on a DJI Tello EDU. Geofencing at NTU prevented an integrated flight test on the Matrice 300 RTK, so I evaluated the defect detector separately on the ground.

## Visual tracking on the Tello

I used a bicycle printed on A4 paper as a repeatable target for the [flight tests](01-Tello-Experiments/). A pretrained SSD detector located the bicycle in the camera feed. The controller used the target’s offset from the centre of the frame to adjust roll and altitude. A signal derived from the bounding box guided forward and backward movement.

| Tello EDU and printed target | Target in the Tello camera feed |
|---|---|
| ![Tello in flight facing a bicycle printed on paper](docs/figures/tello-flight.jpg) | ![A blue box marks the bicycle and a red line shows its offset from the frame centre](docs/figures/tello-camera.jpg) |

I tuned the [PID controller](04-NTU-Final-Year-Project/1.%20Flight%20Control%20Algorithm/pid_control.py) using the Ziegler–Nichols method. I started with altitude control and then measured [tracking errors across all three axes](04-NTU-Final-Year-Project/1.%20Flight%20Control%20Algorithm/img/pid_2.png).

> **Flight safety** — Several Tello scripts request takeoff when imported. Read the source without running or importing the scripts.

## Detecting cracks and corrosion

I trained YOLOv5s on drone photographs of Singapore public housing façades supplied by NTU’s Satellite Research Centre and ground-level phone photographs. The images included cracks, corrosion and examples of concrete surfaces with neither defect.

I fine-tuned the model in PyTorch on an RTX 3060 laptop GPU using 1,447 training images, 640 × 640 inputs and batches of 32. The [training curves](04-NTU-Final-Year-Project/2.%20Model%20Deployment/img/results.png) cover 1,000 epochs.

### Validation on 361 images

| mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
|---:|---:|---:|---:|
| **76.2%** | **39.8%** | 81.8% | 69.7% |

Cracks were more common in the [training annotations](04-NTU-Final-Year-Project/2.%20Model%20Deployment/img/labels.jpg), yet average precision at an IoU of 0.5 was lower for cracks (69.4%) than for corrosion (83.0%).

I also tested the detector on 38 additional phone photographs. In the second example below, it flagged two areas near the edges of the wall but missed the crack near the centre.

| Detected sections along the wall | Missed section near the centre |
|---|---|
| ![Two predicted boxes along a horizontal crack at the base of a wall](docs/figures/crack-detected.jpg) | ![Detections at the edges leave the central crack unmarked](docs/figures/crack-missed.jpg) |

## Onboard inference on the M300 RTK

I exported the model from PyTorch to ONNX and built OpenCV with GPU support on the NVIDIA Jetson Xavier NX. The [C++ application](04-NTU-Final-Year-Project/2.%20Model%20Deployment/camera-stream-callback-sample-modified.cpp) reads frames through the DJI Onboard SDK, runs inference with CUDA FP16 and saves flagged frames with defect labels and confidence scores.

For the ground test, I placed the M300 on a trolley and pointed its camera at A3 prints of structural defects. With the input reduced to **320 × 320**, the Jetson processed frames at **34 FPS**. I timed processing after frame capture and before display. The validation scores above come from the separate 640 × 640 evaluation.

| M300 camera · Crack | M300 camera · Corrosion |
|---|---|
| ![Onboard detector marking a crack in a printed photograph](docs/figures/m300-crack.jpg) | ![Onboard detector marking corrosion in a printed photograph](docs/figures/m300-corrosion.jpg) |

[Standalone ONNX example](02-YOLOv5-ONNX-CPP/) · [M300 camera prototype](03-M300-ONNX/djiosdk-onnx.cpp) · [Final implementation and results](04-NTU-Final-Year-Project/)

---

*I used AI to help update the documentation. I preserved the original code and experimental results.*
