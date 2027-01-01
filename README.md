# Drone inspection with visual tracking and YOLOv5

**Nanyang Technological University · Electrical and Electronic Engineering · Final-year project, 2022–23**

I investigated how a drone could keep a target in view and flag images of cracks and corrosion for an inspector. I first tested PID control in flight on a DJI Tello EDU. Geofencing at NTU prevented an integrated flight test on the Matrice 300 RTK, so I evaluated the defect detector separately on the ground.

YOLOv5s achieved **76.2% mAP@0.5** on 361 validation images at 640 × 640. In a separate test at 320 × 320, the Jetson Xavier NX processed **34 frames per second** from the M300 camera.


> **Historical project archive.** The original implementation and experimental results are retained for reference; this is not an actively maintained or currently validated software release.

## Hardware and software

| Task | Hardware | Software |
|---|---|---|
| Visual tracking | DJI Tello EDU connected over Wi-Fi to a Windows 10 computer | Python 3.10, DJITelloPy, OpenCV 4.7 and SSD MobileNet V3 |
| YOLOv5s training | Laptop with an NVIDIA RTX 3060 (6 GB VRAM) and 32 GB system RAM | PyTorch 1.13 and CUDA 11.7 on Windows 10 |
| Onboard inference | Matrice 300 RTK with an NVIDIA Jetson Xavier NX | Ubuntu 18.04, C++, DJI Onboard SDK 4.1.0 and OpenCV 4.6 DNN with CUDA FP16 |

## Visual tracking on the Tello

I used a bicycle printed on A4 paper as a repeatable target for the [flight tests](01-Tello-Experiments/). A pretrained SSD detector (stock TensorFlow MobileNet V3 Large COCO; no longer bundled, see [model provenance](THIRD_PARTY_NOTICES.md#tensorflow-ssd-mobilenet-v3-large-coco)) located the bicycle in the camera feed. The controller used the target’s offset from the centre of the frame to adjust roll and altitude. A signal derived from the bounding box guided forward and backward movement.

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

I exported the trained PyTorch model to ONNX so the [C++ application](04-NTU-Final-Year-Project/2.%20Model%20Deployment/camera-stream-callback-sample-modified.cpp) could load it through OpenCV DNN. I built OpenCV with CUDA support on the Jetson to run inference on its GPU. The application reads frames from the M300 camera and saves flagged images with defect labels and confidence scores.

For the ground test, I placed the M300 on a trolley and pointed its camera at A3 prints of structural defects. With the input reduced to **320 × 320**, the Jetson processed frames at **34 FPS**. I timed processing after frame capture and before display. The validation scores above come from the separate 640 × 640 evaluation.

| M300 camera · Crack | M300 camera · Corrosion |
|---|---|
| ![Onboard detector marking a crack in a printed photograph](docs/figures/m300-crack.jpg) | ![Onboard detector marking corrosion in a printed photograph](docs/figures/m300-corrosion.jpg) |

The [included ONNX model](02-YOLOv5-ONNX-CPP/model/crackv2_fp16.onnx) is an earlier, single-class crack detector that I fine-tuned in PyTorch using YOLOv5 and converted to ONNX myself. The two-class export used for the ground test and its label file are unavailable here.

[Standalone ONNX example](02-YOLOv5-ONNX-CPP/) · [M300 camera prototype](03-M300-ONNX/djiosdk-onnx.cpp) · [Final implementation and results](04-NTU-Final-Year-Project/)

## Related project and attribution

- [NTU internship: FlyDJI and drone vision (2021–22)](https://github.com/zijian98/ntu-intern-dji-vision): the earlier camera and computer vision work.
- The camera experiments build on [DJI Onboard SDK](https://github.com/dji-sdk/Onboard-SDK) samples. See [third-party notices](THIRD_PARTY_NOTICES.md). Third-party models and other assets remain subject to their respective terms. No repository-wide open-source license is declared.

---

*I used AI to help update the documentation. I preserved the original code and experimental results.*
