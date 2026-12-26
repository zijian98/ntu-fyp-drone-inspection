# YOLOv5 inference in C++

I tested the detector on a webcam before connecting it to the M300 camera stream. The two versions use different model inputs and output layouts.

| Example | Model and input |
|---|---|
| [Webcam](src/onnx.cpp) and [early M300 integration](../03-M300-ONNX/djiosdk-onnx.cpp) | [Single-class crack detector](model/crackv2_fp16.onnx) with 640 × 640 input |
| [Two-class DJI integration](src/onnx-dji.cpp) | Crack and corrosion detector with 320 × 320 input |

The [CMake project](CMakeLists.txt) builds the webcam example as `onnx_crack`. The DJI integration uses the Onboard SDK and a separate model export. Only the single-class 640 × 640 model is included. The [submitted camera application](../04-NTU-Final-Year-Project/) expects the two-class export and its label file. The earlier model has a different output layout and cannot be used as a drop-in replacement.
