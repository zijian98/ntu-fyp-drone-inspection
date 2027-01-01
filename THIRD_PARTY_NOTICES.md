# Third-party notices

## DJI Onboard SDK camera sample

The M300 camera integration experiments reuse portions of the DJI Onboard SDK camera sample, which appeared with the following notice in the [earlier internship project](https://github.com/zijian98/ntu-intern-dji-vision/blob/main/03-M300-SSD/camera-stream-callback-sample.cpp). The notice applies to the reused DJI sample material, not to the repository as a whole.

```
Copyright (c) 2017 DJI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

Other SDKs, dependencies, pretrained models and assets retain their respective terms. No license is granted here for material whose rights are held by third parties.

## TensorFlow SSD MobileNet V3 Large COCO

The pretrained `frozen_inference_graph.pb` used in this experiment is the unmodified January 14, 2020 release from the [TensorFlow 1 Detection Model Zoo](https://github.com/tensorflow/models/blob/master/research/object_detection/g3doc/tf1_detection_zoo.md). It was not fine-tuned for this project. The original file was verified byte-for-byte against the upstream archive and is no longer bundled.

- [Original model archive](https://storage.googleapis.com/download.tensorflow.org/models/object_detection/ssd_mobilenet_v3_large_coco_2020_01_14.tar.gz)
- Historical repository path: `01-Tello-Experiments/models/mobilenet_SSD/frozen_inference_graph.pb`
- Frozen graph SHA-256: `3c95e720eed1bbaf264048ab8fbe6765e5b3a64fafe64020cd53ecd14ccf2c58`
- [TensorFlow Models upstream licence](LICENSES/tensorflow-models.txt): Apache 2.0 applies to the source directories specified in that upstream licence. The model archive itself does not include an explicit licence for the separately hosted weights; the upstream licence is provided for attribution and reference, not as an assertion that the checkpoint is covered or a licence for this repository.

The original configuration, class labels and source code are preserved.

## YOLOv5 and the earlier ONNX export

`02-YOLOv5-ONNX-CPP/model/crackv2_fp16.onnx` is the author's conversion of their own fine-tuned YOLOv5 PyTorch crack detector, not the stock TensorFlow model. Ultralytics states that the original YOLOv5 repository was GPL-3.0 before April 2023 and is AGPL-3.0 now ([official documentation](https://docs.ultralytics.com/models/yolov5/); [v7.0 licence](https://github.com/ultralytics/yolov5/blob/v7.0/LICENSE); [current licence](https://github.com/ultralytics/yolov5/blob/master/LICENSE)). The exact upstream training version and model-specific licensing have not been independently established; conversion does not by itself grant a different licence. No repository-wide licensing change is made.
