#include "dji_vehicle.hpp"
#include "dji_linux_helpers.hpp"
#include <iostream>
#include <pthread.h>

#ifdef OPEN_CV_INSTALLED
#include "/usr/local/include/opencv4/opencv2/opencv.hpp"
#include "/usr/local/include/opencv4/opencv2/highgui/highgui.hpp"
#include "/usr/local/include/opencv4/opencv2/dnn.hpp" 
#include "/usr/local/include/opencv4/opencv2/dnn/all_layers.hpp" 
#include "/usr/local/include/opencv4/opencv2/imgproc/imgproc.hpp" 
#include "/usr/local/include/opencv4/opencv2/objdetect/objdetect.hpp" 

using namespace cv::dnn; 
using namespace cv;
#endif

using namespace DJI::OSDK;
using namespace std;

int main(int argc, char** argv)
{
    bool f = false;
    bool m = false;
    int frame_count = 0;
    char c = 0;
    cout << "Please enter the type of camera stream you want to view\n"
        << "m: Main Camera\n"
        << "f: FPV  Camera" << endl;
    cin >> c;

    switch (c)
    {
    case 'm':
        m = true; break;
    case 'f':
        f = true; break;
    default:
        cout << "No camera selected";
        return 1;
    }

    // Setup OSDK.
    bool enableAdvancedSensing = true;
    LinuxSetup linuxEnvironment(argc, argv, enableAdvancedSensing);
    Vehicle* vehicle = linuxEnvironment.getVehicle();
    const char* acm_dev = linuxEnvironment.getEnvironment()->getDeviceAcm().c_str();
    vehicle->advancedSensing->setAcmDevicePath(acm_dev);
    if (vehicle == NULL)
    {
        std::cout << "Vehicle not initialized, exiting.\n";
        return -1;
    }

    char fpvName[] = "FPV_CAM";
    char mainName[] = "MAIN_CAM";

    bool camResult = false;
    if (f)
    {
        camResult = vehicle->advancedSensing->startFPVCameraStream();
        if(!camResult)
        {
            cout << "Failed to Open Camera" << endl;
            return 1;
        }
        CameraRGBImage img;

        // Get class labels
        std::vector<std::string> class_names;
        ifstream ifs(string("/home/nvidia/Downloads/Object_Detection/Labels.txt").c_str()); // Edit this path to Labels.txt
        string line;
        while (getline(ifs, line))
        {
            class_names.push_back(line);
        }

        // load the neural network model 
        Net net = readNetFromONNX("../model/crackv2_fp16.onnx");

        // Use GPU (Not applicable to DJI Manifold 2G)
        model.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
        model.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA_FP16);

        while (1)
        {
            vehicle->advancedSensing->getFPVCameraImage(img);
            Mat mat(img.height, img.width, CV_8UC3, img.rawData.data(), img.width * 3);
            Mat frame;
            resize(mat, frame, Size(640, 640), INTER_AREA);
            // Preprocess the frame for the model
		    Mat blob = blobFromImage(frame, 1 / 255.0, Size(640, 640), Scalar(0, 0, 0), true, false);

		    // Run the model on the frame
		    net.setInput(blob);
		    std::vector<Mat> outputs;
		    net.forward(outputs, net.getUnconnectedOutLayersNames());
		    vector<int> class_ids;
		    vector<float> confidences;
		    vector<Rect> boxes;
		    float *data = (float *)outputs[0].data;

		    for (int i = 0; i < rows; ++i)
		    {
			    float confidence = data[4];
			    // Discard bad detections and continue.
			    if (confidence >= 0.3)
			    {
				    float *classes_scores = data + 5;
				    // Create a 1x85 Mat and store class scores of 80 classes.
				    Mat scores(1, 1, CV_32FC1, classes_scores);
				    // Perform minMaxLoc and acquire index of best class score.
				    Point class_id;
				    double max_class_score;
				    minMaxLoc(scores, 0, &max_class_score, 0, &class_id);
				    // Continue if the class score is above the threshold.
				    if (max_class_score > 0.5)
				    {
					    // Store class ID and confidence in the pre-defined respective vectors.

					    confidences.push_back(confidence);
					    class_ids.push_back(class_id.x);

					    // Center.
					    float cx = data[0];
					    float cy = data[1];
					    // Box dimension.
					    float w = data[2];
					    float h = data[3];
					    // Bounding box coordinates.
					    int left = int((cx - 0.5 * w));
					    int top = int((cy - 0.5 * h));
					    int width = int(w);
					    int height = int(h);
					    // Store good detections in the boxes vector.
					    boxes.push_back(Rect(left, top, width, height));
				    }
			    }
			    // Jump to the next column.
			    data += 6;
		    }

		    // Perform Non Maximum Suppression and draw predictions.
		    vector<int> indices;
		    NMSBoxes(boxes, confidences, 0.5, 0.5, indices);
		    for (int i = 0; i < indices.size(); i++)
		    {
			    int idx = indices[i];
			    Rect box = boxes[idx];

			    int left = box.x;
			    int top = box.y;
			    int width = box.width;
			    int height = box.height;
			    // Draw bounding box.
			    rectangle(frame, Point(left, top), Point(left + width, top + height), Scalar(0, 0, 255), 2);
		    }
            cvtColor(downsized, downsized, COLOR_RGB2BGR);
            imshow("Object", downsized);
            string filename = "/home/nvidia/Desktop/drone_img/frame_" + std::to_string(frame_count) + ".jpg";
            imwrite(filename, downsized);
            frame_count++;
            int k = cv::waitKey(1);
            if (k == 113)
            {
                break;
            }
        }
        vehicle->advancedSensing->stopFPVCameraStream();
    }
    else if (m)
    {
        camResult = vehicle->advancedSensing->startMainCameraStream();
    }

    if (!camResult)
    {
        cout << "Failed to open selected camera" << endl;
        return 1;
    }

    //cameraZoomControl(vehicle);     //run camera zoom control test

    // main thread just sleep
    // callback function will be called whenever a new image is ready
    return 0;
}