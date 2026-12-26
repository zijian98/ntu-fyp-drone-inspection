#include "dji_vehicle.hpp"
#include "dji_linux_helpers.hpp"
#include <iostream>
#include <pthread.h>
#include <opencv2/core.hpp>
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

using namespace cv;
using namespace dnn;
using namespace std;

using namespace DJI::OSDK;

int main(int argc, char** argv)
{
    bool f = false;
    bool m = false;
    const int dimensions = 7;
	const int rows = 6300;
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

    if (f){
        vehicle->advancedSensing->startFPVCameraStream();
    }
    else if (m){
        vehicle->advancedSensing->startMainCameraStream();
    }
        
    CameraRGBImage img;

    // Get class labels
    vector<string> class_names;
    ifstream ifs("/home/nvidia/Downloads/Object_Detection/onnx.txt"); // Edit this path to Labels.txt
    string line;
    while (getline(ifs, line))
    {
        line.erase(line.find_last_not_of("\r\n") + 1);
        class_names.push_back(line);
    }

    // load the neural network model 
    Net net = readNetFromONNX("/home/nvidia/Downloads/Object_Detection/fyp_model1_320.onnx");

    // Use GPU (Not applicable to DJI Manifold 2G)
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA_FP16);
	
	int count = 0;
	string output_path = "/home/nvidia/frames/detection_";
    double fps;

    while (1)
    {
        vehicle->advancedSensing->getFPVCameraImage(img);
        auto start = cv::getTickCount();
        Mat frame;
		// Convert the frame data from drone and resize to 320 x 320
        Mat mat(img.height, img.width, CV_8UC3, img.rawData.data(), img.width * 3);
        resize(mat, frame, Size(320, 320), INTER_AREA);
        cvtColor(frame, frame, COLOR_RGB2BGR);
        // Preprocess the frame for the model
        Mat blob = blobFromImage(frame, 1 / 255.0, Size(320, 320), Scalar(0, 0, 0), true, false);

        // Run the model on the frame
        net.setInput(blob);
        std::vector<Mat> outputs;
		// Forward pass frame into model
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
                float * classes_scores = data + 5;
                // Create a 1x7 Mat and store class scores of 2 classes.
                Mat scores(1, class_names.size(), CV_32FC1, classes_scores);
                // Perform minMaxLoc and acquire index of best class score.
                Point class_id;
                double max_class_score;
                minMaxLoc(scores, 0, &max_class_score, 0, &class_id);
                // Continue if the class score is above the threshold.
                if (max_class_score > 0.3)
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
            data += 7;
        }

        // Perform Non Maximum Suppression and draw predictions.
        vector<int> indices;
        NMSBoxes(boxes, confidences, 0.01, 0.3, indices);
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
            string label = format("%.2f", confidences[idx]);
            label = class_names[class_ids[idx]] + " :" + label;
			// Display class name and its confidence
            putText(frame, label, Point(left, top - 10), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 0, 255), 2);
			// Save frame with bounding boxes as image
			imwrite(output_path + to_string(count) + ".jpg", frame);
			count++;
        }

        auto end = cv::getTickCount();
        double time = (end - start) / cv::getTickFrequency();
        fps = 1.0 / time;
		// Resize frame to a bigger size for display
        resize(frame, frame, Size(640, 640));
        putText(frame, format("FPS: %.2f", fps), Point(10, 30), FONT_HERSHEY_SIMPLEX, 1, Scalar(0, 0, 255), 2);
        imshow("Defects Detector", frame);
		// Press Q to exit program
        int k = cv::waitKey(10);
        if (k == 113)
        {
            break;
        }
    }

    if (f){
        vehicle->advancedSensing->stopFPVCameraStream();
    }
    else if (m){
        vehicle->advancedSensing->stopMainCameraStream();
    }

    return 0;
}