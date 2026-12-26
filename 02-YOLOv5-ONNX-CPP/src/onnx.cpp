#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

using namespace std;
using namespace cv;
using namespace dnn;

int main()
{
	// Load ONNX model
	Net net = readNetFromONNX("../model/crackv2_fp16.onnx");

	// Open the webcam
	VideoCapture cap(0);
	Mat frame;

	const int dimensions = 6;
	const int rows = 25200;
	// Colors.
	Scalar RED = Scalar(0, 0, 255);

	while (cap.isOpened())
	{
		cap >> frame;
		resize(frame, frame, Size(640, 640), INTER_LINEAR);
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
			rectangle(frame, Point(left, top), Point(left + width, top + height), RED, 2);
		}

		imshow("crack detector", frame);

		// Exit if the user presses the 'q' key
		if (waitKey(1) == 'q')
		{
			break;
		}
	}
}
